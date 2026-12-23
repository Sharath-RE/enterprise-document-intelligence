"""Run matched public, synthetic and mixed span training and frozen evaluation."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
from time import perf_counter

import torch

from evaluation.span_qa import passage_test
from training.dataset import load_jsonl
from training.extractive_dataset import contains_phrase, digest, source_pages
from training.span_qa import Config, SpanEncoder, SpanVocabulary, batch, conditioned_forward, encode_rows
from training.span_qa_metrics import similarity, summarize
from training.train_span_qa import get_device, grouped, load_model, memory, predict, save


def risk_threshold(rows, guesses):
    if any(r['split'] != 'validation' for r in rows) or len(rows) != len(guesses):
        raise ValueError('Threshold selection requires matched validation predictions.')
    origins = {r['origin'] for r in rows}
    categories = {o: [r for r in rows if r['origin'] == o] for o in origins}
    weights = {}
    for origin, group in categories.items():
        p = sum(r['answerable'] for r in group)
        n = len(group) - p
        if not p or not n:
            raise ValueError('Each validation origin needs both classes.')
        weights[origin] = (.5 / p, .5 / n, .20 / len(group))
    ordered = sorted(zip(rows, guesses), key=lambda item: -item[1]['score'])
    score = best = .5
    threshold = ordered[0][1]['score'] + 1
    for i, (row, guess) in enumerate(ordered):
        positive, negative, wrong = weights[row['origin']]
        gold = row['answer_span']
        if gold:
            em, f1 = similarity(guess['span']['text'], gold['text'])
            score += positive * (em + f1) / (2 * len(origins))
        else:
            score -= negative / len(origins)
        if guess['span'] != gold:
            score -= wrong / len(origins)
        value = guess['score']
        tied = i + 1 < len(ordered) and value == ordered[i+1][1]['score']
        if not tied and score > best + 1e-10:
            threshold, best = value, score
    return threshold, best


def summary(rows, guesses, threshold):
    results = {}
    for origin in ('public_pdf', 'synthetic_pdf'):
        cases = []
        for row, guess in zip(rows, guesses):
            if row['origin'] != origin:
                continue
            span = guess['span'] if guess['score'] >= threshold else None
            gold = row['answer_span']
            same = span is not None and span == gold
            cases.append(dict(gold=gold['text'] if gold else None, answer=span['text'] if span else None,
                              supported=same, source_exact=same))
        results[origin] = summarize(cases)
    return results


def fit(output, diet, rows, val, args, device, hashes):
    if any(r['split'] != 'train' for r in rows):
        raise ValueError('Unexpected training split')
    torch.manual_seed(42)
    vocab = SpanVocabulary.fit(rows)
    config = Config(evidence_features=True)
    model = SpanEncoder(len(vocab.terms), config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0015)
    train = encode_rows(rows, vocab, config)
    valid = encode_rows(val, vocab, config)
    output.mkdir()
    print(diet, len(train), len(valid), sum(p.numel() for p in model.parameters()), flush=True)
    history, best, stale = [], -1., 0
    for epoch in range(1,args.epochs+1):
        start = perf_counter()
        model.train()
        total = 0.
        for group in grouped(train,args.batch_size,42+epoch):
            ids, passage, targets = batch(group,device)
            optimizer.zero_grad(set_to_none=True)
            _, loss = conditioned_forward(model,ids,passage,group,targets)
            if not torch.isfinite(loss):
                raise ValueError('Non-finite training loss.')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            optimizer.step()
            total += float(loss.detach())*len(group)
        guesses, loss = predict(model,valid,val,args.batch_size,device,with_loss=True)
        threshold, score = risk_threshold(val,guesses)
        stats = dict(epoch=epoch, train_loss=total/len(train), validation_loss=loss, selection_score=score,
                     threshold=threshold, seconds=perf_counter()-start, metrics=summary(val,guesses,threshold))
        history.append(stats)
        payload = dict(model=model.state_dict(), config=asdict(config), vocabulary=list(vocab.terms),
                       threshold=threshold, epoch=epoch, selection_score=score, hashes=hashes, diet=diet,
                       optimizer=optimizer.state_dict(), rng=torch.get_rng_state())
        save(output/'latest.pt',payload)
        if score > best+1e-6:
            best, stale = score, 0
            save(output/'best.pt',payload)
        else:
            stale += 1
        (output/'training.json').write_text(json.dumps(history,indent=2)+'\n',encoding='utf-8')
        print(f'{diet} epoch {epoch}: loss {stats["train_loss"]:.3f}/{loss:.3f}, validation {score:.4f}, {stats["seconds"]:.1f}s',flush=True)
        if stale >= 3:
            break
    checkpoint = torch.load(output/'best.pt',map_location='cpu',weights_only=True)
    return dict(diet=diet, epoch=checkpoint['epoch'], threshold=checkpoint['threshold'], score=checkpoint['selection_score'],
                checkpoint_sha256=digest(output/'best.pt'), windows=len(train), parameters=sum(p.numel() for p in model.parameters()),
                seconds=sum(r['seconds'] for r in history), validation=history[checkpoint['epoch']-1]['metrics'])


def compare(args):
    data, output = args.data, args.output
    info=json.loads((data/'manifest.json').read_text(encoding='utf-8'))
    if any(digest(data/name)!=sha for name,sha in info['sha256'].items()):
        raise ValueError('Development inputs changed.')
    val=load_jsonl(data/'validation.jsonl')
    output.mkdir(parents=True, exist_ok=False)
    device=get_device(args.device,args.threads)
    results=[]
    for name in ('public','synthetic','mixed'):
        rows=load_jsonl(data/(name+'.jsonl'))
        if {r['document_group'] for r in val} & {r['document_group'] for r in rows}:
            raise ValueError('A development group appears in both splits.')
        hashes={k:info['sha256'][k] for k in (name+'.jsonl','validation.jsonl')}
        results.append(fit(output/name,name,rows,val,args,device,hashes))
    best=max(results,key=lambda m:(m['score'],m['validation']['public_pdf']['exact_match'],m['diet']))
    (output/'selection.json').write_text(json.dumps(dict(best=best, runs=results, memory=memory(device)),indent=2)+'\n',encoding='utf-8')
    print('Validation winner:',best['diet'],best['epoch'],best['score'],flush=True)


def verified_test(data):
    meta=json.loads((data/'manifest.json').read_text())
    if digest(data/'test.jsonl')!=meta['test_sha256']:
        raise ValueError('Fresh cases changed after freezing.')
    sources={d['document_id']:d for d in meta['sources']}
    pages={}
    for identifier, source in sources.items():
        path=Path(source['path'])
        if digest(path)!=identifier:
            raise ValueError('Frozen PDF changed.')
        pages[identifier]=source_pages(path,source['view'])
    rows=load_jsonl(data/'test.jsonl')
    by_id={r['id']:r for r in rows}
    if len(by_id)!=len(rows):
        raise ValueError('Duplicate test ID.')
    for row in rows:
        gold=row['answer_span']
        number=row['physical_page']
        offset=row['passage_start']
        doc=pages[row['document_id']]
        if row['split']!='test' or doc[number-1][offset:offset+len(row['passage'])]!=row['passage']:
            raise ValueError('Physical source passage failed verification.')
        if gold and row['passage'][gold['start']:gold['end']]!=gold['text']:
            raise ValueError('Gold offsets failed verification.')
        if row['case']=='missing_information' and any(contains_phrase(p,t) for p in doc for t in row['absence_terms']):
            raise ValueError('Missing information label contradicts source.')
        if row['case']=='misleading_passage':
            paired=by_id[row['paired_positive_id']]
            if paired['question']!=row['question'] or paired['document_id']!=row['document_id'] or contains_phrase(row['passage'],paired['answer_span']['text']):
                raise ValueError('Invalid misleading passage.')
    return meta, sources, rows


def test(args):
    selection=json.loads((args.output/'selection.json').read_text())
    meta,sources,rows=verified_test(args.data)
    device=get_device(args.device,args.threads)
    metrics={}
    for name, file in [('phase43',Path('checkpoints/phase42_span/best.pt'))] + [
        (r['diet'],args.output/r['diet']/'best.pt') for r in selection['runs']]:
        if name!='phase43' and not any(r['diet']==name and r['checkpoint_sha256']==digest(file) for r in selection['runs']):
            raise ValueError('Selected model changed before held-out evaluation.')
        model,vocab,state=load_model(file,device)
        cases=passage_test(model,vocab,state['threshold'],rows,sources,device)
        stats=summarize(cases)
        stats['raw_exact_without_abstention']=sum(r['candidate']['span']==row['answer_span'] for r,row in zip(cases,rows))
        stats['negative_details']={label: [sum(r['case']==label and r['answer'] is None for r in cases),
                                          sum(r['case']==label for r in cases)]
                                   for label in ('misleading_passage','missing_information')}
        metrics[name]=stats
        (args.output/(name+'_fresh_cases.json')).write_text(json.dumps(cases,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
        print(name, stats['exact_match_count'],stats['token_f1'],stats['correct_abstentions'],stats['unsupported_answers'], flush=True)
    (args.output/'fresh_report.json').write_text(json.dumps(dict(validation_winner=selection['best']['diet'],
                                                               test_sha256=meta['test_sha256'], test=metrics),indent=2)+'\n',encoding='utf-8')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=('train','test'))
    p.add_argument('data',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--threads',type=int,default=4)
    p.add_argument('--device',choices=('auto','cpu','cuda'),default='auto')
    p.add_argument('--epochs',type=int,default=10)
    p.add_argument('--batch-size',type=int,default=32)
    a=p.parse_args()
    (compare if a.mode=='train' else test)(a)


if __name__=='__main__':
    main()
