"""Run a release-gated from-scratch byte-span encoder fit on human QA."""
import argparse
from collections import Counter, defaultdict
from dataclasses import asdict
import json
from pathlib import Path
from random import Random
from time import perf_counter

import torch

from training.bpe_span import CONFIG, coverage, predict_bpe, prepare_windows
from training.byte_bpe import ByteBPE
from training.dataset import load_jsonl
from training.extractive_dataset import digest
from training.span_qa import Config, SpanEncoder, batch, conditioned_forward
from training.span_qa_metrics import similarity, summarize
from training.train_span_qa import get_device, grouped, memory, save


def answer_scores(row, span):
    alternatives = row.get('alternatives') or ([row['answer_span']] if row['answer_span'] else [])
    if not alternatives:
        return 0,0.
    return (int(any(span == alt for alt in alternatives)),
            max(similarity(span['text'],alt['text'])[1] for alt in alternatives))


def calibrate_coverage(rows, guesses, *, validation_only=True, min_coverage=.10, allow_below_abstention=False):
    if len(rows)!=len(guesses) or validation_only and any(r['split']!='validation' for r in rows):
        raise ValueError('Expected matching predictions from validation only.')
    positives=sum(row['answer_span'] is not None for row in rows)
    negatives=len(rows)-positives
    if not positives or not negatives:
        raise ValueError('Calibration requires both labels.')
    ordered=sorted(zip(rows,guesses),key=lambda pair:-pair[1]['score'])
    best=None
    correct=wrong=0
    f1=0.
    abstained=negatives
    for i,(row,guess) in enumerate(ordered,1):
        if row['answer_span']:
            exact,partial=answer_scores(row,guess['span'])
            correct+=exact
            f1+=partial
            wrong+=1-exact
        else:
            wrong+=1
            abstained-=1
        score=guess['score']
        tied=i<len(ordered) and score==ordered[i][1]['score']
        if tied or i/len(rows)<min_coverage or not correct:
            continue
        utility=(correct+.25*f1-.40*wrong)/positives + .25*abstained/negatives
        if not allow_below_abstention and utility <= .25:
            continue
        candidate=(utility,-wrong,correct,score)
        if best is None or candidate>best:
            best=candidate
    if best is None:
        return ordered[0][1]['score']+1, None
    return best[-1],best[0]


def metrics(rows, guesses, threshold):
    cases=[]
    for row, guess in zip(rows,guesses):
        out=guess['span'] if guess['score']>=threshold else None
        gold=row['answer_span']
        variants=row.get('alternatives') or ([gold] if gold else [])
        if out and variants:
            # Use the correct annotation for exact scoring, otherwise the best token-F1 reference.
            gold=max(variants,key=lambda span:(span==out,similarity(out['text'],span['text'])))
        exact=bool(out and out==gold)
        cases.append(dict(gold=gold['text'] if gold else None,answer=out['text'] if out else None,
                          supported=exact, source_exact=exact))
    stats=summarize(cases)
    stats['answer_coverage']=stats['assertions']/len(rows)
    stats['accepted_exact_precision']=stats['exact_source_spans']/max(1,stats['assertions'])
    stats['raw_exact_source_spans']=sum(answer_scores(r,g['span'])[0] for r,g in zip(rows,guesses))
    return stats


def optimize(model, optimizer, group, device, *, distractors=None):
    ids,mask,targets=batch(group,device)
    optimizer.zero_grad(set_to_none=True)
    _,loss=conditioned_forward(model,ids,mask,group,targets,distractors=distractors)
    if not torch.isfinite(loss):
        raise ValueError('Non-finite span loss.')
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
    optimizer.step()
    return float(loss.detach())


def overfit(rows, bpe, device):
    supported=[r for r in rows if r['answer_span']][:10]
    absent=[r for r in rows if not r['answer_span']][:10]
    subset=supported+absent
    subset,encoded,skipped=prepare_windows(subset,bpe,CONFIG,train=True)
    if skipped:
        raise ValueError('Tiny control must have fully representable spans.')
    torch.manual_seed(46)
    model=SpanEncoder(bpe.size,CONFIG).to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=.003)
    start=perf_counter()
    for epoch in range(1,81):
        model.train()
        for group in grouped(encoded,8,epoch):
            optimize(model,opt,group,device)
        if epoch%5:
            continue
        guesses,_=predict_bpe(model,encoded,subset,device)
        threshold,_=calibrate_coverage(subset,guesses,validation_only=False)
        result=metrics(subset,guesses,threshold)
        if result['exact_source_spans']>=9 and result['correct_abstentions']>=9 and result['unsupported_answers']<=1:
            return dict(passed=True, epochs=epoch, seconds=perf_counter()-start, metrics=result, threshold=threshold)
    return dict(passed=False, epochs=epoch, seconds=perf_counter()-start, metrics=result)


def load_bpe_model(path,device):
    state=torch.load(path,map_location='cpu',weights_only=True)
    bpe=ByteBPE(tuple(tuple(pair) for pair in state['merges']))
    model=SpanEncoder(bpe.size,Config(**state['config'])).to(device)
    model.load_state_dict(state['model'])
    return model.eval(),bpe,state


def sample_training(rows, limit):
    if limit >= len(rows):
        return rows
    strata = defaultdict(list)
    for row in rows:
        strata[row['source'],row['answerable']].append(row)
    selected = []
    rng = Random(46)
    for key, group in sorted(strata.items()):
        rng.shuffle(group)
        selected.extend(group[:round(limit*len(group)/len(rows))])
    rng.shuffle(selected)
    return selected


def train(args):
    data=args.data
    recorded=json.loads((data/'manifest.json').read_text(encoding='utf-8'))['split_sha256']
    if any(digest(data/f'{name}.jsonl')!=signature for name,signature in recorded.items()):
        raise ValueError('Human QA split differs from its manifest.')
    rows,validation=(load_jsonl(data/f'{name}.jsonl') for name in ('train','validation'))
    if {r['document_group'] for r in rows}&{r['document_group'] for r in validation}:
        raise ValueError('Article groups overlap.')
    rows = sample_training(rows,args.train_limit)
    args.output.mkdir(parents=True,exist_ok=False)
    device=get_device(args.device,args.threads)
    timer=perf_counter()
    bpe=ByteBPE.fit(rows,args.merges)
    (args.output/'tokenizer.json').write_text(json.dumps(dict(merges=bpe.merges,size=bpe.size,
        train_sha256=recorded['train'],sample_ids=[row['id'] for row in rows]))+'\n',encoding='utf-8')
    coverage_report=coverage(validation,bpe)
    print(f'{device} vocabulary {bpe.size}, train-only fit in {perf_counter()-timer:.1f}s, validation coverage {coverage_report}',flush=True)
    training, train_windows, excluded=prepare_windows(rows,bpe,CONFIG,train=True)
    proof=overfit(training,bpe,device)
    (args.output/'overfit.json').write_text(json.dumps(proof,indent=2)+'\n',encoding='utf-8')
    print('Tiny overfit:',proof,flush=True)
    if not proof['passed']:
        raise RuntimeError('Tiny control failed. Full training was withheld.')
    valid,val_windows,_=prepare_windows(validation,bpe,CONFIG)
    if len(valid)!=len(validation):
        raise ValueError('Every validation row must be evaluated.')
    torch.manual_seed(2026)
    model=SpanEncoder(bpe.size,CONFIG).to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=.0014)
    history=[]
    best=-float('inf')
    if device.type=='cuda':
        torch.cuda.reset_peak_memory_stats(device)
    for epoch in range(1,args.epochs+1):
        begin=perf_counter()
        model.train()
        total=0.
        for step, group in enumerate(grouped(train_windows,args.batch_size,2026+epoch),1):
            total+=optimize(model,opt,group,device)*len(group)
            if step%50==0:
                print(f'Epoch {epoch}, batch {step}',flush=True)
        guesses,val_loss=predict_bpe(model,val_windows,valid,device,args.batch_size,True)
        threshold,value=calibrate_coverage(valid,guesses)
        record=dict(epoch=epoch,train_loss=total/len(train_windows),validation_loss=val_loss,threshold=threshold,
                    selection_score=value,seconds=perf_counter()-begin,metrics=metrics(valid,guesses,threshold), memory=memory(device))
        history.append(record)
        payload=dict(model=model.state_dict(),optimizer=opt.state_dict(),merges=bpe.merges,config=asdict(CONFIG),
                     threshold=threshold,selection_score=value,epoch=epoch,split_sha256=recorded)
        save(args.output/'latest.pt',payload)
        if value is not None and value>best:
            best=value
            save(args.output/'best.pt',payload)
        report=dict(device=str(device),parameters=sum(x.numel() for x in model.parameters()),
                    vocabulary=bpe.size, validation_token_coverage=coverage_report,
                    training_rows=len(training),training_windows=len(train_windows),training_exclusions=excluded,
                    training_cases=dict(Counter(r['source']+('/supported' if r['answerable'] else '/unanswerable') for r in training)),
                    validation_rows=len(valid),validation_windows=len(val_windows),tiny_overfit=proof,history=history)
        (args.output/'training.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
        print(json.dumps(record),flush=True)
    if not (args.output/'best.pt').is_file():
        raise RuntimeError('No validation threshold supplied a correct answer with adequate coverage.')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('data',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--epochs',type=int,default=5)
    p.add_argument('--batch-size',type=int,default=32)
    p.add_argument('--threads',type=int,default=4)
    p.add_argument('--merges',type=int,default=2600)
    p.add_argument('--train-limit',type=int,default=4200)
    p.add_argument('--device',choices=('cpu','cuda','auto'),default='auto')
    args=p.parse_args()
    if min(args.epochs,args.batch_size,args.threads,args.merges,args.train_limit)<1:
        p.error('Hyperparameters must be positive.')
    train(args)
