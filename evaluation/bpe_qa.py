"""Frozen Gold-passage and full-PDF BM25 evaluation for the byte-span pilot."""
import argparse
from collections import Counter
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from backend.app.ingestion.document import ingest_pdf
from backend.app.review import lexical_question
from backend.app.search.bm25 import rank_passages
from evaluation.representative import reviewer
from evaluation.span_qa import baseline_support, document_rows, gold_position
from training.bpe_span import coverage, predict_bpe, qa_windows
from training.extractive_dataset import digest
from training.span_qa import tokens, windows
from training.span_qa_comparison import verified_test
from training.span_qa_metrics import summarize
from training.train_bpe_qa import load_bpe_model
from training.train_span_qa import get_device, load_model, predict


def catalog(model, vocab, state, is_byte, question, passages, device):
    encoded, inputs = [], []
    builder = qa_windows if is_byte else windows
    for page, start, text in passages:
        part = list(builder(question,text,vocab,model.config,len(inputs)))
        if not part:
            continue
        inputs.append(dict(page=page,start=start,passage=text))
        encoded.extend(part)
    if not encoded:
        return None,None
    infer = predict_bpe if is_byte else predict
    scores,_=infer(model,encoded,inputs,device,span_limit=state.get('decode_max_tokens')) if is_byte else infer(model,encoded,inputs,32,device)
    index=max(range(len(scores)),key=lambda i:scores[i]['score'])
    entry=inputs[index]
    winner=scores[index]
    raw=dict(text=winner['span']['text'],start=winner['span']['start']+entry['start'],
             end=winner['span']['end']+entry['start'],physical_page=entry['page'])
    return (raw if winner['score']>=state['threshold'] else None), raw


def retrieval(doc,pages,question,use=3):
    by_text={}
    for piece in doc.passages:
        text=' '.join(piece.text.split())
        offset=pages[piece.page-1].find(text)
        if offset>=0 and text:
            by_text.setdefault((piece.page,text),offset)
    ranked=rank_passages(lexical_question(question),list(by_text))
    return [(page,by_text[page,text],text) for _,page,text in ranked[:use]]


def result(row,gold,out,raw,retrieved=None):
    exact=bool(out and out==gold)
    return dict(id=row['id'],question=row['question'],case=row['case'],document_id=row['document_id'],
                gold=gold['text'] if gold else None,gold_source=gold,answer=out['text'] if out else None,
                prediction=out,raw=raw,supported=exact,source_exact=exact,retrieved=retrieved)


def stats(cases):
    out=summarize(cases)
    out['answer_coverage']=out['assertions']/len(cases)
    out['raw_exact']=sum(c['gold_source'] is not None and c['raw']==c['gold_source'] for c in cases)
    if any(c.get('retrieved') is not None for c in cases):
        out['gold_in_retrieved']=sum(c.get('retrieved',False) for c in cases)
    out['abstentions_by_case']={name:[sum(c['case']==name and c['answer'] is None for c in cases),
                                      sum(c['case']==name for c in cases)]
                                for name in ('misleading_passage','missing_information')}
    return out


def run(args):
    meta,sources,rows=verified_test(args.dataset)
    full=document_rows(rows)
    device=get_device(args.device,args.threads)
    models=[]
    for name,path,byte in [('phase46',args.model,True),
                           ('phase43',Path('checkpoints/phase42_span/best.pt'),False),
                           ('phase44',Path('checkpoints/phase44_comparison/synthetic/best.pt'),False)]:
        init=load_bpe_model if byte else load_model
        model,vocab,state=init(path,device)
        models.append((name,model,vocab,state,byte,path))
    args.output.mkdir(parents=True,exist_ok=False)
    pdfs={}
    for identifier,info in sources.items():
        path=Path(info['path'])
        pdf=ingest_pdf(path.read_bytes(),path.name)
        pages=[' '.join(page.text.split()) for page in pdf.pages]
        pdfs[identifier]=(pdf,pages)
    retrieved={}
    for row in full:
        pdf,pages=pdfs[row['document_id']]
        retrieved[row['id']]=retrieval(pdf,pages,row['question'])
    report=dict(test_sha256=meta['test_sha256'], models={}, documents=len(pdfs),
                protocol='all frozen supplied passages; deduplicated whole-PDF questions with the same production BM25 ranker and top 3 passages for each model')
    for name,model,vocab,state,byte,path in models:
        supplied=[]
        for row in rows:
            passage=[(row['physical_page'],row['passage_start'],row['passage'])]
            out,raw=catalog(model,vocab,state,byte,row['question'],passage,device)
            supplied.append(result(row,gold_position(row),out,raw))
        complete=[]
        for row in full:
            gold=gold_position(row)
            passages=retrieved[row['id']]
            out,raw=catalog(model,vocab,state,byte,row['question'],passages,device)
            hit=bool(gold and any(page==gold['physical_page'] and start<=gold['start'] and
                                  gold['end']<=start+len(text) for page,start,text in passages))
            complete.append(result(row,gold,out,raw,hit))
        checks=coverage(rows,vocab) if byte else dict(
            word_tokens=sum(1 for row in rows for field in ('question','passage') for _ in tokens(row[field])),
            word_oov=sum(term not in vocab.ids for row in rows for field in ('question','passage')
                         for term,_,_ in tokens(row[field])))
        report['models'][name]=dict(checkpoint_sha256=digest(path),epoch=state['epoch'],threshold=state['threshold'],
                                   coverage=checks,supplied=stats(supplied),retrieval=stats(complete))
        (args.output/(name+'_cases.json')).write_text(json.dumps(dict(supplied=supplied,retrieval=complete),indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
        print(name,json.dumps(report['models'][name]),flush=True)

    with TemporaryDirectory(prefix='phase46-review-') as temp:
        with reviewer(Path(temp)/'evaluation.sqlite3') as request:
            routes={}
            baseline=[]
            for row in full:
                identifier=row['document_id']
                if identifier not in routes:
                    original=Path(sources[identifier]['path'])
                    uploaded=request('/api/documents',original.read_bytes(),'application/pdf',original.name)
                    routes[identifier]='/api/documents/'+uploaded['id']
                route=routes[identifier]
                reply=request(route+'/review',json.dumps({'task':'question','query':row['question']}).encode())
                answer=reply.get('answer') if reply['status']=='supported_answer' else None
                gold=gold_position(row)
                supported=baseline_support(gold,pdfs[identifier][1],answer,reply['citations'],request,route)
                baseline.append(dict(result(row,gold,None,None),answer=answer,supported=supported,
                                     source_exact=bool(supported and answer==gold['text']),status=reply['status'],
                                     citations=reply['citations']))
    report['reviewer_full_pdf']=stats(baseline)
    (args.output/'reviewer_cases.json').write_text(json.dumps(baseline,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    (args.output/'report.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print('Reviewer full PDF',json.dumps(report['reviewer_full_pdf']),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('dataset',type=Path)
    p.add_argument('model',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--device',choices=('auto','cpu','cuda'),default='auto')
    p.add_argument('--threads',type=int,default=4)
    run(p.parse_args())
