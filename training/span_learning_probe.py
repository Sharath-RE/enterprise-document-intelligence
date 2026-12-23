"""Diagnose the Phase 46 checkpoint and run matched update/capacity controls."""
import argparse
from collections import Counter
from dataclasses import asdict, replace
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import torch

from training.bpe_span import prepare_windows, predict_bpe
from training.dataset import load_jsonl
from training.extractive_dataset import digest
from training.span_qa import Config, SpanEncoder
from training.train_bpe_qa import calibrate_coverage, load_bpe_model, metrics, optimize, sample_training
from training.train_span_qa import get_device, grouped, memory, save


MILESTONES = (192, 393, 640)
BATCH = 8
RATE = .0014
SEED = 2026


def development(directory):
    manifest=json.loads((directory/'manifest.json').read_text(encoding='utf-8'))
    for name,value in manifest['split_sha256'].items():
        if digest(directory/(name+'.jsonl'))!=value:
            raise ValueError('Frozen human QA data changed.')
    train,valid=(load_jsonl(directory/(name+'.jsonl')) for name in ('train','validation'))
    groups=sorted({r['document_group'] for r in valid},key=lambda x:sha256(('phase47:'+x).encode()).digest())
    calibration=set(groups[:len(groups)//3])
    cal=[r for r in valid if r['document_group'] in calibration]
    held=[r for r in valid if r['document_group'] not in calibration]
    if any(not any(r['answerable'] for r in rows) or all(r['answerable'] for r in rows) for rows in (cal,held)):
        raise ValueError('Both validation parts need both labels.')
    if {r['document_group'] for r in train}&set(groups):
        raise ValueError('Article groups overlap with training.')
    return train,cal,held,manifest['split_sha256']


def evaluate(model,bpe,cal,held,device):
    c,cw,_=prepare_windows(cal,bpe,model.config)
    v,vw,_=prepare_windows(held,bpe,model.config)
    return evaluate_encoded(model,c,cw,v,vw,device)


def evaluate_encoded(model,cal,cw,held,vw,device):
    predictions,_=predict_bpe(model,cw,cal,device,batch_size=32)
    threshold,utility=calibrate_coverage(cal,predictions)
    held_guesses,loss=predict_bpe(model,vw,held,device,batch_size=32,with_loss=True)
    numbers=metrics(held,held_guesses,threshold)
    return dict(threshold=threshold,calibration_utility=utility,validation_loss=loss,
                calibration=metrics(cal,predictions,threshold),selection=numbers)


def audit(args):
    device=get_device(args.device,args.threads)
    model,bpe,state=load_bpe_model(args.phase46/'selected.pt',device)
    if state['split_sha256']!=json.loads((args.data/'manifest.json').read_text())['split_sha256']:
        raise ValueError('Phase 46 checkpoint corpus mismatch.')
    train,cal,held,hashes=development(args.data)
    payload=json.loads((args.phase46/'tokenizer.json').read_text(encoding='utf-8'))
    by_id={r['id']:r for r in train}
    used,windows,dropped=prepare_windows([by_id[i] for i in payload['sample_ids']],bpe,model.config,train=True)
    latest=torch.load(args.phase46/'latest.pt',map_location='cpu',weights_only=True)
    optimizer_steps=sorted({int(item['step']) for item in latest['optimizer']['state'].values()})
    report=json.loads((args.phase46/'training.json').read_text(encoding='utf-8'))
    batch_count=sum(1 for _ in grouped(windows,32,2027))
    budget=dict(sampled=len(payload['sample_ids']),used=len(used),windows=len(windows),skipped=dropped,
                by_source_and_label=dict(Counter(f"{row['source']}/{row['answerable']}" for row in used)),
                tokens_per_epoch=sum(len(w.ids) for w in windows),
                nonpadding_tokens=sum(len(w.ids) for w in windows)*latest['epoch'],
                question_and_delimiter_tokens=sum(w.prefix for w in windows)*latest['epoch'],
                passage_tokens=sum(len(w.offsets) for w in windows)*latest['epoch'],
                row_exposures=len(used)*latest['epoch'],steps_per_epoch=batch_count,optimizer_steps=optimizer_steps,
                learning_rates=[g['lr'] for g in latest['optimizer']['param_groups']],epochs=latest['epoch'],
                selected_epoch=state['epoch'],curve=[{k:e[k] for k in ('epoch','train_loss','validation_loss','seconds')}
                                                      for e in report['history']])
    trained=evaluate(model,bpe,cal,held,device)
    torch.manual_seed(SEED)
    untrained=SpanEncoder(bpe.size,model.config).to(device)
    random=evaluate(untrained,bpe,cal,held,device)
    from evaluation.lexical_span_probe import lexical
    scores=[lexical(row) for row in cal]
    threshold,utility=calibrate_coverage(cal,scores)
    lex=dict(threshold=threshold,calibration_utility=utility,
             calibration=metrics(cal,scores,threshold),selection=metrics(held,[lexical(row) for row in held],threshold))
    args.output.mkdir(parents=True,exist_ok=False)
    result=dict(budget=budget,hashes=hashes,calibration_groups=len({r['document_group'] for r in cal}),
                selection_groups=len({r['document_group'] for r in held}),
                phase46=trained,random=random,lexical=lex)
    (args.output/'diagnosis.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(budget=budget, models={name:m['selection'] for name,m in
                     [('phase46',trained),('random',random),('lexical',lex)]})),flush=True)


def fit(args):
    device=get_device(args.device,args.threads)
    train,cal,held,hashes=development(args.data)
    _,bpe,previous=load_bpe_model(args.phase46/'selected.pt',torch.device('cpu'))
    config=Config(**previous['config'])
    if args.width!=config.width:
        config=replace(config,width=args.width,feedforward=2*args.width)
    rows=sample_training(train,1600)
    usable,encoded,skipped=prepare_windows(rows,bpe,config,train=True)
    calibration,cw,_=prepare_windows(cal,bpe,config)
    selection,vw,_=prepare_windows(held,bpe,config)
    args.output.mkdir(parents=True,exist_ok=False)
    torch.manual_seed(SEED)
    model=SpanEncoder(bpe.size,config).to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=RATE)
    if device.type=='cuda':
        torch.cuda.reset_peak_memory_stats(device)
    report=dict(config=asdict(config),device=str(device),parameters=sum(p.numel() for p in model.parameters()),
                source_rows=len(rows),encoded_rows=len(usable),exclusions=skipped,
                training_ids_sha256=sha256('\n'.join(r['id'] for r in usable).encode()).hexdigest(),
                batch_size=BATCH,learning_rate=RATE,seed=SEED,split_sha256=hashes,curve=[])
    step=epoch=seen=tokens=interval_seen=0
    interval_loss=0.
    compute_time=0.
    while step<MILESTONES[-1]:
        for group in grouped(encoded,BATCH,SEED+epoch):
            model.train()
            before=perf_counter()
            loss=optimize(model,optimizer,group,device)
            compute_time+=perf_counter()-before
            seen+=len(group)
            tokens+=sum(len(window.ids) for window in group)
            interval_seen+=len(group)
            interval_loss+=loss*len(group)
            step+=1
            if step in MILESTONES:
                evaluation=evaluate_encoded(model,calibration,cw,selection,vw,device)
                record=dict(step=step,row_exposures=seen,nonpadding_tokens=tokens,training_seconds=compute_time,
                            train_loss=interval_loss/interval_seen,memory=memory(device),**evaluation)
                report['curve'].append(record)
                save(args.output/f'step_{step}.pt',dict(model=model.state_dict(),optimizer=optimizer.state_dict(),
                     threshold=evaluation['threshold'],config=asdict(config),merges=bpe.merges,epoch=epoch+1,
                     step=step,split_sha256=hashes))
                (args.output/'report.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
                print(json.dumps(record),flush=True)
                interval_seen=0
                interval_loss=0.
                if step==MILESTONES[-1]:
                    break
        epoch+=1


def extend(args):
    """Continue the original full-data run for one epoch without overwriting it."""
    device=get_device(args.device,args.threads)
    train,cal,held,hashes=development(args.data)
    model,bpe,state=load_bpe_model(args.phase46/'latest.pt',device)
    if hashes!=state['split_sha256']:
        raise ValueError('Phase 46 corpus mismatch.')
    sample=json.loads((args.phase46/'tokenizer.json').read_text(encoding='utf-8'))['sample_ids']
    by_id={row['id']:row for row in train}
    usable,encoded,skipped=prepare_windows([by_id[i] for i in sample],bpe,model.config,train=True)
    calibration,cw,_=prepare_windows(cal,bpe,model.config)
    selection,vw,_=prepare_windows(held,bpe,model.config)
    optimizer=torch.optim.AdamW(model.parameters())
    optimizer.load_state_dict(state['optimizer'])
    start_step=max(int(item['step']) for item in state['optimizer']['state'].values())
    epoch=state['epoch']+1
    # Phase 46 did not retain the dropout RNG state. Set a recorded seed for the added epoch.
    torch.manual_seed(SEED+epoch)
    args.output.mkdir(parents=True,exist_ok=False)
    model.train()
    started=perf_counter()
    step,seen,tokens,total=start_step,0,0,0.
    for group in grouped(encoded,32,SEED+epoch):
        total+=optimize(model,optimizer,group,device)*len(group)
        seen+=len(group)
        tokens+=sum(len(item.ids) for item in group)
        step+=1
    seconds=perf_counter()-started
    evaluation=evaluate_encoded(model,calibration,cw,selection,vw,device)
    record=dict(step=step,added_steps=step-start_step,row_exposures=seen,nonpadding_tokens=tokens,
                training_seconds=seconds,train_loss=total/seen,memory=memory(device),**evaluation)
    save(args.output/f'step_{step}.pt',dict(model=model.state_dict(),optimizer=optimizer.state_dict(),
         threshold=evaluation['threshold'],config=asdict(model.config),merges=bpe.merges,epoch=epoch,
         step=step,split_sha256=hashes))
    report=dict(config=asdict(model.config),device=str(device),source_checkpoint=digest(args.phase46/'latest.pt'),
                parameters=sum(item.numel() for item in model.parameters()),source_rows=len(sample),
                encoded_rows=len(usable),exclusions=skipped,batch_size=32,
                learning_rate=optimizer.param_groups[0]['lr'],extension_seed=SEED+epoch,curve=[record])
    (args.output/'report.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(record),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=('audit','fit','extend'))
    parser.add_argument('data',type=Path)
    parser.add_argument('phase46',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--width',type=int,choices=(64,96),default=64)
    parser.add_argument('--device',choices=('auto','cpu','cuda'),default='auto')
    parser.add_argument('--threads',type=int,default=4)
    arguments=parser.parse_args()
    {'audit':audit,'fit':fit,'extend':extend}[arguments.mode](arguments)


if __name__=='__main__':
    main()
