"""Freeze the byte-span decoder and threshold using only held-out validation."""
import argparse
import json
from pathlib import Path

import torch

from training.bpe_span import predict_bpe, prepare_windows
from training.dataset import load_jsonl
from training.extractive_dataset import digest
from training.train_bpe_qa import calibrate_coverage, load_bpe_model, metrics
from training.train_span_qa import get_device, save


def calibrate(args):
    split = args.data/'validation.jsonl'
    rows = load_jsonl(split)
    if not rows or any(row['split']!='validation' for row in rows):
        raise ValueError('Expected only validation examples for decoder selection.')
    device=get_device(args.device,args.threads)
    candidates, rankings=[],[]
    # These limits are declared before opening any fresh PDF test predictions.
    for name in ('best.pt','latest.pt'):
        path=args.run/name
        if not path.is_file():
            continue
        model,bpe,state=load_bpe_model(path,device)
        if state['split_sha256']['validation']!=digest(split):
            raise ValueError('Validation split differs from checkpoint.')
        usable,encoded,_=prepare_windows(rows,bpe,model.config)
        if len(usable)!=len(rows):
            raise ValueError('Unexpected empty validation passage.')
        for limit in (8,16,24,model.config.max_answer_tokens):
            guesses,_=predict_bpe(model,encoded,rows,device,batch_size=48,span_limit=limit)
            threshold,value=calibrate_coverage(rows,guesses)
            result=metrics(rows,guesses,threshold)
            row=dict(checkpoint=name, checkpoint_epoch=state['epoch'], decode_max_tokens=limit,
                     utility=value,threshold=threshold,metrics=result)
            rank=(value is not None,value if value is not None else float('-inf'),result['raw_exact_source_spans'],
                  -result['unsupported_answers'])
            candidates.append((rank,row,path))
            rankings.append(row)
    _,best,path=max(candidates,key=lambda item:item[0])
    state=torch.load(path,map_location='cpu',weights_only=True)
    state.update(threshold=best['threshold'],decode_max_tokens=best['decode_max_tokens'],
                 selection_score=best['utility'])
    target=args.run/'selected.pt'
    if target.exists():
        raise ValueError('A decoder selection already exists.')
    save(target,state)
    # The negative-class reward gives the always-abstain policy utility .25.
    # A constrained nonzero-coverage point below that is for diagnosis only.
    null_utility = .25
    report=dict(passed=best['utility'] is not None and best['utility'] > null_utility,
                all_abstain_utility=null_utility, selected=best, policy_sha256=digest(target),
                validation_sha256=digest(split), candidates=rankings)
    (args.run/'decoder_selection.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(best),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('data',type=Path)
    p.add_argument('run',type=Path)
    p.add_argument('--device',choices=('auto','cpu','cuda'),default='auto')
    p.add_argument('--threads',type=int,default=4)
    calibrate(p.parse_args())
