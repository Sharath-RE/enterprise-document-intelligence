"""Apply the predeclared human-validation gate without loading any PDF test data."""
import argparse
import json
from pathlib import Path

from training.extractive_dataset import digest


def answerability(stats):
    false_positive = stats['unanswerable'] - stats['correct_abstentions']
    true_positive = stats['assertions'] - false_positive
    return dict(true_positive=true_positive,false_positive=false_positive,
                true_negative=stats['correct_abstentions'],false_negative=stats['answerable']-true_positive,
                accuracy=(true_positive+stats['correct_abstentions'])/stats['cases'])


def utility(stats):
    return ((stats['exact_source_spans']+.25*stats['token_f1']*stats['answerable']-.4*stats['unsupported_answers'])
            /stats['answerable']+.25*stats['abstention_accuracy'])


def select(diagnosis, directories):
    diag=json.loads(diagnosis.read_text(encoding='utf-8'))
    lexical=diag['lexical']['selection']['exact_match']
    controls=[]
    for directory in directories:
        report=json.loads((directory/'report.json').read_text(encoding='utf-8'))
        for record in report['curve']:
            stats=record['selection']
            passes=(stats['exact_source_spans']/stats['answerable']>=.10
                    and stats['answer_coverage']>=.10 and stats['accepted_exact_precision']>=.50
                    and stats['abstention_accuracy']>=.60 and stats['exact_match']>lexical)
            controls.append(dict(checkpoint=(directory/f"step_{record['step']}.pt").as_posix(),
                                 width=report['config']['width'],step=record['step'],threshold=record['threshold'],
                                 utility=utility(stats),passes=passes,metrics=stats,answerability=answerability(stats)))
    best=max(controls,key=lambda row:(row['passes'],row['utility'],row['metrics']['exact_source_spans'],-row['step']))
    return dict(fresh_pdf_gate_passed=best['passes'],qualified_checkpoint=best['checkpoint'] if best['passes'] else None,
                best_recorded=best,checkpoint_sha256=digest(Path(best['checkpoint'])),controls=controls,
                bases={name:dict(metrics=diag[name]['selection'],answerability=answerability(diag[name]['selection']))
                       for name in ('phase46','random','lexical')})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('diagnosis',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('directories',nargs='+',type=Path)
    args=p.parse_args()
    report=select(args.diagnosis,args.directories)
    with args.output.open('x',encoding='utf-8') as stream:
        json.dump(report,stream,indent=2)
        stream.write('\n')
    print(json.dumps(report['best_recorded']),flush=True)
