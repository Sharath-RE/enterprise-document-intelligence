"""BPE span input, training and inference shared by the Phase 46 pilot."""
from collections import Counter

import torch

from training.span_qa import CLS, SEP, COMMON, Config, Window, batch, conditioned_forward, source_span, stem, subwords
from training.train_span_qa import grouped

CONFIG = Config(width=64, heads=4, layers=3, feedforward=128, question_tokens=56,
                passage_tokens=144, stride=96, max_answer_tokens=40, evidence_features=True)


def qa_windows(question, passage, bpe, config, row=0, gold=None):
    query = list(bpe.tokens(question, keep_space=False))[:config.question_tokens]
    common = {item.piece for item in query if item.piece[0].isalnum() and item.piece not in COMMON}
    stems = {stem(piece) for piece in common}
    prefix = (CLS, *(item.id for item in query), SEP)
    prefix_subwords = ((0, 0), *(subwords(item.piece) for item in query), (0, 0))
    zero_flags = ((0,) * 5,) * len(prefix)
    zero_boundaries = ((False, False),) * len(prefix)
    context = list(bpe.tokens(passage, keep_space=False))
    context_flags = []
    for i, item in enumerate(context):
        gap = passage[context[i-1].end:item.start] if i else ''
        context_flags.append((item.piece in common, stem(item.piece) in stems,
                              item.piece[0].isdecimal(), '\n' in gap, len(gap) >= 2))
    for start in range(0, len(context), config.stride):
        entries = context[start:start+config.passage_tokens]
        offsets = tuple((item.start,item.end) for item in entries)
        target = None
        if gold:
            begins = {item.start:i for i,item in enumerate(entries) if item.starts_character}
            finishes = {item.end:i for i,item in enumerate(entries) if item.ends_character}
            left,right = begins.get(gold['start']), finishes.get(gold['end'])
            if left is not None and right is not None and left <= right < left + config.max_answer_tokens:
                target = (len(prefix)+left,len(prefix)+right)
        yield Window(row, prefix+tuple(item.id for item in entries), len(prefix), offsets, target,
                     zero_flags+tuple(context_flags[start:start+len(entries)]),
                     prefix_subwords+tuple(subwords(item.piece) for item in entries),
                     zero_boundaries+tuple((item.starts_character,item.ends_character) for item in entries))
        if start+config.passage_tokens >= len(context):
            break


def prepare_windows(rows, bpe, config, *, train=False):
    usable, windows_, skipped = [], [], Counter()
    for row in rows:
        group = list(qa_windows(row['question'],row['passage'],bpe,config,len(usable),row.get('answer_span')))
        if not group or (train and row.get('answer_span') and not any(window.target for window in group)):
            skipped['empty_or_unrepresentable'] += 1
            continue
        if train:
            positives = [window for window in group if window.target]
            # Human unanswerable examples supply the negatives. Keep one bounded view per row.
            group = positives[:1] if positives else group[:1]
        usable.append(row)
        windows_.extend(group)
    return usable, windows_, dict(skipped)


@torch.inference_mode()
def predict_bpe(model, windows_, rows, device, batch_size=32, with_loss=False, span_limit=None):
    model.eval()
    results = [None]*len(rows)
    loss_sum = 0.
    for group in grouped(windows_,batch_size):
        ids, mask, targets = batch(group,device)
        scored, loss = conditioned_forward(model,ids,mask,group,targets if with_loss else None,span_limit=span_limit)
        if loss is not None:
            loss_sum += float(loss)*len(group)
        scores, begins, ends = (item.tolist() for item in scored)
        for item,score,left,right in zip(group,scores,begins,ends):
            if results[item.row] is None or score>results[item.row]['score']:
                results[item.row] = dict(score=score,span=source_span(item,left,right,rows[item.row]['passage']))
    return results, loss_sum/max(1,len(windows_))


def coverage(rows, bpe):
    examples = list(rows)
    text = {row['passage'] for row in examples} | {row['question'] for row in examples}
    bytes_ = tokens_ = unknown = 0
    for content in text:
        bytes_ += len(content.encode('utf-8'))
        for token in bpe.tokens(content):
            tokens_ += 1
            unknown += token.id == 1
    windows_with_gold = sum(any(w.target for w in qa_windows(row['question'], row['passage'], bpe, CONFIG,
                                                            gold=row['answer_span']))
                            for row in examples if row['answer_span'])
    return dict(texts=len(text),utf8_bytes=bytes_,tokens=tokens_,unknown_tokens=unknown,
                gold_expected=sum(bool(row['answer_span']) for row in examples),gold_representable=windows_with_gold)
