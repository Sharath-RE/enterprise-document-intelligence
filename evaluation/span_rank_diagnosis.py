"""Trace saved byte-span QA models before abstention on frozen validation passages."""
import argparse
from collections import Counter, defaultdict
from itertools import combinations
import json
from pathlib import Path
from statistics import median

import torch

from evaluation.lexical_span_probe import lexical
from training.bpe_span import prepare_windows, qa_windows
from training.extractive_dataset import digest
from training.span_learning_probe import development
from training.span_qa import batch, evidence_batch, objective, source_span, span_choices
from training.train_bpe_qa import answer_scores, calibrate_coverage, load_bpe_model, metrics, sample_training
from training.train_span_qa import get_device, grouped


def masked_outputs(model, ids, passage, group):
    features = evidence_batch(group, ids.shape[1], ids.device)
    (start, end, answerable), encoded = model(ids, passage, features, context=True)
    boundaries = torch.tensor([window.boundaries + ((False, False),) * (ids.shape[1] - len(window.ids))
                               for window in group], device=ids.device)
    return (start.masked_fill(~boundaries[..., 0], -torch.inf),
            end.masked_fill(~boundaries[..., 1], -torch.inf), answerable), encoded


def source_ranks(window, variants, start, end, limit):
    start = start[window.prefix:len(window.ids)]
    end = end[window.prefix:len(window.ids)]
    finite_starts, finite_ends = start.isfinite(), end.isfinite()
    positions = torch.arange(len(start))
    valid = finite_starts[:, None] & finite_ends[None, :]
    valid &= (positions[None, :] >= positions[:, None]) & (positions[None, :] < positions[:, None] + limit)
    joint = start[:, None] + end[None, :]
    result = []
    for gold in variants:
        left = [i for i, (at, _) in enumerate(window.offsets) if at == gold['start'] and finite_starts[i]]
        right = [i for i, (_, at) in enumerate(window.offsets) if at == gold['end'] and finite_ends[i]]
        for i in left:
            for j in right:
                if valid[i, j]:
                    result.append((int((start > start[i]).sum()) + 1, int((end > end[j]).sum()) + 1,
                                   int(((joint > joint[i, j]) & valid).sum()) + 1))
    return result


def variants(row):
    return row.get('alternatives') or ([row['answer_span']] if row['answer_span'] else [])


def same_passage_pairs(rows):
    by_passage = defaultdict(list)
    for index, row in enumerate(rows):
        if row['answerable']:
            by_passage[row['passage']].append(index)
    return [(i, j) for indices in by_passage.values() for i, j in combinations(indices, 2)
            if rows[i]['question'] != rows[j]['question'] and
            all(a['text'].casefold() != b['text'].casefold() and (a['end'] <= b['start'] or b['end'] <= a['start'])
                for a in variants(rows[i]) for b in variants(rows[j]))]


def question_pairs(rows, predictions, pairs):
    return dict(pairs=len(pairs), changed=sum(predictions[i]['span'] != predictions[j]['span'] for i, j in pairs),
                both_exact=sum(answer_scores(rows[i], predictions[i]['span'])[0] and
                               answer_scores(rows[j], predictions[j]['span'])[0] for i, j in pairs))


@torch.inference_mode()
def collect(model, bpe, rows, device, *, ranks=False):
    rows, windows, _ = prepare_windows(rows, bpe, model.config)
    result = [None] * len(rows)
    all_ranks = [[] for _ in rows]
    for group in grouped(windows, 32):
        ids, passage, _ = batch(group, device)
        output, encoded = masked_outputs(model, ids, passage, group)
        score, begin, end = span_choices(output, passage, model.config.max_answer_tokens)
        verifier = model.verify_span(encoded, begin, end)
        values = zip((score + verifier).tolist(), begin.tolist(), end.tolist(), output[2].tolist(), verifier.tolist())
        start_logits, end_logits = output[0].cpu(), output[1].cpu()
        for index, (window, (confidence, left, right, answerable, verify)) in enumerate(zip(group, values)):
            row = rows[window.row]
            gold = variants(row)
            local = source_ranks(window, gold, start_logits[index], end_logits[index],
                                 model.config.max_answer_tokens) if ranks and gold else []
            all_ranks[window.row].extend(local)
            if result[window.row] is None or confidence > result[window.row]['score']:
                result[window.row] = dict(score=confidence, span=source_span(window, left, right, row['passage']),
                                          answerability_logit=answerable, verifier_logit=verify,
                                          selected_window_ranks=rank_summary(local))
    for guess, gold in zip(result, all_ranks):
        guess['best_window_ranks'] = rank_summary(gold)
    return result


def rank_summary(items):
    return {name: min(scores) for name, scores in zip(('start', 'end', 'span'), zip(*items))}


def inspect_training(model, bpe, train, device):
    sampled = sample_training(train, 4200)
    rows, encoded, skipped = prepare_windows(sampled, bpe, model.config, train=True)
    flags = Counter()
    for row in sampled:
        gold = variants(row)
        if not gold:
            continue
        targets = [any(w.target for w in qa_windows(row['question'], row['passage'], bpe, model.config, gold=alt))
                   for alt in gold]
        flags.update({'positive_rows': 1, 'multiple_annotations': int(len(gold) > 1),
                      'primary_unrepresentable': int(not targets[0]), 'alternative_only': int(not targets[0] and any(targets)),
                      'invalid_source_offsets': sum(row['passage'][alt['start']:alt['end']] != alt['text'] for alt in gold)})
    for row, window in zip(rows, encoded):
        if window.target:
            assert source_span(window, *window.target, row['passage']) == row['answer_span']
    group = next(iter(grouped(encoded, 32, 4802)))
    ids, passage, labels = batch(group, device)
    output, encoding = masked_outputs(model, ids, passage, group)
    _, begin, end = span_choices(output, passage, model.config.max_answer_tokens)
    confidence = model.verify_span(encoding, begin, end)
    positive = labels[:, 0] >= 0
    selected = torch.nn.functional.binary_cross_entropy_with_logits(confidence,
        ((begin == labels[:, 0]) & (end == labels[:, 1])).float())
    gold_logit = model.verify_span(encoding, *labels.clamp_min(0).unbind(1))
    gold_loss = (torch.nn.functional.softplus(-gold_logit) * positive).sum() / positive.sum().clamp_min(1)
    answerable = torch.nn.functional.binary_cross_entropy_with_logits(output[2], positive.float())
    heads = [model.words.weight, model.encoder.layers[0].self_attn.in_proj_weight, model.span.weight,
             model.answerable.weight, model.verify[0].weight]
    gradients = {}
    for name, loss in (('endpoints', objective(output, labels) - answerable), ('answerability', answerable),
                       ('selected_verifier', .5 * selected), ('gold_verifier', .5 * gold_loss)):
        grads = torch.autograd.grad(loss, heads, retain_graph=True, allow_unused=True)
        gradients[name] = dict(loss=float(loss.detach()), norms={key: float(value.norm()) if value is not None else None
            for key, value in zip(('embedding', 'attention', 'span', 'answerability', 'verifier'), grads)})
    return dict(counts=flags, skipped=skipped, gradients=gradients, batch_positives=int(positive.sum()),
                illegal_selected=sum(not (window.boundaries[left][0] and window.boundaries[right][1])
                                     for window, left, right in zip(group, begin.tolist(), end.tolist())))


def comparison(rows, guesses, threshold):
    result = metrics(rows, guesses, threshold)
    labels = [row['answerable'] for row in rows]
    for key in ('answerability_logit', 'score'):
        if key in guesses[0]:
            positive = [guess[key] for guess, label in zip(guesses, labels) if label]
            negative = [guess[key] for guess, label in zip(guesses, labels) if not label]
            result[key] = dict(positive_at_zero=sum(x >= 0 for x in positive), negative_at_zero=sum(x >= 0 for x in negative),
                               auroc=sum((x > y) + .5 * (x == y) for x in positive for y in negative) / (len(positive) * len(negative)))
    return result


def diagnose(args):
    device = get_device(args.device, 4)
    train, calibration, held, hashes = development(args.dataset)
    lexical_cal, lexical_held = [lexical(row) for row in calibration], [lexical(row) for row in held]
    threshold, _ = calibrate_coverage(calibration, lexical_cal, allow_below_abstention=True)
    exact = [i for i, (row, guess) in enumerate(zip(held, lexical_held)) if answer_scores(row, guess['span'])[0]]
    pairs = same_passage_pairs(held)
    shuffled = [dict(row, question=next(held[(index + gap) % len(held)]['question'] for gap in range(109, len(held))
                                     if held[(index + gap) % len(held)]['document_group'] != row['document_group']))
                for index, row in enumerate(held)]
    report = dict(split_sha256=hashes, lexical_calibrated=comparison(held, lexical_held, threshold),
                  lexical_safe=comparison(held, lexical_held, calibrate_coverage(calibration, lexical_cal)[0]),
                  lexical_raw=comparison(held, lexical_held, -float('inf')),
                  lexical_same_passage=question_pairs(held, lexical_held, pairs), models={})
    traces = {i: dict(id=held[i]['id'], question=held[i]['question'], gold=variants(held[i]), lexical=lexical_held[i],
                      shuffled_question=shuffled[i]['question'], models={}) for i in exact}
    for path in args.checkpoint:
        model, bpe, state = load_bpe_model(path, device)
        raw = collect(model, bpe, held, device, ranks=True)
        changed = collect(model, bpe, shuffled, device)
        corrected, utility = calibrate_coverage(calibration, collect(model, bpe, calibration, device))
        for index in exact:
            traces[index]['models'][path.stem] = dict(original=raw[index], other_question=changed[index])
        ranks = [raw[i]['best_window_ranks'] for i in exact if raw[i]['best_window_ranks']]
        report['models'][path.stem] = dict(sha256=digest(path), raw=comparison(held, raw, -float('inf')),
            saved_threshold=comparison(held, raw, state['threshold']), lexical_exact_representable=len(ranks),
            corrected_threshold=comparison(held, raw, corrected), corrected_utility=utility,
            lexical_exact_median_ranks={key: median(value[key] for value in ranks) for key in ('start', 'end', 'span')},
            lexical_exact_top10_spans=sum(value['span'] <= 10 for value in ranks),
            shuffled_raw=comparison(held, changed, -float('inf')),
            same_passage_questions=question_pairs(held, raw, pairs),
            spans_changed=sum(left['span'] != right['span'] for left, right in zip(raw, changed)),
            lexical_exact_spans_changed=sum(raw[i]['span'] != changed[i]['span'] for i in exact))
        if path.stem == 'self_pretrained_epoch_3':
            report['training_inspection'] = inspect_training(model, bpe, train, device)
    report['lexical_exact_traces'] = list(traces.values())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x', encoding='utf-8') as stream:
        json.dump(report, stream, indent=2, allow_nan=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('checkpoint', type=Path, nargs='+')
    parser.add_argument('--device', choices=('auto', 'cpu', 'cuda'), default='auto')
    diagnose(parser.parse_args())
