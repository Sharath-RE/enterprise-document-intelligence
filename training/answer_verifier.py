"""Cross-fitted candidate verification on the frozen human QA development data."""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
from time import perf_counter
from zlib import crc32

import torch
from torch import nn

from evaluation.lexical_span_probe import words
from training.answer_candidates import fit_idf, question_type
from training.candidate_ranker import CandidateRanker, GATE, batches, chosen, encode, evaluate, losses, packed
from training.extractive_dataset import digest
from training.mlm_qa_comparison import write_report
from training.span_learning_probe import development
from training.train_bpe_qa import answer_scores, metrics
from training.train_span_qa import get_device, memory, save


SEED = 5101
FOLDS = 3
TOP = 8
HASH_FEATURES = 128
RANK_EPOCHS = 6
VERIFY_EPOCHS = 10
COVERAGES = (.02, .05, .10, .20, .40, .60, 1.)


def groups_for_folds(rows):
    """Keep each article and any exact shared passage in one partition."""
    parents = {row['document_group']: row['document_group'] for row in rows}

    def root(key):
        while key != parents[key]:
            key = parents[key]
        return key

    owners = {}
    for row in rows:
        group = row['document_group']
        previous = owners.setdefault(row['passage'], group)
        a, b = sorted((root(previous), root(group)))
        parents[b] = a

    def assignment(group):
        key = root(group).encode()
        if int.from_bytes(sha256(b'phase51 anchor:' + key).digest()[:4], 'big') % 5 == 0:
            return -1
        return int.from_bytes(sha256(b'phase51 fold:' + key).digest()[:4], 'big') % FOLDS

    return [assignment(row['document_group']) for row in rows]


def fit_ranker(examples, device, seed):
    size = sum(len(example.features) for example in examples)
    mean = sum(example.features.sum(0) for example in examples) / size
    variance = sum((example.features - mean).square().sum(0) for example in examples) / size
    torch.manual_seed(seed)
    model = CandidateRanker(mean, variance.sqrt().clamp_min(.05)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002)
    curve = []
    for epoch in range(1, RANK_EPOCHS + 1):
        model.train()
        total, started = 0., perf_counter()
        for group in batches(examples, seed + epoch):
            features, present, gold, hard, labels = packed(group, device)
            scores, logits = model(features, present)
            wrong = scores.detach().masked_fill(gold, -torch.inf)
            values, indices = wrong.topk(min(5, wrong.shape[1]), dim=1)
            mined = torch.zeros_like(hard).scatter_(1, indices, values.isfinite())
            loss, _ = losses(scores, logits, gold, hard.float() + .5 * mined, labels)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            total += float(loss.detach()) * len(group)
        curve.append(dict(epoch=epoch, loss=total / len(examples), seconds=perf_counter() - started))
    return model, curve


def evidence_features(example, index, rank, score, log_share, leader, gap, answerability):
    left, right = example.offsets[index]
    row = example.row
    text, question = row['passage'], row['question']
    query, answer = set(words(question)), set(words(text[left:right]))
    before, after = words(text[max(0, left - 160):left]), words(text[right:right + 160])
    nearby = set(before[-8:] + after[:8])
    kind = question_type(question)
    features = [0.] * HASH_FEATURES
    for label, terms in (('q', query), ('a', answer), ('near', nearby),
                         ('left-match', query & set(before[-8:])), ('right-match', query & set(after[:8])),
                         (kind, set(before[-3:] + after[:3]))):
        for term in terms:
            hashed = crc32(f'{label}:{term}'.encode())
            features[hashed % HASH_FEATURES] += 1. if hashed & (1 << 31) else -1.
    extras = (score, log_share, leader - score, gap, answerability, math.log1p(rank),
              len(query & nearby) / max(1, len(query)), len(query & answer) / max(1, len(answer)),
              len(before), len(after), text.casefold().count(text[left:right].casefold()))
    return [*example.features[index].tolist(), *extras, *features]


@torch.inference_mode()
def rank_profiles(model, examples, device):
    model.eval()
    profiles = []
    for group in batches(examples):
        features, present, _, _, _ = packed(group, device)
        scores, answerability = model(features, present)
        for example, raw, answer_logit in zip(group, scores.cpu(), answerability.tolist()):
            valid = raw[:len(example.offsets)]
            order = torch.argsort(valid, descending=True, stable=True)[:TOP].tolist()
            share = valid.log_softmax(0)
            leader = float(valid[order[0]])
            gap = leader - float(valid[order[1]]) if len(order) > 1 else 0.
            matrix = [evidence_features(example, index, rank, float(valid[index]), float(share[index]), leader, gap,
                                        answer_logit) for rank, index in enumerate(order)]
            candidates = [chosen(example, index, answer_logit + float(share[index]), answer_logit) for index in order]
            profiles.append((torch.tensor(matrix), example.gold[order], candidates))
    return profiles


class AnswerVerifier(nn.Module):
    def __init__(self, mean, scale):
        super().__init__()
        self.register_buffer('mean', mean)
        self.register_buffer('scale', scale)
        self.classify = nn.Sequential(nn.Linear(mean.numel(), 48), nn.GELU(), nn.Dropout(.15), nn.Linear(48, 1))

    def forward(self, features):
        return self.classify(((features - self.mean) / self.scale).clamp(-8, 8)).squeeze(-1)


def fit_verifier(profiles, device):
    features = torch.cat([part[0] for part in profiles])
    labels = torch.cat([part[1] for part in profiles]).float().to(device)
    torch.manual_seed(SEED)
    model = AnswerVerifier(features.mean(0), features.std(0, unbiased=False).clamp_min(.1)).to(device)
    features = features.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.03)
    curve = []
    for epoch in range(1, VERIFY_EPOCHS + 1):
        total, started = 0., perf_counter()
        model.train()
        for indices in torch.randperm(len(labels), device=device).split(256):
            loss = nn.functional.binary_cross_entropy_with_logits(model(features[indices]), labels[indices])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total += float(loss.detach()) * len(indices)
        curve.append(dict(epoch=epoch, loss=total / len(labels), seconds=perf_counter() - started))
    return model.eval(), curve


@torch.inference_mode()
def verified_predictions(model, profiles, device, *, rerank):
    predictions = []
    for matrix, _, choices in profiles:
        scores = model(matrix.to(device))
        index = int(scores.argmax()) if rerank else 0
        predictions.append(dict(choices[index], score=float(scores[index]), ranker_index=index))
    return predictions


def confidence_map(rows, predictions):
    """Fit a monotone sigmoid to exact source correctness on calibration rows only."""
    if any(row['split'] != 'validation' for row in rows):
        raise ValueError('Confidence calibration requires validation examples.')
    scores = torch.tensor([guess['score'] for guess in predictions], dtype=torch.float64)
    labels = torch.tensor([answer_scores(row, guess['span'])[0] for row, guess in zip(rows, predictions)],
                          dtype=torch.float64)
    if labels.min() == labels.max():
        return 0., math.log((1 + float(labels.sum())) / (1 + len(labels) - float(labels.sum())))
    weights = torch.zeros(2, dtype=torch.float64, requires_grad=True)
    optimizer = torch.optim.LBFGS([weights], max_iter=50, line_search_fn='strong_wolfe')

    def closure():
        optimizer.zero_grad()
        loss = nn.functional.binary_cross_entropy_with_logits(nn.functional.softplus(weights[0]) * scores + weights[1],
                                                             labels) + .001 * weights.square().sum()
        loss.backward()
        return loss

    optimizer.step(closure)
    return float(nn.functional.softplus(weights[0]).detach()), float(weights[1].detach())


def tradeoff(calibration, cal, held, predictions):
    slope, bias = confidence_map(calibration, cal)
    ordered = sorted((guess['score'] for guess in cal), reverse=True)
    points = []
    for target in COVERAGES:
        threshold = ordered[math.ceil(target * len(ordered)) - 1] if target < 1. else -float('inf')
        points.append(dict(target_calibration_coverage=target, calibration=metrics(calibration, cal, threshold),
                           comparison=metrics(held, predictions, threshold)))
    probabilities = torch.sigmoid(torch.tensor([slope * guess['score'] + bias for guess in predictions]))
    labels = torch.tensor([answer_scores(row, guess['span'])[0] for row, guess in zip(held, predictions)])
    return dict(platt_slope=slope, platt_intercept=bias, comparison_brier=float((probabilities - labels).square().mean()),
                coverage_curve=points)


def experiment(args):
    device = get_device(args.device, 4)
    train_rows, calibration, held, hashes = development(args.dataset)
    previous = torch.load(args.baseline, map_location=device, weights_only=True)
    if previous['split_sha256'] != hashes:
        raise ValueError('Phase 50 checkpoint uses a different frozen dataset.')
    args.output.mkdir(parents=True, exist_ok=False)
    folds = groups_for_folds(train_rows)
    anchor = [row for row, fold in zip(train_rows, folds) if fold == -1]
    idf = fit_idf(anchor)
    training = encode(train_rows, idf, training=True)
    report = dict(device=str(device), seed=SEED, split_sha256=hashes, baseline_sha256=digest(args.baseline),
                  anchor_rows=len(anchor), anchor_groups=len({row['document_group'] for row in anchor}), folds=[], top=TOP)
    write_report(args.output, report)
    all_profiles = []
    for fold in range(FOLDS):
        fit = [example for example, part in zip(training, folds) if part != fold]
        withheld = [example for example, part in zip(training, folds) if part == fold]
        train_groups = {example.row['document_group'] for example in fit}
        withheld_groups = {example.row['document_group'] for example in withheld}
        train_passages = {example.row['passage'] for example in fit}
        if train_groups & withheld_groups or any(example.row['passage'] in train_passages for example in withheld):
            raise ValueError('Cross-fitting would leak held-out training examples.')
        model, curve = fit_ranker(fit, device, SEED + fold)
        profiles = rank_profiles(model, withheld, device)
        all_profiles.extend(profiles)
        record = dict(fold=fold, fit_rows=len(fit), withheld_rows=len(withheld), fit_groups=len(train_groups),
                      withheld_groups=len(withheld_groups), withheld_ids=[example.row['id'] for example in withheld],
                      hard_fit_candidates=sum(int(example.hard.sum()) for example in fit), curve=curve)
        report['folds'].append(record)
        save(args.output / f'fold_{fold}.pt', dict(model=model.state_dict(), idf=idf, split_sha256=hashes, fold=fold))
        write_report(args.output, report)
        print(json.dumps({key: value for key, value in record.items() if key != 'withheld_ids'}), flush=True)

    verifier, verifier_curve = fit_verifier(all_profiles, device)
    report['verifier'] = dict(training_questions=len(all_profiles), candidates=sum(len(item[1]) for item in all_profiles),
        exact_candidates=sum(int(item[1].sum()) for item in all_profiles), parameters=sum(p.numel() for p in verifier.parameters()),
        candidate_rows_from_unanswerables=sum(len(profile[1]) for profile, example in zip(all_profiles,
            [example for fold in range(FOLDS) for example, part in zip(training, folds) if part == fold])
            if not example.row['answerable']), curve=verifier_curve)
    save(args.output / 'verifier.pt', dict(model=verifier.state_dict(), split_sha256=hashes, top=TOP))
    model, rank_curve = fit_ranker(training, device, SEED + FOLDS)
    save(args.output / 'ranker.pt', dict(model=model.state_dict(), idf=idf, split_sha256=hashes, epochs=RANK_EPOCHS))
    report['ranker_curve'] = rank_curve
    cal_examples, held_examples = encode(calibration, idf), encode(held, idf)
    cal_profiles, held_profiles = rank_profiles(model, cal_examples, device), rank_profiles(model, held_examples, device)
    baseline = CandidateRanker(previous['model']['mean'], previous['model']['scale']).to(device)
    baseline.load_state_dict(previous['model'])
    old_cal, old_held = [rank_profiles(baseline, encode(rows, previous['idf']), device) for rows in (calibration, held)]
    settings = {
        'phase50': ([profile[2][0] for profile in old_cal], [profile[2][0] for profile in old_held]),
        'new_ranker': ([profile[2][0] for profile in cal_profiles], [profile[2][0] for profile in held_profiles]),
        'verify_top1': (verified_predictions(verifier, cal_profiles, device, rerank=False),
                        verified_predictions(verifier, held_profiles, device, rerank=False)),
        'verify_rerank': (verified_predictions(verifier, cal_profiles, device, rerank=True),
                          verified_predictions(verifier, held_profiles, device, rerank=True)),
    }
    report['results'] = {name: dict(**evaluate(calibration, cal, held, predictions),
                         **tradeoff(calibration, cal, held, predictions)) for name, (cal, predictions) in settings.items()}
    # Choose the verification protocol from calibration alone. Tie-break in favor of preserving rank order.
    key = max(('verify_top1', 'verify_rerank'), key=lambda name: report['results'][name]['calibration_utility']
              if report['results'][name]['calibration_utility'] is not None else .25)
    report['selected_policy'] = key
    report['candidate_recall'] = dict(answerable=sum(row['answerable'] for row in held),
        all=sum(bool(example.gold.any()) for example in held_examples), top8=sum(bool(profile[1].any()) for profile in held_profiles))
    after, before = [report['results'][name]['retained'] for name in (key, 'phase50')]
    report['fresh_pdf_gate'] = dict(exact=after['exact_source_spans'] / after['answerable'] >= GATE['min_exact_fraction'],
        coverage=after['answer_coverage'] >= GATE['min_coverage'], precision=after['accepted_exact_precision'] >= GATE['min_exact_precision'],
        abstention=after['abstention_accuracy'] >= GATE['min_correct_abstention'],
        beats_phase50=after['exact_source_spans'] > before['exact_source_spans'] and
                      after['accepted_exact_precision'] > before['accepted_exact_precision'])
    report['fresh_pdf_gate']['passed'] = all(report['fresh_pdf_gate'].values())
    report['memory'] = memory(device)
    write_report(args.output, report)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset', type=Path)
    parser.add_argument('baseline', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--device', choices=('auto', 'cpu', 'cuda'), default='auto')
    experiment(parser.parse_args())
