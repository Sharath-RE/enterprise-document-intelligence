"""Train an offline candidate-span ranker and an independent answerability head."""
import argparse
from collections import defaultdict
from dataclasses import dataclass
import json
from pathlib import Path
from random import Random
from time import perf_counter

import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence

from evaluation.lexical_span_probe import lexical
from evaluation.span_rank_diagnosis import collect, comparison, variants
from training.answer_candidates import MAX_CANDIDATES, fit_idf, propose
from training.dataset import normalized
from training.extractive_dataset import digest
from training.mlm_qa_comparison import write_report
from training.span_learning_probe import development
from training.train_bpe_qa import calibrate_coverage, load_bpe_model
from training.train_span_qa import get_device, memory, save


SEED = 5001
BATCH = 32
WIDTH = 48
GATE = dict(min_exact_fraction=.10, min_coverage=.10, min_exact_precision=.50, min_correct_abstention=.60)


@dataclass
class Example:
    row: dict
    offsets: list
    features: torch.Tensor
    gold: torch.Tensor
    hard: torch.Tensor


def encode(rows, idf, *, training=False):
    other_answers = defaultdict(list)
    if training:
        for row in rows:
            if row['split'] != 'train':
                raise ValueError('Hard negatives must come from training.')
            if row['answerable']:
                other_answers[row['passage']].append((row['question'], variants(row)))
    result = []
    for row in rows:
        gold = variants(row)
        spans = propose(row['question'], row['passage'], idf)
        if not spans:
            # The development corpus is expected to contain readable words in every passage.
            raise ValueError(f"No answer candidates for {row['id']}.")
        coordinates = [(span.start, span.end) for span in spans]
        gold_offsets = {(span['start'], span['end']) for span in gold}
        gold_text = {normalized(span['text']) for span in gold}
        negatives = set()
        if gold and training:
            for question, alternatives in other_answers[row['passage']]:
                if normalized(question) == normalized(row['question']):
                    continue
                for span in alternatives:
                    left, right = span['start'], span['end']
                    if normalized(span['text']) not in gold_text and all(
                        right <= answer['start'] or answer['end'] <= left for answer in gold
                    ):
                        negatives.add((left, right))
        result.append(Example(row, coordinates, torch.tensor([span.features for span in spans]),
                              torch.tensor([span in gold_offsets for span in coordinates]),
                              torch.tensor([span in negatives for span in coordinates])))
    return result


class CandidateRanker(nn.Module):
    def __init__(self, mean, scale):
        super().__init__()
        self.register_buffer('mean', mean)
        self.register_buffer('scale', scale)
        self.encoder = nn.Sequential(nn.Linear(mean.numel(), WIDTH), nn.GELU(), nn.Linear(WIDTH, WIDTH), nn.GELU())
        self.rank = nn.Linear(WIDTH, 1)
        self.answerable = nn.Sequential(nn.Linear(WIDTH * 2, 24), nn.GELU(), nn.Linear(24, 1))

    def forward(self, features, present):
        hidden = self.encoder((features - self.mean) / self.scale)
        scores = self.rank(hidden).squeeze(-1).masked_fill(~present, -torch.inf)
        pooled = (hidden * present.unsqueeze(-1)).sum(1) / present.sum(1, keepdim=True)
        best = scores.argmax(1)
        top = hidden[torch.arange(len(best), device=best.device), best]
        answerability = self.answerable(torch.cat((pooled, top.detach()), dim=1)).squeeze(-1)
        return scores, answerability


def packed(group, device):
    features = pad_sequence([example.features for example in group], batch_first=True).to(device)
    present = torch.arange(features.size(1), device=device)[None, :] < torch.tensor(
        [len(example.offsets) for example in group], device=device)[:, None]
    gold = pad_sequence([example.gold for example in group], batch_first=True).to(device)
    hard = pad_sequence([example.hard for example in group], batch_first=True).to(device)
    answerable = torch.tensor([example.row['answerable'] for example in group], dtype=torch.float32, device=device)
    return features, present, gold, hard, answerable


def losses(scores, answerability, gold, hard, labels):
    eligible = gold.any(1)
    classification = nn.functional.binary_cross_entropy_with_logits(answerability, labels)
    if not eligible.any():
        return classification, classification
    options = scores[eligible]
    positives = gold[eligible]
    normalizer = (options + hard[eligible] * 1.1).logsumexp(1)
    correct = options.masked_fill(~positives, -torch.inf).logsumexp(1)
    ranking = (normalizer - correct).mean()
    return ranking + classification, classification


def batches(examples, seed=None):
    indices = list(range(len(examples)))
    if seed is not None:
        Random(seed).shuffle(indices)
    for at in range(0, len(indices), BATCH):
        yield [examples[index] for index in indices[at:at + BATCH]]


def gold_ranks(examples, scores):
    result = []
    for example, ranking in zip(examples, scores):
        ordering = torch.argsort(ranking[:len(example.offsets)], descending=True, stable=True)
        found = example.gold[ordering].nonzero(as_tuple=True)[0]
        result.append(int(found[0]) + 1 if len(found) else 0)
    return result


def proposal_report(examples, ranks=None):
    proposed = sum(bool(example.gold.any()) for example in examples)
    supported = sum(example.row['answerable'] for example in examples)
    result = dict(cases=len(examples), answerable=supported, proposed_gold=proposed,
                  candidate_recall=proposed / max(1, supported), candidates=sum(len(example.offsets) for example in examples),
                  hard_rows=sum(bool(example.hard.any()) for example in examples),
                  hard_candidates=sum(int(example.hard.sum()) for example in examples))
    if ranks is not None:
        result.update(top1=sum(rank == 1 for rank in ranks), top5=sum(0 < rank <= 5 for rank in ranks),
                      top10=sum(0 < rank <= 10 for rank in ranks),
                      mrr=sum(1 / rank for rank in ranks if rank) / max(1, supported),
                      conditional_top1=sum(rank == 1 for rank in ranks) / max(1, proposed))
    return result


def chosen(example, index, score, answerability=None):
    left, right = example.offsets[index]
    result = dict(span=dict(text=example.row['passage'][left:right], start=left, end=right), score=score)
    if answerability is not None:
        result['answerability_logit'] = answerability
    return result


@torch.inference_mode()
def predict(model, examples, device):
    model.eval()
    guesses, ranks = [], []
    classification_sum = 0.
    for group in batches(examples):
        features, present, _, _, labels = packed(group, device)
        scores, logits = model(features, present)
        classification_sum += float(nn.functional.binary_cross_entropy_with_logits(logits, labels, reduction='sum'))
        cpu_scores = scores.cpu()
        ranks.extend(gold_ranks(group, cpu_scores))
        best = scores.argmax(1)
        # Combining passage answerability and the confidence of this exact candidate is calibrated on validation.
        certainty = scores.log_softmax(1).amax(1)
        guesses.extend(chosen(example, index, confidence, answerable) for example, index, confidence, answerable in
                       zip(group, best.tolist(), (logits + certainty).tolist(), logits.tolist()))
    return guesses, ranks, classification_sum / len(examples)


def evaluate(cal_rows, cal_predictions, held_rows, held_predictions):
    threshold, utility = calibrate_coverage(cal_rows, cal_predictions)
    return dict(threshold=threshold, calibration_utility=utility,
                calibration=comparison(cal_rows, cal_predictions, threshold),
                raw=comparison(held_rows, held_predictions, -float('inf')),
                retained=comparison(held_rows, held_predictions, threshold))


def experiment(args):
    device = get_device(args.device, 4)
    train_rows, cal_rows, held_rows, hashes = development(args.dataset)
    idf = fit_idf(train_rows)
    args.output.mkdir(parents=True, exist_ok=False)
    report = dict(seed=SEED, device=str(device), split_sha256=hashes, transformer_sha256=digest(args.transformer),
                  candidate_limit=MAX_CANDIDATES, gate_requirements=GATE, curves=[])
    train = encode(train_rows, idf, training=True)
    calibration = encode(cal_rows, idf)
    held = encode(held_rows, idf)
    report['proposals'] = {split: proposal_report(rows, gold_ranks(rows, [row.features[:, 0] for row in rows]))
                           for split, rows in (('train', train), ('calibration', calibration), ('comparison', held))}
    write_report(args.output, report)
    print(json.dumps(report['proposals']), flush=True)
    total_spans = sum(len(example.features) for example in train)
    mean = sum(example.features.sum(0) for example in train) / total_spans
    variance = sum((example.features - mean).square().sum(0) for example in train) / total_spans
    torch.manual_seed(SEED)
    model = CandidateRanker(mean, variance.sqrt().clamp_min(.05)).to(device)
    report['parameters'] = sum(param.numel() for param in model.parameters())
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002)
    best, calibration_predictions = None, None
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)
    for epoch in range(1, args.epochs + 1):
        model.train()
        started = perf_counter()
        total = answerability_total = 0.
        for group in batches(train, SEED + epoch):
            features, present, gold, hard, labels = packed(group, device)
            loss, classification = losses(*model(features, present), gold, hard, labels)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            total += float(loss.detach()) * len(group)
            answerability_total += float(classification.detach()) * len(group)
        seconds = perf_counter() - started
        predictions, ranks, classification = predict(model, calibration, device)
        rank_stats = proposal_report(calibration, ranks)
        record = dict(epoch=epoch, train_loss=total / len(train), train_answerability_loss=answerability_total / len(train),
                      seconds=seconds, calibration_answerability_loss=classification,
                      calibration_ranks=rank_stats, memory=memory(device))
        report['curves'].append(record)
        criterion = rank_stats['mrr'], -classification
        if best is None or criterion > best:
            best, calibration_predictions = criterion, predictions
            report['selected_epoch'] = epoch
            save(args.output / 'best.pt', dict(model=model.state_dict(), idf=idf, epoch=epoch,
                  split_sha256=hashes, seed=SEED, candidate_limit=MAX_CANDIDATES))
        write_report(args.output, report)
        print(json.dumps(record), flush=True)

    model.load_state_dict(torch.load(args.output / 'best.pt', weights_only=True, map_location=device)['model'])
    learned, ranks, _ = predict(model, held, device)
    transformer, bpe, state = load_bpe_model(args.transformer, device)
    if state['split_sha256'] != hashes:
        raise ValueError('Transformer checkpoint has different corpus fingerprints.')
    lexical_cal, lexical_held = [lexical(row) for row in cal_rows], [lexical(row) for row in held_rows]
    historical, _ = calibrate_coverage(cal_rows, lexical_cal, allow_below_abstention=True)
    report['results'] = dict(learned=evaluate(cal_rows, calibration_predictions, held_rows, learned),
        lexical=evaluate(cal_rows, lexical_cal, held_rows, lexical_held),
        lexical_historical=comparison(held_rows, lexical_held, historical),
        transformer=evaluate(cal_rows, collect(transformer, bpe, cal_rows, device), held_rows,
                             collect(transformer, bpe, held_rows, device)))
    report['results']['learned']['ranking'] = proposal_report(held, ranks)
    tested = report['results']['learned']['retained']
    report['fresh_pdf_gate'] = {
        'exact': tested['exact_source_spans'] / tested['answerable'] >= GATE['min_exact_fraction'],
        'coverage': tested['answer_coverage'] >= GATE['min_coverage'],
        'precision': tested['accepted_exact_precision'] >= GATE['min_exact_precision'],
        'abstention': tested['abstention_accuracy'] >= GATE['min_correct_abstention'],
        'beats_lexical': tested['exact_source_spans'] > report['results']['lexical_historical']['exact_source_spans'],
    }
    report['fresh_pdf_gate']['passed'] = all(report['fresh_pdf_gate'].values())
    write_report(args.output, report)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset', type=Path)
    parser.add_argument('transformer', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--device', choices=('auto', 'cpu', 'cuda'), default='auto')
    parser.add_argument('--epochs', type=int, default=12)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error('Epochs must be positive.')
    experiment(args)
