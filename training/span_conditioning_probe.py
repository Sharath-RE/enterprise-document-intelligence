"""Matched QA continuation with and without same-passage answer competitors."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
from time import perf_counter

import torch

from evaluation.span_rank_diagnosis import collect, comparison, variants
from training.bpe_span import prepare_windows
from training.dataset import normalized
from training.extractive_dataset import digest
from training.mlm_qa_comparison import write_report
from training.span_learning_probe import development
from training.train_bpe_qa import calibrate_coverage, load_bpe_model, optimize, sample_training
from training.train_span_qa import get_device, grouped, memory, save

SEED = 4900
EPOCHS = 2
BATCH = 32
ABSENT = (-100, -100)


def competing_spans(rows, windows, max_tokens):
    siblings = defaultdict(list)
    for row in rows:
        if row['answerable']:
            siblings[row['passage']].append(row)
    result = {}
    for row, window in zip(rows, windows):
        if not window.target:
            continue
        bounds = window.boundaries[window.prefix:]
        starts = {offset[0]: i for i, (offset, flags) in enumerate(zip(window.offsets, bounds)) if flags[0]}
        ends = {offset[1]: i for i, (offset, flags) in enumerate(zip(window.offsets, bounds)) if flags[1]}
        gold = variants(row)
        gold_texts = {normalized(span['text']) for span in gold}
        choices = []
        for other in siblings[row['passage']]:
            if normalized(other['question']) == normalized(row['question']):
                continue
            for alternative in variants(other):
                at, stop = alternative['start'], alternative['end']
                if (normalized(alternative['text']) in gold_texts or
                    any(at < span['end'] and span['start'] < stop for span in gold)):
                    continue
                left, right = starts.get(at), ends.get(stop)
                if left is not None and right is not None and left <= right < left + max_tokens:
                    choices.append((abs(at - gold[0]['start']), left + window.prefix, right + window.prefix))
        if choices:
            _, left, right = min(choices)
            result[window.row] = left, right
    return result


def assess(model, bpe, calibration, held, device):
    model.eval()
    calibration_predictions = collect(model, bpe, calibration, device)
    predictions = collect(model, bpe, held, device)
    threshold, utility = calibrate_coverage(calibration, calibration_predictions)
    legacy, legacy_utility = calibrate_coverage(calibration, calibration_predictions, allow_below_abstention=True)
    return dict(raw=comparison(held, predictions, -float('inf')),
                fixed=comparison(held, predictions, threshold), legacy=comparison(held, predictions, legacy),
                calibration_fixed=comparison(calibration, calibration_predictions, threshold),
                calibration_legacy=comparison(calibration, calibration_predictions, legacy),
                threshold=threshold, utility=utility, legacy_threshold=legacy, legacy_utility=legacy_utility)


def experiment(args):
    device = get_device(args.device, 4)
    train, calibration, held, hashes = development(args.dataset)
    start, bpe, state = load_bpe_model(args.checkpoint, device)
    if state['split_sha256'] != hashes:
        raise ValueError('Checkpoint and frozen dataset differ.')
    rows, windows, skipped = prepare_windows(sample_training(train, 4200), bpe, start.config, train=True)
    competitors = competing_spans(rows, windows, start.config.max_answer_tokens)
    if not competitors:
        raise ValueError('No competing annotated spans in training.')
    args.output.mkdir(parents=True, exist_ok=False)
    report = dict(checkpoint_sha256=digest(args.checkpoint), split_sha256=hashes, device=str(device), seed=SEED,
                  batch=BATCH, epochs=EPOCHS, rows=len(rows), skipped=skipped,
                  tokens_per_epoch=sum(len(w.ids) for w in windows), paired_rows=len(competitors),
                  baseline=assess(start, bpe, calibration, held, device), arms={})
    write_report(args.output, report)
    print(json.dumps({'rows':len(rows), 'paired_rows':len(competitors)}), flush=True)
    for arm in ('original_objective', 'question_margin'):
        model, _, checkpoint = load_bpe_model(args.checkpoint, device)
        optimizer = torch.optim.AdamW(model.parameters())
        optimizer.load_state_dict(checkpoint['optimizer'])
        torch.manual_seed(SEED)
        records = report['arms'][arm] = []
        if device.type == 'cuda':
            torch.cuda.reset_peak_memory_stats(device)
        for epoch in range(1, EPOCHS + 1):
            model.train()
            started = perf_counter()
            total = 0.
            for group in grouped(windows, BATCH, SEED + epoch):
                other = None
                if arm == 'question_margin':
                    other = torch.tensor([competitors.get(window.row, ABSENT) for window in group], device=device)
                total += len(group) * optimize(model, optimizer, group, device, distractors=other)
            seconds = perf_counter() - started
            scored = assess(model, bpe, calibration, held, device)
            records.append(dict(epoch=epoch, train_loss=total / len(rows), train_seconds=seconds,
                                memory=memory(device), **scored))
            save(args.output / f'{arm}_epoch_{epoch}.pt', dict(model=model.state_dict(), optimizer=optimizer.state_dict(),
                 config=checkpoint['config'], merges=bpe.merges, split_sha256=hashes, epoch=checkpoint['epoch'] + epoch,
                 threshold=scored['threshold'], experiment=arm))
            write_report(args.output, report)
            print(json.dumps({'arm':arm, 'epoch':epoch, 'raw_exact':scored['raw']['exact_source_spans'],
                              'fixed_exact':scored['fixed']['exact_source_spans'], 'assertions':scored['fixed']['assertions'],
                              'seconds':seconds}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset', type=Path)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--device', choices=('auto', 'cpu', 'cuda'), default='auto')
    experiment(parser.parse_args())
