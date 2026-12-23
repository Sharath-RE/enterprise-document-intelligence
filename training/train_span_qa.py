"""Train the Phase 41 span model, selecting checkpoints and abstention on validation."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
from random import Random
from time import perf_counter

import torch

from training.dataset import load_jsonl
from training.extractive_dataset import digest
from training.span_qa import Config, SpanEncoder, SpanVocabulary, batch, conditioned_forward, encode_rows, objective, select_spans, source_span
from training.span_qa_metrics import calibrate
from training.train_dual_encoder import peak_process_bytes


def grouped(items, size, seed=None):
    indices = list(range(len(items)))
    rng = Random(seed)
    if seed is not None:
        rng.shuffle(indices)
    batches = []
    for offset in range(0, len(indices), size * 16):
        pool = sorted(indices[offset:offset + size * 16], key=lambda i: len(items[i].ids))
        batches.extend(pool[i:i + size] for i in range(0, len(pool), size))
    if seed is not None:
        rng.shuffle(batches)
    return ([items[i] for i in group] for group in batches)


@torch.inference_mode()
def predict(model, encoded, rows, batch_size, device, *, with_loss=False):
    model.eval()
    results = [None] * len(rows)
    total_loss = 0.
    for group in grouped(encoded, batch_size):
        ids, passage, target = batch(group, device)
        if model.config.evidence_features:
            choice, loss = conditioned_forward(model, ids, passage, group, target if with_loss else None)
            scores, begins, finishes = (value.tolist() for value in choice)
        else:
            output = model(ids, passage)
            scores, begins, finishes = select_spans(output, passage, model.config.max_answer_tokens)
            loss = objective(output, target) if with_loss else None
        if with_loss:
            total_loss += float(loss) * len(group)
        for item, score, begin, finish in zip(group, scores, begins, finishes):
            current = results[item.row]
            if current is None or score > current['score']:
                results[item.row] = {'score': score, 'span': source_span(item, begin, finish, rows[item.row]['passage'])}
    return results, total_loss / len(encoded)


def save(path, payload):
    temp = path.with_suffix('.tmp')
    torch.save(payload, temp)
    temp.replace(path)


def load_model(path, device):
    state = torch.load(path, map_location='cpu', weights_only=True)
    vocabulary = SpanVocabulary(tuple(state['vocabulary']))
    model = SpanEncoder(len(vocabulary.terms), Config(**state['config'])).to(device)
    model.load_state_dict(state['model'])
    return model.eval(), vocabulary, state


def frozen_hashes(directory, names):
    recorded = json.loads((directory / 'validation_report.json').read_text(encoding='utf-8'))['file_sha256']
    hashes = {name: digest(directory / name) for name in names}
    if any(recorded.get(name) != value for name, value in hashes.items()):
        raise ValueError('Split or source manifest differs from the frozen corpus.')
    return hashes


def memory(device):
    result = {'process_peak_working_set_bytes': peak_process_bytes()}
    if device.type == 'cuda':
        result.update(cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
                      cuda_peak_reserved_bytes=torch.cuda.max_memory_reserved(device))
    return result


def get_device(name, threads):
    torch.set_num_threads(threads)
    if name == 'auto':
        name = 'cuda' if torch.cuda.is_available() else 'cpu'
    return torch.device(name)


def train(args):
    device = get_device(args.device, args.threads)
    torch.manual_seed(args.seed)
    keys = ('train.jsonl', 'validation.jsonl', 'sources.json', 'split_plan.json')
    hashes = frozen_hashes(args.dataset, keys)
    training, validation = (load_jsonl(args.dataset / name) for name in keys[:2])
    if any(row['split'] != 'train' for row in training) or any(row['split'] != 'validation' for row in validation):
        raise ValueError('Unexpected split in training inputs.')
    if {r['document_group'] for r in training} & {r['document_group'] for r in validation}:
        raise ValueError('Document groups overlap.')
    config = Config()
    vocabulary = SpanVocabulary.fit(training)
    train_windows = encode_rows(training, vocabulary, config)
    validation_windows = encode_rows(validation, vocabulary, config)
    settings = dict(seed=args.seed, batch_size=args.batch_size, learning_rate=args.learning_rate,
                    patience=args.patience, device=str(device), threads=args.threads)
    model = SpanEncoder(len(vocabulary.terms), config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    history, best, stale = [], -1., 0
    if args.resume:
        state = torch.load(args.output / 'latest.pt', map_location='cpu', weights_only=True)
        state['config'] = asdict(Config(**state['config']))
        if any(state[key] != expected for key, expected in
               [('hashes', hashes), ('settings', settings), ('config', asdict(config)), ('vocabulary', list(vocabulary.terms))]):
            raise ValueError('Resume requires the original corpus and training settings.')
        model.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
        torch.set_rng_state(state['cpu_rng'])
        if device.type == 'cuda':
            torch.cuda.set_rng_state_all(state['cuda_rng'])
        history, best, stale = state['history'], state['best'], state['stale']
    else:
        args.output.mkdir(parents=True, exist_ok=False)
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)
    print(f"{device} | {sum(p.numel() for p in model.parameters()):,} parameters | "
          f"{len(train_windows):,} train and {len(validation_windows):,} validation windows", flush=True)
    for epoch in range(len(history) + 1, args.epochs + 1):
        if stale >= args.patience:
            break
        start = perf_counter()
        model.train()
        loss_sum = 0.
        for group in grouped(train_windows, args.batch_size, args.seed + epoch):
            ids, passage, targets = batch(group, device)
            optimizer.zero_grad(set_to_none=True)
            loss = objective(model(ids, passage), targets)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
            loss_sum += float(loss.detach()) * len(group)
        candidates, val_loss = predict(model, validation_windows, validation, args.batch_size, device, with_loss=True)
        threshold, score = calibrate(validation, candidates)
        record = dict(epoch=epoch, train_loss=loss_sum / len(train_windows), validation_loss=val_loss,
                      selection_score=score, threshold=threshold, seconds=perf_counter() - start, memory=memory(device))
        history.append(record)
        improved = score > best + 1e-6
        best, stale = (score, 0) if improved else (best, stale + 1)
        payload = dict(model=model.state_dict(), optimizer=optimizer.state_dict(), config=asdict(config),
                       vocabulary=list(vocabulary.terms), hashes=hashes, settings=settings, history=history,
                       best=best, stale=stale, cpu_rng=torch.get_rng_state(), threshold=threshold,
                       cuda_rng=torch.cuda.get_rng_state_all() if device.type == 'cuda' else [],
                       epoch=epoch)
        if improved:
            save(args.output / 'best.pt', payload)
        save(args.output / 'latest.pt', payload)
        (args.output / 'training.json').write_text(json.dumps(history, indent=2) + '\n', encoding='utf-8')
        print(json.dumps(record), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--device', choices=('cpu', 'cuda', 'auto'), default='auto')
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--patience', type=int, default=3)
    parser.add_argument('--batch-size', type=int, default=48)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--learning-rate', type=float, default=.0015)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    if min(args.epochs, args.patience, args.batch_size, args.threads, args.learning_rate) <= 0:
        parser.error('Numeric training settings must be positive.')
    train(args)


if __name__ == '__main__':
    main()
