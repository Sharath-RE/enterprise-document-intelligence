"""Compare self-pretrained and random initializations under the same QA budget."""
import argparse
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import torch

from training.bpe_span import prepare_windows
from training.byte_bpe import ByteBPE
from training.extractive_dataset import digest
from training.span_learning_probe import development, evaluate_encoded
from training.span_qa import Config, SpanEncoder
from training.train_bpe_qa import optimize, sample_training
from training.train_mlm import MaskedEncoder, PRETRAINED_COMPONENTS
from training.train_span_qa import get_device, grouped, memory, save

SEED = 4802


def transfer(model, checkpoint):
    expected = {name for name in model.state_dict() if name.split('.')[0] in PRETRAINED_COMPONENTS}
    supplied = {key.removeprefix('backbone.'): value for key, value in checkpoint['model'].items()
                if key.startswith('backbone.')}
    if supplied.keys() != expected:
        raise ValueError('Pretrained encoder does not supply precisely the shared parameters.')
    model.load_state_dict(supplied, strict=False)


def write_report(output, report):
    temporary = output / 'report.tmp'
    temporary.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    temporary.replace(output / 'report.json')


def compare(args):
    device = get_device(args.device, args.threads)
    checkpoint = torch.load(args.pretrained, map_location='cpu', weights_only=True)
    config = Config(**checkpoint['settings']['config'])
    bpe = ByteBPE(tuple(tuple(rule) for rule in checkpoint['merges']))
    if not checkpoint['curve'][-1]['validation']['loss'] < checkpoint['curve'][0]['validation']['loss']:
        raise ValueError('The encoder did not improve on reserved text.')
    train, cal, held, hashes = development(args.dataset)
    rows = sample_training(train, args.rows)
    usable, encoded, skipped = prepare_windows(rows, bpe, config, train=True)
    cal, cw, _ = prepare_windows(cal, bpe, config)
    held, hw, _ = prepare_windows(held, bpe, config)
    if not encoded or not cw or not hw:
        raise ValueError('QA train, calibration and comparison all need usable rows.')
    # Reconstruct the MLM's original CPU initialization for a paired control.
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(checkpoint['settings']['seed'])
        initial_backbone = {'model': MaskedEncoder(bpe.size, config).state_dict()}
    report = dict(config=asdict(config), mlm_checkpoint_sha256=digest(args.pretrained), mlm_step=checkpoint['step'],
                  seed=SEED, initial_backbone_seed=checkpoint['settings']['seed'], device=str(device),
                  epochs=args.epochs, batch=args.batch, learning_rate=args.rate,
                  training_rows=len(usable), skipped=skipped, training_ids_sha256=sha256(
                      '\n'.join(row['id'] for row in usable).encode()).hexdigest(), split_sha256=hashes, arms={})
    if args.resume:
        previous = json.loads((args.output / 'report.json').read_text(encoding='utf-8'))
        if {key: value for key, value in previous.items() if key != 'arms'} != {
            key: value for key, value in report.items() if key != 'arms'
        }:
            raise ValueError('Resume requires the same QA settings, training rows and MLM checkpoint.')
        report = previous
    else:
        args.output.mkdir(parents=True, exist_ok=False)
        write_report(args.output, report)
    for name in ('random', 'self_pretrained'):
        curve = report['arms'].setdefault(name, [])
        for epoch in range(len(curve) + 1, args.epochs + 1):
            path = args.output / f'{name}_epoch_{epoch}.pt'
            if not path.exists():
                break
            recovered = torch.load(path, map_location='cpu', weights_only=True)
            if recovered.get('record', {}).get('epoch') != epoch:
                raise ValueError(f'{path.name} has no recoverable metrics. Existing checkpoints are preserved.')
            curve.append(recovered['record'])
            write_report(args.output, report)
        if len(curve) == args.epochs:
            print(f'{name} already completed {len(curve)} epochs. Reusing its saved results.', flush=True)
            continue
        torch.manual_seed(SEED)
        model = SpanEncoder(bpe.size, config).to(device)
        transfer(model, checkpoint if name == 'self_pretrained' else initial_backbone)
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.rate)
        if device.type == 'cuda':
            torch.cuda.reset_peak_memory_stats(device)
        tokens = steps = 0
        seconds = 0.
        if curve:
            last = curve[-1]
            saved = torch.load(args.output / f'{name}_epoch_{last["epoch"]}.pt', map_location='cpu', weights_only=True)
            if 'rng' not in saved:
                raise ValueError(f'The partial {name} run predates exact QA resumption.')
            model.load_state_dict(saved['model'])
            optimizer.load_state_dict(saved['optimizer'])
            torch.set_rng_state(saved['rng'])
            if device.type == 'cuda':
                torch.cuda.set_rng_state(saved['cuda_rng'], device)
            tokens, steps, seconds = (last[key] for key in ('tokens', 'step', 'seconds'))
        for epoch in range(len(curve) + 1, args.epochs + 1):
            before = perf_counter()
            weighted_loss = 0.
            model.train()
            for group in grouped(encoded, args.batch, SEED + epoch):
                weighted_loss += optimize(model, optimizer, group, device) * len(group)
                steps += 1
                tokens += sum(len(item.ids) for item in group)
            seconds += perf_counter() - before
            result = evaluate_encoded(model, cal, cw, held, hw, device)
            for split in ('calibration', 'selection'):
                counts = result[split]
                wrong_accepts = counts['unanswerable'] - counts['correct_abstentions']
                counts['answerability_correct'] = counts['assertions'] - wrong_accepts + counts['correct_abstentions']
            curve.append(dict(epoch=epoch, step=steps, tokens=tokens, seconds=seconds, memory=memory(device),
                              train_loss=weighted_loss / len(encoded), **result))
            save(args.output / f'{name}_epoch_{epoch}.pt', dict(model=model.state_dict(), config=asdict(config),
                 optimizer=optimizer.state_dict(), merges=bpe.merges, split_sha256=hashes, epoch=epoch,
                 threshold=result['threshold'], step=steps, record=curve[-1], rng=torch.get_rng_state(),
                 cuda_rng=torch.cuda.get_rng_state(device) if device.type == 'cuda' else None))
            write_report(args.output, report)
            print(json.dumps({'arm': name, 'epoch': epoch, 'step': steps, 'training_loss': curve[-1]['train_loss'],
                              'validation_loss': result['validation_loss'], **result['selection']}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset', type=Path)
    parser.add_argument('pretrained', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--rows', type=int, default=4200)
    parser.add_argument('--batch', type=int, default=16)
    parser.add_argument('--epochs', type=int, default=3)
    parser.add_argument('--rate', type=float, default=.0014)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--device', choices=('auto', 'cpu', 'cuda'), default='auto')
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    if min(args.rows, args.batch, args.epochs) <= 0 or args.rate <= 0:
        parser.error('QA budget and learning rate must be positive.')
    compare(args)
