"""Train the existing encoder on masked tokens, entirely from random initialization."""
import argparse
from dataclasses import asdict, replace
import json
import math
from pathlib import Path
from time import perf_counter

import torch
from torch import nn

from training.bpe_span import CONFIG
from training.byte_bpe import ByteBPE, FIRST_BYTE
from training.extractive_dataset import digest
from training.span_qa import SpanEncoder, UNK
from training.train_span_qa import get_device, memory, save

SEED = 4801
MASK_RATE = .15
MASK = UNK  # Byte BPE never emits UNK. Its otherwise unused embedding serves as the mask.
PRETRAINED_COMPONENTS = {'words', 'positions', 'segments', 'encoder'}


def mask_tokens(ids, vocabulary, generator):
    shape = ids.shape
    selected = torch.rand(shape, generator=generator) < MASK_RATE
    selected[:, 0] |= ~selected.any(dim=1)
    choice = torch.rand(shape, generator=generator)
    random_ids = torch.randint(FIRST_BYTE, vocabulary, shape, generator=generator)
    labels = ids.masked_fill(~selected, -100)
    inputs = torch.where(selected & (choice < .8), MASK, ids)
    inputs = torch.where(selected & (choice >= .8) & (choice < .9), random_ids, inputs)
    return inputs, labels


class MaskedEncoder(nn.Module):
    def __init__(self, vocabulary, config):
        super().__init__()
        self.backbone = SpanEncoder(vocabulary, config)
        for name in ('span', 'answerable', 'flags', 'pieces', 'verify'):
            if hasattr(self.backbone, name):
                delattr(self.backbone, name)
        self.bias = nn.Parameter(torch.zeros(vocabulary))

    def forward(self, ids, selected):
        hidden = self.backbone.encode(ids, torch.ones_like(ids, dtype=torch.bool))
        words = self.backbone.words.weight
        return nn.functional.linear(hidden[selected] / math.sqrt(hidden.shape[-1]), words, self.bias)


def generator(seed):
    return torch.Generator().manual_seed(seed)


def run_batch(model, ids, device, seed, optimizer=None):
    inputs, labels = mask_tokens(ids, len(model.bias), generator(seed))
    selected = labels != -100
    targets = labels[selected].to(device)
    logits = model(inputs.to(device), selected.to(device))
    loss = nn.functional.cross_entropy(logits, targets)
    if optimizer is not None:
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
    return float(loss.detach()), targets.numel(), int((logits.detach().argmax(-1) == targets).sum())


@torch.inference_mode()
def validate(model, blocks, device, batch_size, count):
    model.eval()
    ids = torch.randperm(len(blocks), generator=generator(SEED + 1))[:count]
    total = correct = loss_sum = 0
    for index, group in enumerate(ids.split(batch_size)):
        loss, size, hits = run_batch(model, blocks[group].long(), device, SEED + 2 + index)
        total += size
        correct += hits
        loss_sum += loss * size
    loss = loss_sum / total
    return dict(loss=loss, masked_perplexity=math.exp(loss), masked_tokens=total, correct=correct,
                accuracy=correct / total, blocks=len(ids))


def load_corpus(directory):
    path = directory / 'manifest.json'
    manifest = json.loads(path.read_text(encoding='utf-8'))
    bpe = ByteBPE(tuple(tuple(rule) for rule in manifest['merges']))
    length = manifest['block_length']
    result = {}
    for name in ('train', 'validation'):
        split = manifest['splits'][name]
        file = directory / f'{name}.u16'
        if digest(file) != split['sha256'] or file.stat().st_size != split['blocks'] * length * 2:
            raise ValueError(f'{name} blocks do not match the frozen corpus.')
        # Indexing support is more portable on int16 than uint16. The vocabulary fits in int16.
        result[name] = torch.from_file(str(file), size=split['blocks'] * length, dtype=torch.int16).view(-1, length)
    if bpe.size >= 32768:
        raise ValueError('Use a vocabulary that fits in signed 16-bit storage.')
    return bpe, result['train'], result['validation'], digest(path)


def start(args):
    device = get_device(args.device, args.threads)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise ValueError('This PyTorch installation has no usable CUDA device.')
    torch.manual_seed(SEED)
    bpe, train, validation, signature = load_corpus(args.corpus)
    config = replace(CONFIG, width=args.width, feedforward=args.width * 2)
    if train.size(1) > config.length:
        raise ValueError('Corpus blocks exceed the encoder capacity.')
    model = MaskedEncoder(bpe.size, config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.rate)
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)
    return model, optimizer, bpe, train, validation, signature, device


def benchmark(args):
    model, optimizer, _, train, _, _, device = start(args)
    indices = torch.randperm(len(train), generator=generator(SEED))
    tokens = 0
    model.train()
    for step in range(3 + args.steps):
        if step == 3:
            began = perf_counter()
        batch_ids = indices[(step * args.batch) % len(indices):][:args.batch]
        block = train[batch_ids].long()
        run_batch(model, block, device, SEED + step, optimizer)
        if step >= 3:
            tokens += block.numel()
    seconds = perf_counter() - began
    stats = dict(device=str(device), torch_version=str(torch.__version__), width=args.width, batch=args.batch,
                 steps=args.steps, tokens=tokens, seconds=seconds, tokens_per_second=tokens / seconds,
                 estimated_seconds_per_corpus_pass=train.numel() * seconds / tokens, memory=memory(device))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(stats, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(stats), flush=True)


def train_model(args):
    model, optimizer, bpe, train, validation, signature, device = start(args)
    settings = dict(config=asdict(model.backbone.config), corpus_sha256=signature, batch=args.batch,
                    rate=args.rate, device=str(device), threads=args.threads, validation_blocks=args.validation_blocks,
                    seed=SEED, mask_rate=MASK_RATE, torch_version=str(torch.__version__))
    latest = args.output / 'latest.pt'
    steps_per_pass = math.ceil(len(train) / args.batch)
    final_step = args.steps if args.steps is not None else steps_per_pass
    if args.resume:
        state = torch.load(latest, map_location='cpu', weights_only=True)
        if state['settings'] != settings or state['step'] >= final_step:
            raise ValueError('Resume requires identical settings and a higher final step.')
        model.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
        torch.set_rng_state(state['rng'])
        if device.type == 'cuda':
            torch.cuda.set_rng_state(state['cuda_rng'], device)
        step, tokens, masked, seconds = (state[key] for key in ('step', 'tokens', 'masked', 'seconds'))
        curve = state['curve']
    else:
        args.output.mkdir(parents=True, exist_ok=False)
        step = tokens = masked = 0
        seconds = 0.
        curve = [dict(step=0, validation=validate(model, validation, device, args.batch, args.validation_blocks))]
    best = min((row['validation']['loss'] for row in curve[1:]), default=float('inf'))
    current_pass, interval_loss, interval_masks = -1, 0., 0
    while step < final_step:
        pass_number, at = divmod(step, steps_per_pass)
        if current_pass != pass_number:
            order = torch.randperm(len(train), generator=generator(SEED + 10 + pass_number))
            current_pass = pass_number
        before = perf_counter()
        block = train[order[at * args.batch:(at + 1) * args.batch]].long()
        model.train()
        loss, count, _ = run_batch(model, block, device, SEED + 100_000 + step, optimizer)
        seconds += perf_counter() - before
        tokens += block.numel()
        masked += count
        interval_masks += count
        interval_loss += loss * count
        step += 1
        if step % args.save_every == 0 or step == final_step:
            valid = validate(model, validation, device, args.batch, args.validation_blocks)
            curve.append(dict(step=step, input_tokens=tokens, masked_tokens=masked, train_seconds=seconds,
                              train_loss=interval_loss / interval_masks, validation=valid, memory=memory(device)))
            interval_loss, interval_masks = 0., 0
            state = dict(model=model.state_dict(), optimizer=optimizer.state_dict(), rng=torch.get_rng_state(),
                         cuda_rng=torch.cuda.get_rng_state(device) if device.type == 'cuda' else None,
                         settings=settings, merges=bpe.merges, step=step, tokens=tokens, masked=masked, seconds=seconds,
                         curve=curve)
            if valid['loss'] < best:
                best = valid['loss']
                save(args.output / 'best.pt', state)
            save(latest, state)
            report = dict(settings=settings, parameters=sum(p.numel() for p in model.parameters()), curve=curve)
            (args.output / 'report.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
            print(json.dumps(curve[-1]), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('benchmark', 'train'))
    parser.add_argument('corpus', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--width', type=int, choices=(64, 96, 128), default=64)
    parser.add_argument('--batch', type=int, default=32)
    parser.add_argument('--steps', type=int)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--device', choices=('auto', 'cpu', 'cuda'), default='auto')
    parser.add_argument('--rate', type=float, default=.001)
    parser.add_argument('--validation-blocks', type=int, default=512)
    parser.add_argument('--save-every', type=int, default=250)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    if min(args.batch, args.steps or 1, args.validation_blocks, args.save_every) <= 0 or args.rate <= 0:
        parser.error('Batch, steps, rate and intervals must be positive.')
    if args.mode == 'benchmark':
        args.steps = args.steps or 20
        benchmark(args)
    else:
        train_model(args)
