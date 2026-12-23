"""Prepare article-disjoint WikiText blocks for local masked token training."""
import argparse
from array import array
from hashlib import sha256
import json
from pathlib import Path
from random import Random
import re
from zipfile import ZipFile

from training.byte_bpe import ByteBPE, PIECES
from training.dataset import normalized
from training.extractive_dataset import digest
from training.prepare_human_qa import input_sets

REVISION = 'b08601e04326c79dfdd32d625aee71d232d685c3'
BASE = f'https://huggingface.co/datasets/Salesforce/wikitext/resolve/{REVISION}/wikitext-103-raw-v1/'
SOURCE = 'https://huggingface.co/datasets/Salesforce/wikitext'
FILES = {'train': 'train-00000-of-00002.parquet', 'validation': 'validation-00000-of-00001.parquet'}
HEADING = re.compile(r'^\s*=\s+([^=]+?)\s+=\s*$')


def identity(text):
    return ' '.join(re.findall(r'\w+', normalized(text.replace('_', ' '))))


def excluded_qa_content(cache):
    with ZipFile(cache / 'adversarialqa.zip') as archive:
        with archive.open('combined/test.json') as stream:
            publisher_test = json.load(stream)['data']
    titles, passages = set(), set()
    for _, _, articles in (*input_sets(cache), ('adversarialqa', 'test', publisher_test)):
        for article in articles:
            titles.add(identity(article['title']))
            passages.update(sha256(identity(p['context']).encode()).digest() for p in article['paragraphs'])
    return titles, passages


def articles(path):
    from pyarrow.parquet import ParquetFile

    title, lines = None, []
    for batch in ParquetFile(path).iter_batches(columns=['text']):
        for line in batch.column(0).to_pylist():
            head = HEADING.fullmatch(line)
            if head:
                if title and lines:
                    yield title, lines
                title, lines = head[1].strip(), []
            elif title and line.strip():
                lines.append(line.strip().replace(' @-@ ', '-').replace(' @,@ ', ',').replace(' @.@ ', '.'))
    if title and lines:
        yield title, lines


def token_ids(text, bpe):
    for part in PIECES.finditer(text):
        piece = part.group()
        if not piece.isspace():
            yield from bpe.encode_piece(piece)


def write_blocks(path, documents, bpe, length, target=None, *, excluded_blocks=None):
    seen, used = set(excluded_blocks or ()), []
    fingerprints = set()
    blocks = 0
    with path.open('wb') as stream:
        for title, lines in documents:
            ids = array('H', token_ids('\n'.join(lines), bpe))
            first = blocks
            for start in range(0, len(ids) - length + 1, length):
                payload = ids[start:start + length].tobytes()
                signature = sha256(payload).digest()
                if signature in seen:
                    continue
                seen.add(signature)
                fingerprints.add(signature)
                stream.write(payload)
                blocks += 1
            if blocks > first:
                used.append({'title': title, 'first_block': first, 'blocks': blocks - first})
            if target is not None and blocks * length >= target:
                break
    return used, blocks, fingerprints


def prepare(args):
    if args.length < 16 or not 0 < args.merges < 65000 or args.tokens <= 0:
        raise ValueError('Invalid block length, merge count or target size.')
    titles, passages = excluded_qa_content(args.qa_sources)
    inputs = {split: args.downloads / name for split, name in FILES.items()}
    documents, exclusions = {}, {}
    seen_titles = set(titles)
    for split in ('validation', 'train'):
        documents[split], exclusions[split] = [], 0
        for title, lines in articles(inputs[split]):
            key = identity(title)
            if not key or key in seen_titles or any(sha256(identity(line).encode()).digest() in passages for line in lines):
                exclusions[split] += 1
                continue
            seen_titles.add(key)
            documents[split].append((title, lines))
        if split == 'validation':
            reserved_paragraphs = {sha256(identity(line).encode()).digest() for _, lines in documents[split]
                                   for line in lines if len(line.split()) >= 20}
            passages |= reserved_paragraphs
    Random(48).shuffle(documents['train'])
    if not documents['validation'] or not documents['train']:
        raise ValueError('Missing an article split.')
    fitting = ['\n'.join(lines) for _, lines in documents['train'][:500]]
    bpe = ByteBPE.fit_texts(fitting, merges=args.merges)
    args.output.mkdir(parents=True, exist_ok=False)
    reserved, valid_count, signatures = write_blocks(args.output / 'validation.u16', documents['validation'], bpe, args.length)
    used, count, _ = write_blocks(args.output / 'train.u16', documents['train'], bpe, args.length,
                                  args.tokens, excluded_blocks=signatures)
    if not count or not valid_count:
        raise ValueError('Both splits need usable blocks.')
    manifest = {
        'source': SOURCE, 'revision': REVISION, 'credit': 'Wikipedia contributors; WikiText curated by Stephen Merity et al.',
        'license': 'CC BY-SA 4.0', 'license_url': 'https://creativecommons.org/licenses/by-sa/4.0/',
        'inputs': {k: {'url': BASE + p.name, 'sha256': digest(p)} for k, p in inputs.items()},
        'qa_excluded_titles': len(titles), 'qa_excluded_paragraphs': len(passages - reserved_paragraphs),
        'reserved_paragraph_fingerprints': len(reserved_paragraphs), 'excluded_articles': exclusions,
        'target_tokens': args.tokens, 'block_length': args.length, 'vocabulary_size': bpe.size, 'merges': bpe.merges,
        'tokenizer_fit_split': 'train', 'tokenizer_fit_characters': sum(map(len, fitting)),
        'tokenizer_fit_articles': [title for title, _ in documents['train'][:500]],
        'splits': {split: {'blocks': size, 'tokens': size * args.length, 'articles': works,
                          'sha256': digest(args.output / f'{split}.u16')}
                   for split, size, works in (('train', count, used), ('validation', valid_count, reserved))},
    }
    (args.output / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({'train_tokens': count * args.length, 'validation_tokens': valid_count * args.length,
                      'train_articles': len(used), 'validation_articles': len(reserved), 'vocabulary_size': bpe.size}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('downloads', type=Path)
    parser.add_argument('qa_sources', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--tokens', type=int, default=10_000_000)
    parser.add_argument('--length', type=int, default=128)
    parser.add_argument('--merges', type=int, default=3000)
    prepare(parser.parse_args())
