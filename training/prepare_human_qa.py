"""Prepare a document-disjoint sample of open, human-annotated QA data."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from zipfile import ZipFile

from training.dataset import normalized
from training.extractive_dataset import digest, write_jsonl

ATTRIBUTION = {
    'squad': {'title': 'The Stanford Question Answering Dataset 2.0',
              'credit': 'Pranav Rajpurkar, Robin Jia and Percy Liang; Wikipedia contributors',
              'source': 'https://rajpurkar.github.io/SQuAD-explorer/',
              'license': 'CC BY-SA 4.0', 'terms': 'https://creativecommons.org/licenses/by-sa/4.0/'},
    'adversarialqa': {'title': 'AdversarialQA v1.0',
                     'credit': 'Max Bartolo, Alastair Roberts, Johannes Welbl, Sebastian Riedel and Pontus Stenetorp; Wikipedia contributors',
                     'source': 'https://adversarialqa.github.io/',
                     'license': 'CC BY-SA 3.0', 'terms': 'https://creativecommons.org/licenses/by-sa/3.0/'},
}

DOWNLOADS = {
    'squad-train.json': 'https://rajpurkar.github.io/SQuAD-explorer/dataset/train-v2.0.json',
    'squad-dev.json': 'https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v2.0.json',
    'adversarialqa.zip': 'https://adversarialqa.github.io/data/aqa_v1.0.zip',
}

QUOTAS = {'train': {('squad', True): 3900, ('squad', False): 1800, ('adversarialqa', True): 1500},
          'validation': {('squad', True): 260, ('squad', False): 210, ('adversarialqa', True): 130}}


def input_sets(cache):
    with ZipFile(cache/'adversarialqa.zip') as archive:
        for part, split in [('train', 'train'), ('dev', 'validation')]:
            squad = json.loads((cache/f'squad-{part}.json').read_text(encoding='utf-8'))
            yield 'squad', split, squad['data']
            with archive.open(f'combined/{part}.json') as stream:
                yield 'adversarialqa', split, json.load(stream)['data']


def records(cache, skipped):
    for source, split, articles in input_sets(cache):
        for article in articles:
            title = article['title']
            group = 'wikipedia:' + normalized(title.replace('_', ' '))
            for paragraph in article['paragraphs']:
                text = paragraph['context']
                content_id = sha256(normalized(text).encode()).hexdigest()
                for qa in paragraph['qas']:
                    gold = []
                    for a in qa['answers']:
                        at = a['answer_start']
                        end = at + len(a['text'])
                        span = dict(text=a['text'], start=at, end=end)
                        if at >= 0 and a['text'].strip() and text[at:end] == a['text'] and span not in gold:
                            gold.append(span)
                    impossible = qa.get('is_impossible', False)
                    if (not impossible and not gold) or (impossible and gold):
                        skipped['invalid_answer_offsets_or_label'] += 1
                        continue
                    yield dict(id=source+':'+qa['id'], source=source, split=split, document_group=group,
                               passage_hash=content_id, title=title, question=qa['question'], passage=text,
                               answerable=not impossible, answer_span=gold[0] if gold else None, alternatives=gold)


def select(pool, n, rng):
    groups = defaultdict(list)
    for row in pool:
        groups[row['document_group']].append(row)
    keys = list(sorted(groups))
    rng.shuffle(keys)
    for rows in groups.values():
        rng.shuffle(rows)
    picked = []
    while keys and len(picked) < n:
        remaining = []
        for key in keys:
            picked.append(groups[key].pop())
            if len(picked) == n:
                break
            if groups[key]:
                remaining.append(key)
        keys = remaining
    if len(picked) < n:
        raise ValueError(f'Insufficient rows: {len(picked)} of {n}')
    return picked


def prepare(cache, output):
    skipped = Counter()
    incoming = list(records(cache, skipped))
    with ZipFile(cache/'adversarialqa.zip') as archive:
        with archive.open('combined/test.json') as stream:
            reserved = json.load(stream)['data']
    reserved_groups = {'wikipedia:' + normalized(article['title'].replace('_', ' ')) for article in reserved}
    reserved_passages = {sha256(normalized(p['context']).encode()).hexdigest()
                         for article in reserved for p in article['paragraphs']}
    usable = []
    for row in incoming:
        if row['document_group'] in reserved_groups or row['passage_hash'] in reserved_passages:
            skipped['overlap_with_adversarialqa_publisher_test'] += 1
        else:
            usable.append(row)
    incoming = usable
    val = [r for r in incoming if r['split'] == 'validation']
    groups = {r['document_group'] for r in val}
    passages = {r['passage_hash'] for r in val}
    incoming.sort(key=lambda r: r['split'] != 'validation')
    seen, ids, eligible = set(), set(), defaultdict(list)
    for row in incoming:
        if row['split'] == 'train' and (row['document_group'] in groups or row['passage_hash'] in passages):
            skipped['train_rows_overlapping_any_dev_article_or_passage'] += 1
            continue
        key = normalized(row['question']), row['passage_hash']
        if key in seen or row['id'] in ids:
            skipped['duplicate_question_passage_or_id'] += 1
            continue
        seen.add(key)
        ids.add(row['id'])
        eligible[(row['split'], row['source'], row['answerable'])].append(row)
    output.mkdir(parents=True, exist_ok=False)
    counts, groups_by_split = {}, {}
    for split, quotas in QUOTAS.items():
        rng = Random(45)
        rows = [r for key, count in quotas.items() for r in select(eligible[(split,*key)], count, rng)]
        rng.shuffle(rows)
        write_jsonl(output/f'{split}.jsonl', rows)
        groups_by_split[split] = {r['document_group'] for r in rows}
        counts[split] = {'groups': len(groups_by_split[split]), 'rows':len(rows), 'cases':dict(Counter(
            f"{r['source']}/{'supported' if r['answerable'] else 'unanswerable'}" for r in rows))}
    if groups_by_split['train'] & groups_by_split['validation']:
        raise ValueError('Article leaks across development splits.')
    manifest = dict(attribution=ATTRIBUTION, downloads={
        name:dict(url=url, sha256=digest(cache/name)) for name,url in DOWNLOADS.items()},
        counts=counts, exclusions=dict(skipped), reserved_publisher_test_groups=len(reserved_groups),
        split_sha256={name:digest(output/f'{name}.jsonl') for name in QUOTAS})
    (output/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(counts=counts, exclusions=skipped)),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cache',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    prepare(args.cache,args.output)


if __name__=='__main__':
    main()
