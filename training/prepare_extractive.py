"""Build or revalidate the Phase 41 extractive QA corpus from local PDFs."""
import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

from training.dataset import SPLITS
from training.extractive_dataset import answer_span, contains_phrase, digest, example, source_pages, validate, write_jsonl
from training.extractive_fixtures import FAMILIES, fixtures, questions
from training.extractive_public import guide_rows, mineral_rows, public_sources


def assignment(public):
    plan = {}
    declared = [(group, split) for _, split, group, *_ in FAMILIES]
    declared.extend((meta['document_group'], meta['split']) for _, meta in public)
    for group, split in declared:
        if split not in SPLITS or plan.setdefault(group, split) != split:
            raise ValueError(f'Conflicting assignment for {group}')
    if set(plan.values()) != SPLITS:
        raise ValueError('Every split needs at least one assigned document group')
    return plan


def synthetic_rows(source, reference, main, comparison, fields, values, missing, pages):
    for i, field in enumerate(fields):
        kind, label, *_ = field.split(':')
        main_questions = questions(label, kind, main, reference)
        comparison_question = questions(label, kind, comparison, reference)[0]
        positives = []
        for index, (section, page, variants, value) in enumerate(zip((main, comparison), (1, 2),
                 (main_questions, (comparison_question,)), (values[0][i], values[1][i]))):
            passage = pages[index]
            if not contains_phrase(passage, section):
                raise ValueError(f'{reference}: wrong page or section')
            match = re.search(rf'(?<!\w){re.escape(label.capitalize())}(?:\s*[:=-]\s*|\s+)({re.escape(value)})(?!\w)', passage)
            if not match:
                raise ValueError(f'{reference}: extracted PDF did not support {label}')
            span = answer_span(passage, match.start(1), match.end(1))
            positives.extend(example(source, question, page, passage, 0, kind, 'supported', span=span)
                             for question in variants)
        yield from positives
        if not contains_phrase(pages[1], values[0][i]):
            yield example(source, main_questions[0], 2, pages[1], 0, kind, 'misleading_passage',
                          positive_id=positives[0]['id'])
    for label in missing:
        question = f'What does the {main} for {reference} list for the {label}?'
        yield example(source, question, 1, pages[0], 0, 'unrecorded_field', 'missing_information', absence_terms=[label])


def json_file(path, value):
    with path.open('x', encoding='utf-8', newline='\n') as output:
        json.dump(value, output, ensure_ascii=False, indent=2, sort_keys=True)
        output.write('\n')


def store_pdf(directory, key, raw, meta):
    relative = Path('sources', f'{key}.pdf')
    path = directory / relative
    with path.open('xb') as output:
        output.write(raw)
    pages = source_pages(path, meta['view'])
    return dict(meta, key=key, pdf=relative.as_posix(), document_id=digest(path), physical_pages=len(pages)), pages


def build(directory, cache):
    public = list(public_sources())
    plan = assignment(public)
    paths = {key: cache / f'{key}.pdf' for key, _ in public}
    if missing := [path.name for path in paths.values() if not path.is_file()]:
        raise ValueError('Missing declared public PDFs in the cache: ' + ', '.join(missing))
    if changed := [key for key, meta in public if digest(paths[key]) != meta['source_sha256']]:
        raise ValueError('Public PDF revisions differ from their recorded checksums: ' + ', '.join(changed))
    (directory / 'sources').mkdir(parents=True, exist_ok=False)
    json_file(directory / 'split_plan.json', plan)
    sources, rows = [], defaultdict(list)
    for key, meta in public:
        split = plan[meta['document_group']]
        source, pages = store_pdf(directory, key, paths[key].read_bytes(),
                                  dict(meta, split=split, origin='public_pdf'))
        sources.append(source)
        builder = mineral_rows if source['view'] == 'layout' else guide_rows
        rows[split].extend(builder(source, pages))

    for category, split, group, reference, main, comparison, fields, values, missing, raw in fixtures():
        source, pages = store_pdf(directory, reference.lower(), raw, {
            'origin': 'synthetic_pdf', 'document_type': category, 'document_group': group, 'split': plan[group],
            'view': 'plain', 'credit': 'Original synthetic project fixture', 'url': None,
            'reuse_terms': 'Project-authored synthetic material; values and identities are invented',
        })
        sources.append(source)
        rows[split].extend(synthetic_rows(source, reference, main, comparison, fields, values, missing, pages))

    json_file(directory / 'sources.json', sources)
    for split in sorted(SPLITS):
        write_jsonl(directory / f'{split}.jsonl', rows[split])
    report = validate(directory)
    report['file_sha256'] = {name: digest(directory / name)
                             for name in ('split_plan.json', 'sources.json', 'train.jsonl', 'validation.jsonl', 'test.jsonl')}
    json_file(directory / 'validation_report.json', report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--public-cache', type=Path, help='Source PDF cache required for a new build')
    parser.add_argument('--verify', action='store_true', help='Re-extract PDFs and check an existing dataset')
    args = parser.parse_args()
    if args.verify == bool(args.public_cache):
        parser.error('Choose one mode: --verify or --public-cache CACHE')
    if args.verify:
        report = validate(args.directory)
        original = json.loads((args.directory / 'validation_report.json').read_text(encoding='utf-8'))
        hashes = {name: digest(args.directory / name) for name in original['file_sha256']}
        # Older frozen reports did not include the additional domain breakdown.
        comparable = {**report, 'splits': {split: {
            key: value for key, value in stats.items()
            if key != 'document_domains' or key in original['splits'].get(split, {})
        } for split, stats in report['splits'].items()}}
        if hashes != original.pop('file_sha256') or comparable != original:
            raise ValueError('Dataset differs from its frozen validation report')
    else:
        report = build(args.directory, args.public_cache)
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
