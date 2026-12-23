"""Freeze fresh evaluation cases and prepare matched Phase 44 training diets."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from random import Random
import re

from training.dataset import load_jsonl, normalized
from training.extractive_dataset import answer_span, contains_phrase, digest, example, source_pages, write_jsonl

FRESH = {
    'showerheads': ('epa-watersense-showerheads',
        'https://www.epa.gov/system/files/documents/2023-08/ws-homes-TRM-4-ShowerheadsTechSheet.pdf',
        'https://archive.epa.gov/climatechange/kids/resources/tips.html', 'U.S. EPA',
        '7305913c8a340a60c68ced0cd349e7ed9f184aabaf48cdb57063ce63b142d211'),
    'shakealert': ('usgs-shakealert-fact-sheet',
        'https://pubs.usgs.gov/fs/2014/3083/pdf/fs2014-3083.pdf',
        'https://www.usgs.gov/information-policies-and-instructions/copyrights-and-credits', 'U.S. Geological Survey',
        'c6470fca708575eda22d4d4a86827b30df6d4ef630fe65b1dbfbf7b1ac2fa801'),
}
# Use printed agency prose. Each case fixes a physical page, distinct local evidence marker and exact span.
FACTS = {
    'showerheads': (
        (1, 'maximum flow rate of 2.0', '2.0 gallons per minute', 'What maximum flow rate does WaterSense allow for a labeled showerhead?', 'How many gallons per minute can a labeled showerhead use at most?'),
        (1, 'which is 20 percent less', '20 percent less', 'How does the maximum compare with the federal standard?', 'How much lower is the WaterSense maximum than the federal standard?'),
        (1, 'including minimum flow rate', 'minimum flow rate, spray force, and spray coverage', 'Which performance criteria are listed for independent certification?', 'What does the independent performance certification test?'),
        (1, 'Showerheads, rain showers, and hand-held', 'Showerheads, rain showers, and hand-held showers', 'Which shower types are eligible for the label?', 'Which kinds of showers may earn the WaterSense label?'),
        (1, 'Confirm that no more than 0.5 gallons', '0.5 gallons (64 ounces)', 'What is the maximum volume to collect during the verification test?', 'How much water can the verification test collect at most?'),
        (1, 'water are collected over 15 seconds', '15 seconds', 'How long does the verification collection run?', 'Over how many seconds is the water collected?'),
        (1, 'Thermostatic shutoff valves (TSVs) slow', 'after hot water arrives until the user is ready', 'When do thermostatic shutoff valves slow the flow?', 'For what part of the shower does a TSV reduce the water flow?'),
    ),
    'shakealert': (
        (1, 'version 1.2 February 2017', 'February 2017', 'What issue date is printed for ShakeAlert fact sheet version 1.2?', 'When was version 1.2 of this fact sheet dated?'),
        (1, 'West Coast States of California', 'California, Oregon, and Washington', 'Which states was ShakeAlert designed to cover?', 'Which three states are named in the planned coverage area?'),
        (1, '77 percent of that risk', '77 percent', 'What share of the national earthquake risk does the sheet attribute to the West Coast?', 'What percentage of earthquake risk is concentrated on the West Coast?'),
        (1, 'average annual loss of $4.1 billion', '$4.1 billion', 'What average annual loss does the report give for the West Coast?', 'How large is the stated average annual earthquake loss there?'),
        (2, 'speeds ranging from 0.5 to 3 miles per second', '0.5 to 3 miles per second', 'At what speeds do seismic waves travel through shallow Earth?', 'What speed range does the sheet give for seismic waves in the shallow Earth?'),
        (3, 'Represents the level of shaking caused', 'the level of shaking caused by earthquake waves at a particular location', 'What does earthquake intensity represent?', 'How does the fact sheet define intensity at a location?'),
    ),
}
ABSENT = {
    'showerheads': ((1, 'What retail price does the EPA list for a WaterSense showerhead?', ('retail price', 'purchase price')),
                    (1, 'What warranty period does this sheet require for a showerhead?', ('warranty period', 'warranty')),
                    (1, 'What exact minimum pressure in psi is specified in this sheet?', ('psi', 'pounds per square inch'))),
    'shakealert': ((1, 'What subscription fee does the fact sheet specify for receiving ShakeAlert notices?', ('subscription fee', 'monthly fee')),
                   (2, 'What battery capacity does the report specify for a seismic sensor?', ('battery capacity', 'ampere-hours')),
                   (3, 'What street address is given for a public ShakeAlert registration office?', ('registration office', 'registration desk'))),
}

# Different source snippets for the first two chosen questions in each fresh document.
DISTRACTORS = {'showerheads': ((1, 'Confirm that no more than 0.5 gallons'), (1, 'Thermostatic shutoff valves (TSVs) slow')),
               'shakealert': ((2, 'speeds ranging from 0.5 to 3 miles per second'), (3, 'Why ShakeAlert Emphasizes Intensity'))}


def local_excerpt(text, marker, before=125, after=200):
    center = text.index(marker)
    start = text.rfind(' ', 0, max(0, center - before)) + 1
    end = text.find(' ', center + len(marker) + after)
    return text[start:end if end >= 0 else len(text)], start


def labeled(source, question, text, number, passage, start, answer, case, **extra):
    span = None
    if answer:
        match = re.search(re.escape(answer), passage, re.I)
        if not match:
            raise ValueError(f'Answer not in evidence: {question}')
        span = answer_span(passage, *match.span())
    if text[start:start + len(passage)] != passage:
        raise ValueError('Passage does not round-trip.')
    return example(source, question, number, passage, start, 'fact', case, span=span, **extra)


def freeze(output, public, previous):
    output.mkdir(parents=True, exist_ok=False)
    reports, rows = [], []
    previous = {s['document_id'] for s in json.loads((previous / 'sources.json').read_text(encoding='utf-8'))}
    for key, (group, url, terms, credit, sha) in FRESH.items():
        path = public / (key + '.pdf')
        # The local file is verified against the pinned original bytes.
        if digest(path) != sha or sha in previous:
            raise ValueError(f'Unexpected or previously used PDF: {key}')
        source = dict(document_id=sha, document_group=group, document_type='report', split='test',
                      origin='public_pdf', path=path.as_posix(), url=url, credit=credit, reuse_url=terms,
                      reuse_terms='Agency-authored U.S. federal text; third-party material excluded', view='plain')
        pages = source_pages(path, 'plain')
        reports.append(source)
        for index, (number, marker, answer, *questions) in enumerate(FACTS[key]):
            passage, start = local_excerpt(pages[number-1], marker, before=85, after=140)
            positives = [labeled(source, q, pages[number-1], number, passage, start, answer, 'supported') for q in questions]
            rows.extend(positives)
            if index < len(DISTRACTORS[key]):
                other, prompt = DISTRACTORS[key][index]
                excerpt, offset = local_excerpt(pages[other-1], prompt, before=25, after=70)
                if contains_phrase(excerpt, answer):
                    raise ValueError('Distractor contains the gold answer.')
                rows.append(labeled(source, questions[0], pages[other-1], other, excerpt, offset, None,
                                    'misleading_passage', positive_id=positives[0]['id']))
        for number, question, terms_ in ABSENT[key]:
            if any(contains_phrase(page, term) for page in pages for term in terms_):
                raise ValueError(f'Absent term appears in source: {question}')
            excerpt, offset = local_excerpt(pages[number-1], pages[number-1][:75], after=310)
            rows.append(labeled(source, question, pages[number-1], number, excerpt, offset, None,
                                'missing_information', absence_terms=list(terms_)))
    write_jsonl(output / 'test.jsonl', rows)
    result = dict(sources=reports, test_sha256=digest(output / 'test.jsonl'), counts=dict(Counter(r['case'] for r in rows)))
    (output / 'manifest.json').write_text(json.dumps(result, indent=2)+'\n', encoding='utf-8')
    print(result['counts'], flush=True)


def legacy_examples(rows, split):
    for row in rows:
        if row['split'] != split:
            continue
        source = dict(split=split, document_id=row['document_id'], document_group=row['document_group'], document_type='report')
        pages = [' '.join(p.split()) for p in row['pages']]
        q = row['instruction']
        if row['expected_phrases'] and row['citations']:
            cite = row['citations'][0]
            number = cite['page']
            text = pages[number-1]
            excerpt = ' '.join(cite['excerpt'].split())
            match = re.search(re.escape(excerpt), text, re.I)
            answer = next((phrase for phrase in row['expected_phrases'] if contains_phrase(excerpt, phrase)), None)
            if not answer or not match:
                continue
            start = max(0, text.rfind(' ', 0, max(0, match.start()-65))+1)
            passage = text[start:match.end()]
            positive = labeled(source, q, text, number, passage, start, answer, 'supported')
            yield positive
            for negative in row.get('distractors', [])[:1]:
                other = pages[negative['page']-1]
                excerpt = ' '.join(negative['excerpt'].split())
                found = re.search(re.escape(excerpt), other, re.I)
                if found and not contains_phrase(excerpt, answer):
                    yield labeled(source, q, other, negative['page'], found[0], found.start(), None,
                                  'misleading_passage', positive_id=positive['id'])
        elif row['status'] == 'insufficient_evidence':
            yield labeled(source, q, pages[0], 1, pages[0][:450], 0, None, 'missing_information')


def public_negatives(positives, sources, root):
    pages_by_doc = {}
    for row in positives:
        source = sources[row['document_id']]
        if source['document_id'] not in pages_by_doc:
            pages_by_doc[source['document_id']] = source_pages(root/source['pdf'], source['view'])
        pages = pages_by_doc[source['document_id']]
        text = pages[1]
        words = list(re.finditer(r'\S+', text))
        answer = row['answer_span']['text']
        key = set(re.findall(r'[a-z]{4,}', row['question'].casefold()))
        candidates = [(m.start(), words[min(i+65,len(words)-1)].end()) for i,m in enumerate(words) if i % 55 == 0]
        choices = [(len(key & set(re.findall(r'[a-z]{4,}', text[a:b].casefold()))), a,b)
                   for a,b in candidates if b-a>80 and not contains_phrase(text[a:b], answer)]
        if choices:
            _, a,b = max(choices)
            yield labeled(source, row['question'], text, 2, text[a:b], a, None, 'misleading_passage', positive_id=row['id'])
        # Shift a requested table year to a year that appears nowhere in that document.
        years = [year for year in ('2018','2019','2026','2027') if not any(contains_phrase(p, year) for p in pages)]
        found = re.search(r'20(?:20|21|22|23|24)', row['question'])
        if found and years:
            year = years[int(row['id'][-2:],16) % len(years)]
            new = row['question'][:found.start()] + year + row['question'][found.end():]
            yield labeled(source, new, pages[0], 1, row['passage'], row['passage_start'], None,
                          'missing_information', absence_terms=[year])


def strata(rows, count, seed):
    regions = defaultdict(list)
    for row in rows:
        regions[row['case']].append(row)
    rng = Random(seed)
    quotas = {'supported': count*2//3, 'misleading_passage': count*2//9}
    quotas['missing_information'] = count - sum(quotas.values())
    selected = []
    for label, size in quotas.items():
        pool = regions[label]
        rng.shuffle(pool)
        # Retain the scarce non-commodity public observations in every public-containing diet.
        pool.sort(key=lambda r: r['document_group']=='usgs-mineral-commodity-summaries')
        if len(pool) < size:
            raise ValueError(f'Not enough examples for {label}')
        selected.extend(pool[:size])
    rng.shuffle(selected)
    return selected


def diets(output, original):
    output.mkdir(parents=True, exist_ok=False)
    signed = json.loads((original/'validation_report.json').read_text())['file_sha256']
    for name in ('train.jsonl', 'validation.jsonl', 'sources.json', 'split_plan.json'):
        if digest(original/name) != signed[name]:
            raise ValueError('Phase 41 inputs changed.')
    sources = {s['document_id']:s for s in json.loads((original/'sources.json').read_text())}
    training, validation = (load_jsonl(original / (split+'.jsonl')) for split in ('train','validation'))
    legacy = load_jsonl(Path('training_data/grounded_examples.jsonl'))
    public = [r for r in training if sources[r['document_id']]['origin']=='public_pdf']
    synthetic = [r for r in training if sources[r['document_id']]['origin']=='synthetic_pdf']
    additions = list(public_negatives(public, sources, original)) + list(legacy_examples(legacy,'train'))
    public = list({r['id']:r for r in public + additions}.values())
    validation += list(legacy_examples(legacy,'validation'))
    validation = list({r['id']:r for r in validation}.values())
    for row in public + synthetic + validation:
        row['origin'] = sources.get(row['document_id'], {}).get('origin','public_pdf')
    sizes = {}
    for name, rows in (
        ('public',strata(public,1440,42)),
        ('synthetic',strata(synthetic,1440,42)),
        ('mixed',strata(public,720,42) + strata(synthetic,720,42)),
    ):
        write_jsonl(output/(name+'.jsonl'), rows)
        sizes[name] = dict(Counter(r['origin']+'/'+r['case'] for r in rows))
    if {r['document_group'] for r in public+synthetic} & {r['document_group'] for r in validation}:
        raise ValueError('Groups cross the development splits.')
    write_jsonl(output/'validation.jsonl', validation)
    result = {'training': sizes, 'validation': dict(Counter(r['origin']+'/'+r['case'] for r in validation)),
              'sha256': {path.name:digest(path) for path in output.glob('*.jsonl')}}
    (output/'manifest.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(result, flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('operation',choices=('freeze','diets'))
    p.add_argument('output',type=Path)
    args=p.parse_args()
    original=Path('training_data/phase41_qa')
    if args.operation=='freeze':
        freeze(args.output,Path('data/phase44_public'),original)
    else:
        diets(args.output,original)


if __name__=='__main__':
    main()

