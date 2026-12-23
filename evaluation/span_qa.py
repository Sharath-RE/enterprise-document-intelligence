"""Evaluate one frozen span checkpoint on supplied passages and whole PDFs."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from urllib.parse import quote

import torch

from evaluation.representative import reviewer
from training.dataset import load_jsonl, normalized
from training.extractive_dataset import contains_phrase, digest, source_pages
from training.span_qa import windows
from training.span_qa_metrics import summarize
from training.train_span_qa import frozen_hashes, get_device, load_model, memory, predict


def latency(values):
    times = sorted(case['milliseconds'] for case in values)
    return {'mean_ms': sum(times) / len(times), 'p95_ms': times[min(len(times) - 1, int(.95 * len(times)))]}


def slices(cases):
    return {name: {**summarize(items), 'latency': latency(items), 'negative_cases': negative_cases(items)}
            for name, items in (
                ('all', cases),
                ('public', [case for case in cases if case['origin'] == 'public_pdf']),
                ('synthetic', [case for case in cases if case['origin'] == 'synthetic_pdf']),
            )}


def negative_cases(cases):
    results = {}
    for label in ('misleading_passage', 'missing_information'):
        rows = [case for case in cases if case['case'] == label]
        if rows:
            results[label] = {'cases': len(rows), 'abstained': sum(case['answer'] is None for case in rows)}
    return results


def passage_test(model, vocab, threshold, rows, sources, device):
    cases = []
    for row in rows:
        start = perf_counter()
        encoded = list(windows(row['question'], row['passage'], vocab, model.config))
        candidates, _ = predict(model, encoded, [row], 32, device)
        milliseconds = (perf_counter() - start) * 1000
        candidate = candidates[0]
        span = candidate['span'] if candidate['score'] >= threshold else None
        same = span is not None and span == row['answer_span']
        cases.append({
            'id': row['id'], 'case': row['case'], 'question': row['question'],
            'origin': sources[row['document_id']]['origin'], 'document_id': row['document_id'],
            'gold': row['answer_span']['text'] if row['answer_span'] else None,
            'physical_page': row['physical_page'], 'answer': span['text'] if span else None,
            'prediction': span, 'candidate': candidate, 'supported': same, 'source_exact': same,
            'source_offset': row['passage_start'] + span['start'] if span else None, 'milliseconds': milliseconds,
        })
    return cases


def document_candidate(model, vocab, threshold, question, pages, device):
    rows, encoded = [], []
    for page, text in enumerate(pages, 1):
        current = list(windows(question, text, vocab, model.config, len(rows)))
        if not current:
            continue
        rows.append({'passage': text, 'physical_page': page})
        encoded.extend(current)
    if not encoded:
        return None, None
    candidates, _ = predict(model, encoded, rows, 32, device)
    best = max(range(len(candidates)), key=lambda i: candidates[i]['score'])
    if candidates[best]['score'] < threshold:
        return None, candidates[best]
    item = candidates[best]
    return {**item['span'], 'physical_page': rows[best]['physical_page']}, item


def document_rows(rows):
    by_id = {row['id']: row for row in rows}
    unique = {}
    for row in rows:
        gold = by_id[row['paired_positive_id']] if row['paired_positive_id'] else row
        key = gold['document_id'], gold['question']
        if key in unique and unique[key]['answer_span'] != gold['answer_span']:
            raise ValueError('Conflicting document-level answer spans.')
        unique.setdefault(key, gold)
    return list(unique.values())


def gold_position(row):
    answer = row['answer_span']
    if answer:
        offset = row['passage_start']
        return {'text': answer['text'], 'start': answer['start'] + offset, 'end': answer['end'] + offset,
                'physical_page': row['physical_page']}
    return None


def covers_source(normalized_page, excerpt, position):
    start = normalized_page.find(excerpt)
    while start >= 0:
        if start <= position < start + len(excerpt):
            return True
        start = normalized_page.find(excerpt, start + 1)
    return False


def baseline_support(gold, pages, answer, citations, request, route):
    if not gold or not answer or not contains_phrase(answer, gold['text']):
        return False
    page = pages[gold['physical_page'] - 1]
    # Test public and synthetic source views are whitespace-normalized plain text.
    for citation in citations:
        if citation['page'] != gold['physical_page']:
            continue
        excerpt = normalized(citation['excerpt'])
        source = request(route + '/citations/' + quote(citation['passage_id'], safe=''))
        if (source['page'] == citation['page'] and source['document_id'] == citation['document_id']
                and excerpt in normalized(source['excerpt'])
                and covers_source(normalized(page), excerpt, len(normalized(page[:gold['start']].rstrip()))
                                  + int(gold['start'] > 0 and page[gold['start'] - 1].isspace()))):
            return True
    return False


def document_test(model, vocab, threshold, rows, sources, directory, device):
    learned, baseline = [], []
    documents = {}
    with TemporaryDirectory(prefix='span-qa-test-') as temp:
        with reviewer(Path(temp) / 'review.sqlite3') as request:
            for row in document_rows(rows):
                document = row['document_id']
                info = sources[document]
                if document not in documents:
                    path = directory / info['pdf']
                    if digest(path) != document:
                        raise ValueError('Source PDF differs from the held-out manifest.')
                    uploaded = request('/api/documents', path.read_bytes(), 'application/pdf', path.name)
                    documents[document] = (source_pages(path, info['view']), '/api/documents/' + uploaded['id'])
                pages, route = documents[document]
                gold = gold_position(row)
                common = {'id': row['id'], 'question': row['question'], 'case': row['case'],
                          'origin': info['origin'], 'document_id': document,
                          'gold': gold['text'] if gold else None, 'gold_source': gold}
                start = perf_counter()
                span, candidate = document_candidate(model, vocab, threshold, row['question'], pages, device)
                milliseconds = (perf_counter() - start) * 1000
                same = span is not None and span == gold
                learned.append(dict(common, answer=span['text'] if span else None, prediction=span, candidate=candidate,
                                    milliseconds=milliseconds, supported=same, source_exact=same))
                start = perf_counter()
                reply = request(route + '/review', json.dumps({'task': 'question', 'query': row['question']}).encode())
                base_milliseconds = (perf_counter() - start) * 1000
                text = reply.get('answer') if reply['status'] == 'supported_answer' else None
                supported = baseline_support(gold, pages, text, reply['citations'], request, route)
                baseline.append(dict(common, answer=text, status=reply['status'], citations=reply['citations'],
                                     milliseconds=base_milliseconds, supported=supported,
                                     source_exact=supported and normalized(text) == normalized(gold['text'])))
    return learned, baseline


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset', type=Path)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--device', choices=('auto', 'cpu', 'cuda'), default='auto')
    parser.add_argument('--threads', type=int, default=4)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Choose a new report directory.')
    hashes = frozen_hashes(args.dataset, ('train.jsonl', 'validation.jsonl', 'test.jsonl', 'sources.json', 'split_plan.json'))
    device = get_device(args.device, args.threads)
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)
    model, vocab, state = load_model(args.checkpoint, device)
    if state['hashes'] != {key: value for key, value in hashes.items() if key != 'test.jsonl'}:
        raise ValueError('Checkpoint and evaluation corpus disagree.')
    rows = load_jsonl(args.dataset / 'test.jsonl')
    sources = {item['document_id']: item for item in json.loads((args.dataset / 'sources.json').read_text(encoding='utf-8'))}
    if any(row['split'] != 'test' or sources[row['document_id']]['split'] != 'test' for row in rows):
        raise ValueError('Expected only the held-out test split.')
    if sum(sources[row['document_id']]['origin'] == 'public_pdf' for row in rows) != 30:
        raise ValueError('Expected all 30 frozen public examples.')
    args.output.mkdir(parents=True, exist_ok=False)
    passage = passage_test(model, vocab, state['threshold'], rows, sources, device)
    (args.output / 'passage_cases.json').write_text(json.dumps(passage, ensure_ascii=False, indent=2), encoding='utf-8')
    passage_summary = slices(passage)
    print('Supplied passages:', json.dumps(passage_summary), flush=True)
    learned, baseline = document_test(model, vocab, state['threshold'], rows, sources, args.dataset, device)
    for name, cases in [('model_documents', learned), ('reviewer_documents', baseline)]:
        (args.output / (name + '.json')).write_text(json.dumps(cases, ensure_ascii=False, indent=2), encoding='utf-8')
    summary = dict(checkpoint_epoch=state['epoch'], checkpoint_sha256=digest(args.checkpoint), test_sha256=hashes['test.jsonl'],
                   threshold=state['threshold'], device=str(device), threads=args.threads,
                   parameters=sum(parameter.numel() for parameter in model.parameters()), memory=memory(device),
                   passage=passage_summary, model_documents=slices(learned), reviewer_documents=slices(baseline))
    (args.output / 'report.json').write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
