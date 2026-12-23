"""Records and source validation for passage-level extractive QA."""
import json
import re
from collections import Counter
from hashlib import sha256
from pathlib import Path, PurePosixPath
from urllib.parse import urlsplit

from pypdf import PdfReader

from backend.app.ingestion.pdf_reader import read_pdf_pages
from backend.app.tables import layout_text
from training.dataset import SPLITS, load_jsonl, normalized


LABELS = {'supported', 'misleading_passage', 'missing_information'}
CATEGORIES = {'report', 'invoice', 'policy', 'form', 'manual', 'table', 'resume', 'blood_report'}
DOMAIN_FIELDS = {
    'resume': {'identity', 'name', 'email', 'phone', 'skills', 'education', 'experience'},
    'blood_report': {'test_name', 'result', 'unit', 'reference_range'},
    'general': {'field', 'date', 'amount', 'table_cell', 'finding'},
}


def document_domain(document_type):
    return document_type if document_type in {'resume', 'blood_report'} else 'general'


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def source_pages(path, view):
    if view == 'plain':
        return [' '.join(text.split()) for _, text in read_pdf_pages(path)]
    if view == 'layout':
        reader = PdfReader(path)
        return [layout_text(reader, page) or '' for page in range(1, len(reader.pages) + 1)]
    raise ValueError(f'Unknown source view: {view}')


def contains_phrase(text, phrase):
    return re.search(rf'(?<!\w){re.escape(normalized(phrase))}(?!\w)', normalized(text)) is not None


def example(source, question, page, passage, passage_start, answer_type, case,
            *, span=None, positive_id=None, absence_terms=None, field=None):
    identifier = sha256(json.dumps([source['document_id'], question, page, passage_start, case],
                                   ensure_ascii=False).encode('utf-8')).hexdigest()[:24]
    return {
        'id': identifier, 'split': source['split'], 'document_id': source['document_id'],
        'document_group': source['document_group'], 'document_type': source['document_type'],
        'document_domain': document_domain(source['document_type']),
        **({'field': field} if field is not None else {}),
        'question': question, 'physical_page': page, 'passage': passage, 'passage_start': passage_start,
        'answer_type': answer_type, 'answerable': case == 'supported',
        'document_answerable': case != 'missing_information', 'case': case,
        'answer_span': span, 'paired_positive_id': positive_id, 'absence_terms': absence_terms or [],
    }


def answer_span(passage, start, end):
    return {'text': passage[start:end], 'start': start, 'end': end}


def write_jsonl(path, rows):
    with path.open('x', encoding='utf-8', newline='\n') as output:
        for row in rows:
            output.write(json.dumps(row, ensure_ascii=False, separators=(',', ':')) + '\n')


def read_sources(directory, manifest, split_plan):
    sources, pages, boundaries = {}, {}, {}
    for source in manifest:
        document = source['document_id']
        group, split = source['document_group'], source['split']
        path = PurePosixPath(source['pdf'])
        if (len(path.parts) != 2 or path.parts[0] != 'sources' or path.suffix.lower() != '.pdf'
                or document in sources or split not in SPLITS or split_plan.get(group) != split
                or source['document_type'] not in CATEGORIES):
            raise ValueError(f'{group}: invalid or duplicate source record')
        domain = document_domain(source['document_type'])
        if source.get('document_domain', domain) != domain:
            raise ValueError(f'{group}: invalid document domain')
        if not all(source.get(key) for key in ('credit', 'reuse_terms')):
            raise ValueError(f'{group}: missing source credit or terms')
        if source['origin'] == 'public_pdf':
            if not all(urlsplit(source.get(key, '')).scheme == 'https' for key in ('url', 'reuse_url')):
                raise ValueError(f'{group}: public PDF requires source and reuse URLs')
            if source.get('source_sha256') != document:
                raise ValueError(f'{group}: public PDF does not match its declared revision')
        elif source['origin'] != 'synthetic_pdf' or source.get('url'):
            raise ValueError(f'{group}: invalid synthetic provenance')
        if digest(directory / path) != document:
            raise ValueError(f'{group}: PDF checksum differs')
        text = source_pages(directory / path, source['view'])
        if not text or len(text) != source['physical_pages'] or not any(text):
            raise ValueError(f'{group}: no matching extractable physical pages')
        sources[document] = source
        pages[document] = text
        for content in (normalized(item) for item in (*text, '\n'.join(text)) if item.strip()):
            if boundaries.setdefault(content, split) != split:
                raise ValueError(f'{group}: exact page or document content crosses splits')
    if set(split_plan) != {source['document_group'] for source in sources.values()}:
        raise ValueError('The split plan and source manifest disagree')
    return sources, pages


def validate(directory):
    manifest = json.loads((directory / 'sources.json').read_text(encoding='utf-8'))
    split_plan = json.loads((directory / 'split_plan.json').read_text(encoding='utf-8'))
    sources, pages = read_sources(directory, manifest, split_plan)
    rows, by_id, pairs, passage_splits, question_splits = [], {}, set(), {}, {}
    for split in sorted(SPLITS):
        split_rows = load_jsonl(directory / f'{split}.jsonl')
        if not split_rows:
            raise ValueError(f'{split}: empty split')
        for row in split_rows:
            identifier, document = row['id'], row['document_id']
            source = sources[document]
            domain = document_domain(source['document_type'])
            page, start, passage = row['physical_page'], row['passage_start'], row['passage']
            question, case = row['question'], row['case']
            if (identifier in by_id or case not in LABELS or row['split'] != split or source['split'] != split
                    or any(row[key] != source[key] for key in ('document_type', 'document_group'))
                    or not question.strip() or not passage.strip() or type(page) is not int
                    or page < 1 or page > len(pages[document]) or type(start) is not int or start < 0):
                raise ValueError(f'{identifier}: invalid row or source mapping')
            field = row.get('field')
            if (row.get('document_domain', domain) != domain
                    or (field is not None and (not isinstance(field, str) or field not in DOMAIN_FIELDS[domain]))):
                raise ValueError(f'{identifier}: invalid document domain or field')
            if pages[document][page - 1][start:start + len(passage)] != passage:
                raise ValueError(f'{identifier}: passage is not verbatim at the physical page offset')
            qkey, pkey = normalized(question), normalized(passage)
            if (qkey, pkey) in pairs:
                raise ValueError(f'{identifier}: duplicate question and passage')
            pairs.add((qkey, pkey))
            if (passage_splits.setdefault(pkey, split) != split
                    or question_splits.setdefault(qkey, split) != split):
                raise ValueError(f'{identifier}: exact question or passage crosses splits')
            if row['answerable'] is not (case == 'supported') or row['document_answerable'] is not (case != 'missing_information'):
                raise ValueError(f'{identifier}: answerability labels disagree')
            span, link, terms = row['answer_span'], row['paired_positive_id'], row['absence_terms']
            if case == 'supported':
                if (not isinstance(span, dict) or type(span['start']) is not int or type(span['end']) is not int
                        or not 0 <= span['start'] < span['end'] <= len(passage)
                        or not span['text'].strip() or passage[span['start']:span['end']] != span['text']
                        or link is not None or terms):
                    raise ValueError(f'{identifier}: invalid answer span')
            elif span is not None or ((case == 'misleading_passage') != bool(link)):
                raise ValueError(f'{identifier}: negative rows require a null span and only misleading rows have links')
            if case == 'missing_information':
                if not terms or any(not term.strip() or any(contains_phrase(text, term) for text in pages[document])
                                    for term in terms):
                    raise ValueError(f'{identifier}: requested absence did not pass the document-wide phrase check')
            elif terms:
                raise ValueError(f'{identifier}: unexpected absence terms')
            by_id[identifier] = row
        rows.extend(split_rows)

    for row in rows:
        if row['case'] != 'misleading_passage':
            continue
        positive = by_id.get(row['paired_positive_id'])
        if (not positive or not positive['answerable']
                or any(row[key] != positive[key] for key in ('split', 'document_id', 'document_group', 'question', 'answer_type'))
                or row.get('field') != positive.get('field')
                or row['physical_page'] == positive['physical_page']
                or contains_phrase(row['passage'], positive['answer_span']['text'])):
            raise ValueError(f"{row['id']}: misleading passage is not a valid pair")
    if {row['document_id'] for row in rows} != set(sources):
        raise ValueError('Some source records have no training or evaluation rows')
    return metrics(rows, sources)


def metrics(rows, sources):
    result = {'examples': len(rows), 'documents': len(sources),
              'document_groups': len({source['document_group'] for source in sources.values()}), 'splits': {}}
    for split in sorted(SPLITS | {'all'}):
        selected = [row for row in rows if split == 'all' or row['split'] == split]
        documents = {row['document_id'] for row in selected}
        result['splits'][split] = {
            'examples': len(selected), 'documents': len(documents),
            'document_groups': len({sources[doc]['document_group'] for doc in documents}),
            'cases': dict(Counter(row['case'] for row in selected)),
            'origins': dict(Counter(sources[row['document_id']]['origin'] for row in selected)),
            'document_types': dict(Counter(row['document_type'] for row in selected)),
            'document_domains': dict(Counter(document_domain(row['document_type']) for row in selected)),
            'supported_answer_types': dict(Counter(row['answer_type'] for row in selected if row['answerable'])),
        }
    return result
