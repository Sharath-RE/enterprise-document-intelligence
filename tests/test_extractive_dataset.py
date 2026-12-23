import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from tests.pdf_fixture import make_pdf
from training.dataset import load_jsonl
from training.extractive_dataset import answer_span, digest, example, validate, write_jsonl
from training.prepare_extractive import json_file, store_pdf


class TestExtractiveDataset(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        (self.root / 'sources').mkdir()
        self.sources = []
        self.rows = {}
        for split, unit, result in (('train', 'north', '16 mV'), ('validation', 'south', '21 mV'), ('test', 'west', '38 mV')):
            pdf = make_pdf(f'{unit.capitalize()} bench\nObserved voltage: {result}',
                           f'{unit.capitalize()} control bench\nObserved voltage: 90 mV')
            source, pages = store_pdf(self.root, unit, pdf, {
                'split': split, 'document_group': f'voltage-{unit}', 'document_type': 'table',
                'origin': 'synthetic_pdf', 'view': 'plain', 'url': None,
                'credit': 'Test fixture', 'reuse_terms': 'Project-authored test',
            })
            self.sources.append(source)
            question = f'What voltage did the {unit} bench record?'
            start = pages[0].index(result)
            positive = example(source, question, 1, pages[0], 0, 'number', 'supported',
                               span=answer_span(pages[0], start, start + len(result)))
            self.rows[split] = [positive,
                                example(source, question, 2, pages[1], 0, 'number', 'misleading_passage',
                                        positive_id=positive['id']),
                                example(source, f'How much did the {unit} bench cost?', 1, pages[0], 0,
                                        'amount', 'missing_information', absence_terms=['cost', 'purchase price'])]
            write_jsonl(self.root / f'{split}.jsonl', self.rows[split])
        json_file(self.root / 'sources.json', self.sources)
        json_file(self.root / 'split_plan.json', {source['document_group']: source['split'] for source in self.sources})

    def rewrite_train(self, rows):
        path = self.root / 'train.jsonl'
        path.unlink()
        write_jsonl(path, rows)

    def test_validates_offsets_against_saved_pdf_sources(self):
        stats = validate(self.root)
        self.assertEqual(stats['examples'], 9)
        self.assertEqual(stats['splits']['train']['cases'],
                         {'supported': 1, 'misleading_passage': 1, 'missing_information': 1})
        rows = load_jsonl(self.root / 'train.jsonl')
        rows[0]['answer_span']['start'] -= 1
        self.rewrite_train(rows)
        with self.assertRaisesRegex(ValueError, 'invalid answer span'):
            validate(self.root)

    def test_rejects_copied_pages_across_different_pdfs(self):
        source = self.sources[2]
        path = self.root / source['pdf']
        path.write_bytes(make_pdf('West bench\nObserved voltage: 38 mV',
                                  'North bench\nObserved voltage: 16 mV'))
        source['document_id'] = digest(path)
        (self.root / 'sources.json').write_text(json.dumps(self.sources), encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'content crosses splits'):
            validate(self.root)

    def test_missing_and_misleading_labels_require_different_evidence(self):
        rows = load_jsonl(self.root / 'train.jsonl')
        rows[2]['absence_terms'] = ['observed voltage']
        self.rewrite_train(rows)
        with self.assertRaisesRegex(ValueError, 'absence did not pass'):
            validate(self.root)
        rows[2]['absence_terms'] = ['purchase price']
        rows[1]['paired_positive_id'] = self.rows['test'][0]['id']
        self.rewrite_train(rows)
        with self.assertRaisesRegex(ValueError, 'not a valid pair'):
            validate(self.root)

    def test_domain_fields_validate_without_rewriting_older_datasets(self):
        directory = self.root / 'domains'
        (directory / 'sources').mkdir(parents=True)
        sources = []
        plans = {}
        for split, kind, field, label, value in (
            ('train', 'resume', 'education', 'Education', 'BSc Applied Science'),
            ('validation', 'blood_report', 'reference_range', 'Printed range', '12 - 16'),
            ('test', 'invoice', 'amount', 'Total paid', '$460.25'),
        ):
            source, pages = store_pdf(directory, kind, make_pdf(f'{label}: {value}'), {
                'split': split, 'document_group': kind, 'document_type': kind, 'origin': 'synthetic_pdf',
                'view': 'plain', 'url': None, 'credit': 'Fixture', 'reuse_terms': 'Project-authored test',
            })
            at = pages[0].index(value)
            row = example(source, f'What is the {label}?', 1, pages[0], 0, 'field', 'supported',
                          span=answer_span(pages[0], at, at + len(value)), field=field)
            write_jsonl(directory / f'{split}.jsonl', [row])
            sources.append(source)
            plans[kind] = split
        json_file(directory / 'sources.json', sources)
        json_file(directory / 'split_plan.json', plans)
        self.assertEqual(validate(directory)['splits']['all']['document_domains'],
                         {'resume': 1, 'blood_report': 1, 'general': 1})
        row['field'] = 'education'
        (directory / 'test.jsonl').write_text(json.dumps(row) + '\n', encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'invalid document domain or field'):
            validate(directory)
