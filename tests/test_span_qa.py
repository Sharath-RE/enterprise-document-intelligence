import unittest

try:
    import torch
except ImportError:
    torch = None

if torch is not None:
    from training.span_qa import Config, SpanEncoder, SpanVocabulary, batch, conditioned_forward, objective, select_spans, source_span, windows
    from training.span_qa_metrics import calibrate, summarize
    from training.span_qa_comparison import risk_threshold


@unittest.skipIf(torch is None, 'Optional PyTorch environment')
class SpanQATest(unittest.TestCase):
    def test_long_windows_keep_the_original_character_offsets(self):
        passage = 'background ' * 48 + 'Exact: £1,250.50 – net; later text.'
        text = '£1,250.50 – net'
        start = passage.index(text)
        gold = dict(text=text, start=start, end=start + len(text))
        train = dict(split='train', question='What amount?', passage=passage)
        validation = dict(split='validation', question='UNSEEN', passage='UNSEEN')
        vocabulary = SpanVocabulary.fit([train, validation])
        self.assertNotIn('unseen', vocabulary.ids)
        config = Config(passage_tokens=32, stride=16, max_answer_tokens=8)
        chunks = list(windows(train['question'], passage, vocabulary, config, gold=gold))
        self.assertIsNone(chunks[0].target)
        selected = next(window for window in chunks if window.target)
        self.assertEqual(source_span(selected, *selected.target, passage), gold)

    def test_predictions_cannot_select_question_or_padding_tokens(self):
        vocabulary = SpanVocabulary.fit([dict(split='train', question='Pick a value', passage='18 cm long')])
        config = Config()
        chunks = [next(windows('Pick a value', '18 cm long', vocabulary, config)),
                  next(windows('Value?', '7 mm', vocabulary, config))]
        ids, passage, target = batch(chunks, 'cpu')
        model = SpanEncoder(len(vocabulary.terms), config)
        output = model(ids, passage)
        loss = objective(output, target)
        self.assertTrue(torch.isfinite(loss).item())
        loss.backward()
        _, starts, ends = select_spans(output, passage, config.max_answer_tokens)
        for i, (start, end) in enumerate(zip(starts, ends)):
            self.assertTrue(passage[i, start] and passage[i, end])
            self.assertLessEqual(start, end)

    def test_calibration_rejects_nonvalidation_rows_and_counts_unsupported(self):
        positive = dict(text='two points', start=0, end=10)
        predictions = [dict(score=2., span=positive), dict(score=-1., span=positive)]
        rows = [dict(split='validation', answerable=True, answer_span=positive),
                dict(split='validation', answerable=False, answer_span=None)]
        self.assertEqual(calibrate(rows, predictions), (2., 1.))
        with self.assertRaises(ValueError):
            calibrate([dict(row, split='test') for row in rows], predictions)
        metrics = summarize([dict(gold='two points', answer='points', supported=False),
                             dict(gold=None, answer=None, supported=False)])
        self.assertEqual(metrics['unsupported_answers'], 1)
        self.assertEqual(metrics['correct_abstentions'], 1)
        self.assertAlmostEqual(metrics['token_f1'], 2 / 3)

    def test_conditioned_span_keeps_oov_lexical_identity(self):
        vocab = SpanVocabulary.fit([dict(split='train', question='known value', passage='8 mm')])
        config = Config(evidence_features=True)
        window = next(windows('What is Lidar?', 'Lidar \u2013 radar.', vocab, config))
        self.assertEqual(window.features[window.prefix][0], True)
        self.assertEqual(window.features[window.prefix + 2][0], False)
        self.assertNotEqual(window.pieces[window.prefix], window.pieces[window.prefix + 2])
        ids, mask, target = batch([window], 'cpu')
        model = SpanEncoder(len(vocab.terms), config)
        (_, start, end), loss = conditioned_forward(model, ids, mask, [window], target)
        self.assertTrue(torch.isfinite(loss).item())
        loss.backward()
        self.assertTrue(mask[0, start.item()] and mask[0, end.item()])

    def test_risk_threshold_uses_both_validation_origins(self):
        span = dict(text='ten days', start=0, end=8)
        rows = [dict(split='validation', origin=origin, answerable=bool(gold), answer_span=gold)
                for origin in ('public_pdf', 'synthetic_pdf') for gold in (span, None)]
        guesses = [dict(span=span, score=score) for score in (2., 0., 1., -1.)]
        self.assertEqual(risk_threshold(rows, guesses), (1., 1.))
        rows[0]['split'] = 'test'
        with self.assertRaises(ValueError):
            risk_threshold(rows, guesses)
