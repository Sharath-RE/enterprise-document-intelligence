import unittest

try:
    import torch
except ImportError:
    torch = None

if torch is not None:
    from training.bpe_span import CONFIG, qa_windows
    from training.byte_bpe import ByteBPE, FIRST_BYTE
    from training.span_qa import source_span
    from training.train_bpe_qa import calibrate_coverage


@unittest.skipIf(torch is None, 'Optional PyTorch environment')
class ByteSpanTest(unittest.TestCase):
    def test_round_trip_for_unseen_unicode_bytes_and_boundaries(self):
        text = 'é 😀 — 750'
        bpe = ByteBPE(())
        terms = list(bpe.tokens(text))
        self.assertEqual(bytes(item.id - FIRST_BYTE for item in terms).decode('utf-8'), text)
        emoji = [term for term in terms if term.piece == '😀']
        self.assertEqual(len(emoji), 4)
        self.assertEqual([item.starts_character for item in emoji], [True, False, False, False])
        self.assertEqual([item.ends_character for item in emoji], [False, False, False, True])
        self.assertTrue(all(text[item.start:item.end] == '😀' for item in emoji))

    def test_fitting_is_train_only_and_offsets_survive_long_windows(self):
        row = dict(split='train', question='Which figure?', passage='The figure is estimated to be ten.')
        bpe = ByteBPE.fit([row], 24)
        self.assertEqual(bpe.merges, ByteBPE.fit([row], 24).merges)
        with self.assertRaises(ValueError):
            ByteBPE.fit([row, dict(row, split='validation')])
        text = 'metadata ' * 130 + 'Résumé: 😀 books.'
        start = text.index('😀')
        gold = dict(text='😀', start=start, end=start+1)
        group = list(qa_windows('What symbol is used?', text, bpe, CONFIG, gold=gold))
        self.assertIsNone(group[0].target)
        selected = next(window for window in group if window.target)
        self.assertEqual(source_span(selected,*selected.target,text), gold)
        left,right = selected.target
        self.assertTrue(selected.boundaries[left][0])
        self.assertTrue(selected.boundaries[right][1])

    def test_validation_selection_flags_an_all_wrong_model(self):
        gold = dict(text='yes',start=0,end=3)
        wrong = dict(text='no',start=0,end=2)
        rows = [dict(split='validation',answer_span=gold),dict(split='validation',answer_span=None)]
        self.assertEqual(calibrate_coverage(rows,[dict(span=gold,score=2.),dict(span=wrong,score=0.)])[0],2.)
        self.assertIsNone(calibrate_coverage(rows,[dict(span=wrong,score=2.),dict(span=wrong,score=0.)])[1])
        with self.assertRaises(ValueError):
            calibrate_coverage([dict(rows[0],split='test'),rows[1]],[dict(span=gold,score=2.),dict(span=wrong,score=0.)])

    def test_calibration_rejects_threshold_worse_than_abstaining(self):
        gold = dict(text='yes', start=0, end=3)
        wrong = dict(text='no', start=0, end=2)
        rows = [dict(split='validation', answer_span=gold)] + [dict(split='validation', answer_span=None)] * 3
        guesses = [dict(span=gold, score=1.), *[dict(span=wrong, score=2.)] * 3]
        old, utility = calibrate_coverage(rows, guesses, allow_below_abstention=True)
        self.assertEqual(old, 1.)
        self.assertLess(utility, .25)
        threshold, utility = calibrate_coverage(rows, guesses)
        self.assertGreater(threshold, max(guess['score'] for guess in guesses))
        self.assertIsNone(utility)

    def test_same_passage_margin_updates_the_requested_endpoints(self):
        from training.bpe_span import prepare_windows
        from training.span_conditioning_probe import ABSENT, competing_spans
        from training.span_qa import conditional_margin

        passage = 'Ana won silver. Jen won gold.'
        rows = [dict(question='Who won silver?', passage=passage, answerable=True,
                     answer_span=dict(text='Ana', start=0, end=3)),
                dict(question='Who won gold?', passage=passage, answerable=True,
                     answer_span=dict(text='Jen', start=16, end=19))]
        rows, windows, _ = prepare_windows(rows, ByteBPE(()), CONFIG, train=True)
        competitors = competing_spans(rows, windows, CONFIG.max_answer_tokens)
        self.assertEqual(source_span(windows[0], *competitors[0], passage), rows[1]['answer_span'])
        logits = torch.zeros(2, max(len(item.ids) for item in windows), requires_grad=True)
        ends = torch.zeros_like(logits, requires_grad=True)
        targets = torch.tensor([item.target for item in windows])
        loss = conditional_margin((logits, ends, torch.zeros(2)), targets, torch.tensor([competitors[0], ABSENT]))
        loss.backward()
        self.assertLess(logits.grad[0, windows[0].target[0]], 0)
        self.assertGreater(ends.grad[0, competitors[0][1]], 0)
        self.assertEqual(float(logits.grad[1].abs().sum()), 0)
