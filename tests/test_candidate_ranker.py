import unittest

try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None, 'Optional PyTorch environment')
class CandidateRankerTest(unittest.TestCase):
    def test_exact_source_spans_and_same_passage_hard_negatives(self):
        from training.answer_candidates import fit_idf
        from training.candidate_ranker import encode, packed

        passage = 'Ana won bronze in 2021. Amélie won gold in 2023.'

        def row(question, answer):
            at = passage.index(answer) if answer else 0
            span = dict(text=answer, start=at, end=at + len(answer)) if answer else None
            return dict(id=question, passage=passage, question=question, split='train',
                        answerable=span is not None, answer_span=span, alternatives=[span] if span else [])

        rows = [row('Who won bronze?', 'Ana'), row('Who won gold?', 'Amélie'), row('Who won silver?', None)]
        weights = fit_idf(rows)
        examples = encode(rows, weights, training=True)
        for index, positive in enumerate(examples[:2]):
            self.assertEqual([passage[left:right] for (left, right), gold in zip(positive.offsets, positive.gold) if gold],
                             [rows[index]['answer_span']['text']])
            self.assertEqual([passage[left:right] for (left, right), hard in zip(positive.offsets, positive.hard) if hard],
                             [rows[1-index]['answer_span']['text']])
        self.assertFalse(examples[2].hard.any())
        self.assertEqual(packed(examples, 'cpu')[-1].tolist(), [1, 1, 0])
        with self.assertRaises(ValueError):
            fit_idf([dict(rows[0], split='validation')])

    def test_hard_negative_gradient_and_unanswerable_classification(self):
        from training.candidate_ranker import losses

        scores = torch.zeros(2, 3, requires_grad=True)
        logits = torch.zeros(2, requires_grad=True)
        gold = torch.tensor([[True, False, False], [False, False, False]])
        hard = torch.tensor([[False, True, False], [False, False, False]])
        loss, _ = losses(scores, logits, gold, hard, torch.tensor([1., 0.]))
        loss.backward()
        self.assertGreater(scores.grad[0, 1], scores.grad[0, 2])
        self.assertFalse(scores.grad[1].any())
        self.assertGreater(logits.grad[1], 0)
