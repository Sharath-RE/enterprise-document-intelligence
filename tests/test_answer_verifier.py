import unittest

try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None, 'Optional PyTorch environment')
class AnswerVerifierTest(unittest.TestCase):
    def test_fold_keeps_shared_source_text_and_articles_together(self):
        from training.answer_verifier import groups_for_folds

        rows = [dict(document_group=group, passage=text) for group, text in
                [('one', 'shared'), ('one', 'standalone'), ('two', 'shared'),
                 ('two', 'bridge'), ('three', 'bridge'), ('three', 'another')]]
        folds = groups_for_folds(rows)
        self.assertEqual(len(set(folds)), 1)
        self.assertEqual(list(reversed(groups_for_folds(list(reversed(rows))))), folds)

    def test_platt_fit_uses_validation_and_preserves_score_order(self):
        from training.answer_verifier import confidence_map

        gold = dict(text='oak', start=0, end=3)
        wrong = dict(text='elm', start=4, end=7)
        rows = [dict(split='validation', answer_span=gold, alternatives=[gold]),
                dict(split='validation', answer_span=None, alternatives=[])]
        guesses = [dict(score=2., span=gold), dict(score=-2., span=wrong)]
        slope, intercept = confidence_map(rows, guesses)
        self.assertGreater(slope, 0.)
        self.assertGreater(2 * slope + intercept, -2 * slope + intercept)
        with self.assertRaises(ValueError):
            confidence_map([dict(rows[0], split='train'), rows[1]], guesses)
