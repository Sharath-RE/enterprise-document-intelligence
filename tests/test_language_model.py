from importlib.util import find_spec
import unittest


@unittest.skipUnless(find_spec("torch"), "Optional PyTorch training dependency is unavailable.")
class TestLanguageModel(unittest.TestCase):
    def test_attention_is_causal(self):
        import torch

        from training.language_model import LanguageModel

        torch.manual_seed(3)
        model = LanguageModel(12, context=12, width=16, layers=1)
        left, right = torch.tensor([[1, 4, 5, 6]]), torch.tensor([[1, 4, 10, 11]])
        torch.testing.assert_close(model(left)[:, :2], model(right)[:, :2])
        self.assertEqual(tuple(model(left).shape), (1, 4, 12))

    def test_train_only_tokenizer_and_target_mask(self):
        from training.language_model import EOS, IGNORE, UNKNOWN, ByteTokenizer, supervised

        train = dict(id="train", split="train", passage="Ice floats.", question="What floats?",
                     supported=True, answer="Ice")
        held = dict(train, split="test", passage="Special marker €.")
        tokenizer = ByteTokenizer.fit([train, held])
        self.assertEqual(tokenizer, ByteTokenizer.fit([train]))
        self.assertIn(UNKNOWN, tokenizer.encode("€"))
        self.assertEqual(tokenizer.decode(tokenizer.encode("Ice")), "Ice")
        ids, labels = supervised(train, tokenizer, 100)
        self.assertEqual(len(ids), len(labels))
        expected = tokenizer.encode("Ice") + [EOS]
        self.assertEqual(labels[-len(expected):], expected)
        self.assertTrue(all(value == IGNORE for value in labels[:-len(expected)]))
