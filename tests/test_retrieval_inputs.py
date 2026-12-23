import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from training.retrieval_pairs import contrastive_pairs
from training.tokenizer import PAD, UNK, Vocabulary, tokenize


class TestRetrievalInputs(unittest.TestCase):
    def test_tokenization_padding_truncation_and_train_only_vocabulary(self):
        self.assertEqual(tokenize("It’s 1,234.50–6 miles!"), ["it's", "1234.50", "-", "6", "miles", "!"])
        train = {"split": "train", "instruction": "Five miles.", "citations": [{"excerpt": "5 miles"}]}
        held = {**train, "split": "test", "instruction": "Exclusiveword", "citations": [{"excerpt": "Heldonly"}]}
        vocab = Vocabulary.fit([held, train])
        self.assertEqual(vocab, Vocabulary.fit([train]))
        self.assertEqual(vocab.encode("exclusiveword miles!", 4), [UNK, vocab.ids["miles"], UNK, PAD])
        self.assertEqual(vocab.encode("five miles", 1), [vocab.ids["five"]])
        with TemporaryDirectory() as folder:
            path = Path(folder) / "vocab.json"
            vocab.save(path)
            self.assertEqual(Vocabulary.load(path), vocab)

    def test_annotated_negatives_and_split_local_fallback(self):
        def example(group, split, text):
            return {"id": group, "split": split, "document_group": group,
                    "instruction": "Which quantity is given?", "status": "supported",
                    "citations": [{"document_id": group, "page": 1, "excerpt": text}]}
        left = example("left", "train", "Five miles")
        right = example("right", "train", "Two days")
        held = example("held", "validation", "Ninety gallons")
        left["distractors"] = [{"document_id": "left", "page": 2, "excerpt": "Seven engines"}]
        missing = {**left, "id": "missing", "status": "insufficient_evidence", "citations": []}
        pairs = contrastive_pairs([left, right, held, missing])
        self.assertEqual([pair.example_id for pair in pairs], ["left", "right"])
        self.assertEqual([pair.negative_kind for pair in pairs], ["annotated", "other_document"])
        self.assertTrue(all(pair.negative.group == "left" for pair in pairs))
        self.assertEqual(contrastive_pairs([left, right, held], "validation"), [])
