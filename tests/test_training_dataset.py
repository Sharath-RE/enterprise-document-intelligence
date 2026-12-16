import unittest
from pathlib import Path

from training.dataset import load_jsonl, score, validate


class TestTrainingDataset(unittest.TestCase):
    def setUp(self):
        self.rows = load_jsonl(Path(__file__).resolve().parents[1] / "training" / "synthetic.jsonl")

    def test_validation_detects_leakage_and_bad_citations(self):
        self.assertEqual(len(validate(self.rows)), 4)
        duplicate = dict(self.rows[0], id="duplicate", split="test")
        with self.assertRaisesRegex(ValueError, "leaks across splits"):
            validate(self.rows + [duplicate])
        self.rows[0]["citations"][0]["page"] = 2
        with self.assertRaisesRegex(ValueError, "outside its document"):
            validate(self.rows)

    def test_scoring_distinguishes_answer_quality_and_provenance(self):
        test_row = self.rows[2]
        predicted = [{
            "id": test_row["id"], "status": "supported",
            "answer": "The switch must remain accessible.",
            "citations": [dict(test_row["citations"][0], page=1)],
        }]
        result = score(validate(self.rows), predicted)
        self.assertEqual(result, {
            "test_cases": 2, "predicted": 1, "status_hits": 1, "phrase_cases": 1,
            "phrase_hits": 1, "evidence_hits": 0,
        })

