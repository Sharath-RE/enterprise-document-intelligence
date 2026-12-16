import unittest

from backend.app.search.bm25 import rank_passages


class TestBM25(unittest.TestCase):
    def test_rare_term_ranks_above_common_term(self):
        chunks = [
            (3, "Search finds leave policies."),
            (8, "Search finds travel policies."),
            (12, "BM25 ranks relevant passages."),
        ]

        matches = rank_passages("search BM25", chunks)
        pages = [page for score, page, passage in matches]

        self.assertCountEqual(pages, [3, 8, 12])
        self.assertEqual(pages[0], 12)
        self.assertGreater(matches[0][0], matches[1][0])