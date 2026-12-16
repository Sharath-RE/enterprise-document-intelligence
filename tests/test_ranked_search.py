import unittest

from backend.app.search.ranked_search import rank_passages


class TestRankedSearch(unittest.TestCase):
    def test_ranks_by_distinct_matching_words(self):
        chunks = [
            (3, "Hybrid methods appear in the hybrid section."),
            (8, "This passage covers Python."),
            (12, "Compare lexical search/BM25 and hybrid search."),
        ]

        results = rank_passages("hybrid BM25", chunks)
        scores_and_pages = [(score, page) for score, page, passage in results]

        self.assertEqual(scores_and_pages, [(2, 12), (1, 3)])