import unittest

from backend.app.search.phrase_search import find_pages


class TestPhraseSearch(unittest.TestCase):
    def test_returns_all_matching_page_numbers(self):
        pages = [
            (4, "Hybrid search combines two search methods."),
            (5, "This page covers Python."),
            (6, "When should we use HYBRID SEARCH?"),
        ]

        self.assertEqual(find_pages(pages, "hybrid search"), [4, 6])

    def test_returns_empty_list_when_phrase_is_missing(self):
        pages = [(4, "This page covers Python.")]

        self.assertEqual(find_pages(pages, "mango"), [])