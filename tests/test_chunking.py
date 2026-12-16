import unittest

from backend.app.ingestion.chunking import chunk_page


class TestChunkPage(unittest.TestCase):
    def test_keeps_final_word_and_original_page_number(self):
        chunks = chunk_page(12, "Requests must reach the manager.", max_words=4)

        self.assertEqual(chunks, [
            (12, "Requests must reach the"),
            (12, "manager."),
        ])