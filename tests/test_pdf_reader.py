import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from backend.app.ingestion.pdf_reader import read_pdf_pages
from pdf_fixture import make_pdf


class TestPdfReader(unittest.TestCase):
    def test_reader_preserves_physical_page_numbers_after_blank_pages(self):
        sentence = "The review window closes on Friday."
        with TemporaryDirectory() as folder:
            pdf_path = Path(folder) / "review.pdf"
            pdf_path.write_bytes(make_pdf(*([None] * 11), sentence))
            pages = read_pdf_pages(pdf_path)

        self.assertEqual(len(pages), 12)
        self.assertEqual(pages[0], (1, ""))
        self.assertEqual(pages[11], (12, sentence))
