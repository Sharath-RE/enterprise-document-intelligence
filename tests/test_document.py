import unittest
from unittest.mock import patch

from pypdf import PageObject

from backend.app.ingestion.document import ingest_pdf
from backend.app.ingestion.pdf_reader import DocumentError
from pdf_fixture import make_image_pdf, make_pdf


class TestDocument(unittest.TestCase):
    def test_identity_and_original_page_number(self):
        original = make_pdf(None, "Useful text.")
        document = ingest_pdf(original, "test.pdf")
        same = ingest_pdf(original, "renamed.pdf")
        other = ingest_pdf(make_pdf("Useful text."), "test.pdf")
        self.assertEqual(document.original, original)
        self.assertEqual(document.id, same.id)
        self.assertNotEqual(document.id, other.id)
        self.assertEqual(document.passages, same.passages)
        self.assertEqual(document.passages[0].page, 2)
        self.assertEqual(document.passages[0].document_id, document.id)
        self.assertEqual(document.status, "partial")
        self.assertEqual(document.unavailable_pages, [1])

    def test_empty_and_textless_documents(self):
        self.assertEqual(ingest_pdf(make_pdf(), "empty.pdf").status, "empty")
        blank = ingest_pdf(make_pdf(None), "textless.pdf")
        self.assertEqual(blank.status, "no_readable_text")
        self.assertEqual(blank.pages[0].status, "no_text")

    def test_image_only_pdf_is_reported_without_ocr(self):
        document = ingest_pdf(make_image_pdf(), 'scan.pdf')
        self.assertEqual(document.status, 'no_readable_text')
        self.assertEqual(document.unavailable_pages, [1])

    def test_invalid_and_encrypted_documents(self):
        for original, code in [
            (b"invalid", "invalid_pdf"),
            (b"%PDF-1.4", "invalid_pdf"),
            (make_pdf("Private.", password="secret"), "encrypted_pdf"),
        ]:
            with self.subTest(code=code), self.assertRaises(DocumentError) as raised:
                ingest_pdf(original, "test.pdf")
            self.assertEqual(raised.exception.code, code)

    def test_failed_page_keeps_later_text(self):
        with patch.object(PageObject, "extract_text", side_effect=[ValueError(), "Later text."]):
            document = ingest_pdf(make_pdf(None, None), "partial.pdf")
        self.assertEqual(document.pages[0].status, "extraction_failed")
        self.assertEqual(document.passages[0].page, 2)
        self.assertEqual(document.status, "partial")

