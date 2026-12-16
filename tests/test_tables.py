import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.error import HTTPError
from urllib.parse import quote

from backend.app.ingestion.document import ingest_pdf
from backend.app.review import review_document
from backend.app.store import DocumentStore
from evaluation.representative import reviewer
from pdf_fixture import make_positioned_pdf


def harvest_fixture(duplicate=False, blank=False):
    return make_positioned_pdf([
        [(48, "Table C-2. Orchard harvest")],
        [(48, "Units: kilograms")],
        [(218, "Grade"), (378, "Grade")],
        [(48, "Year"), (225, "A"), (385, "B")],
        [(48, "2022"), (224, "17"), (382, "43")],
        [(48, "2023*"), (222, "123"), (382, "91" if not blank else "N/A")],
        [(48, "2023" if duplicate else "2024"), (223, "65"), (382, "31")],
        [(48, "* Values are rounded to whole kilograms.")],
    ])


class TestTables(unittest.TestCase):
    def test_table_alignment_and_note_in_signed_in_review(self):
        with TemporaryDirectory() as temporary:
            database = Path(temporary) / "evaluation.sqlite3"
            with reviewer(database) as request:
                upload = request("/api/documents", harvest_fixture(), "application/pdf", "orchard.pdf")
                route = "/api/documents/" + upload["id"]
                body = json.dumps({"task": "question", "query":
                                  "In Table C-2, give row 2023 and column Grade A?"}).encode()
                answer = request(route + "/review", body)
                self.assertEqual(answer["status"], "supported_answer")
                cell = answer["table_cell"]
                self.assertEqual((cell["row_label"], cell["column_heading"], cell["value"], cell["unit"]),
                                 ("2023", "Grade A", "123", "kilograms"))
                self.assertEqual(cell["page"], 2)
                self.assertEqual(cell["footnotes"], [{
                    "marker": "*", "text": "Values are rounded to whole kilograms.", "page": 2,
                }])
                self.assertEqual(answer["unavailable_pages"], [1])
                citation = answer["citations"][0]
                citation_path = route + "/citations/" + quote(citation["passage_id"], safe="")
                layout = request(citation_path)
                self.assertIn(citation["excerpt"], layout["excerpt"])
                self.assertIn("Units: kilograms", layout["excerpt"])
                self.assertEqual(layout["document_id"], upload["id"])

                # Reuse the live server with a second authenticated owner.
                other = DocumentStore(database).create_user("second-owner")
                with self.assertRaises(HTTPError) as denied:
                    request(citation_path, token=other)
                self.assertEqual(denied.exception.code, 404)
                with self.assertRaises(HTTPError) as denied_review:
                    request(route + "/review", body, token=other)
                self.assertEqual(denied_review.exception.code, 404)

    def test_unverified_rows_headings_blanks_and_ambiguity(self):
        cases = [
            (harvest_fixture(), "2030", "Grade A", "requested row"),
            (harvest_fixture(), "2023", "Grade C", "requested row"),
            (harvest_fixture(blank=True), "2023", "Grade B", "requested row"),
            (harvest_fixture(duplicate=True), "2023", "Grade A", "more than one"),
        ]
        for raw, year, column, reason in cases:
            with self.subTest(year=year, column=column, reason=reason):
                source = ingest_pdf(raw, "orchard.pdf")
                result = review_document(source, "question",
                                         f"In table C-2, give row {year} and column {column}?")
                self.assertEqual(result["status"], "insufficient_evidence")
                self.assertNotIn("answer", result)
                self.assertIn(reason, result["message"])


    def test_single_row_with_explicit_headers_can_be_verified(self):
        raw = make_positioned_pdf([
            [(48, "Table D-4. Orchard allotment")],
            [(48, "Units: kilograms")],
            [(48, "Year"), (218, "Grade A"), (378, "Grade B")],
            [(48, "2023"), (224, "17"), (382, "43")],
        ])
        document = ingest_pdf(raw, "orchard.pdf")
        result = review_document(document, "question", "In Table D-4, give row 2023 and column Grade B?")
        self.assertEqual(result["table_cell"]["value"], "43")

