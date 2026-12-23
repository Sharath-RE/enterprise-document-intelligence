from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from urllib.error import HTTPError
from urllib.parse import quote

from pypdf import PdfReader, PdfWriter

from backend.app.store import DocumentStore
from evaluation.representative import reviewer
from tests.pdf_fixture import make_pdf, make_positioned_pdf


def report_fixture():
    cover = [
        [(45, "Name"), (140, ":"), (165, "Jordan Example(42Y/F)"), (340, "Case ID:"), (440, "QA-162")],
        [(45, "Date"), (140, ":"), (165, "14 Sep, 2025"), (340, "Collected on:"), (440, "13 Sep 2025")],
        [(45, "Report Status"), (140, ":"), (165, "Complete")],
        [(45, "Reference number:"), (165, "R-0042")],
    ]
    header = [(45, "Parameter"), (230, "Method"), (340, "Observed value"), (467, "Units")]
    panel = [
        header,
        [(45, "Calibration signal (CS-2)"), (230, "Optical"), (340, "84.2"), (467, "mV")],
        [(45, "Reference interval:")],
        [(45, "Indoor: 75 - 95"), (230, "mV")],
        [(45, "Outdoor: 70 - 100"), (230, "mV")],
        [(45, "Control signal"), (230, "Optical"), (340, "26.5"), (467, "mV")],
        [(45, "Response time"), (230, "Direct"), (340, "5"), (467, "seconds")],
    ]
    another_panel = [
        [*header, (533, "Range")],
        [(45, "Calibration signal (CS-2)"), (230, "Optical"), (340, "98.1"), (467, "mV")],
        [(45, "Auxiliary signal"), (230, "Optical"), (340, "21"), (467, "mV")],
        [(45, "Control signal (CS-8)"), (230, "Direct"), (340, "91"), (467, "mV")],
    ]
    reference_only = [
        [(45, "Parameter"), (230, "Method"), (340, "Reference value"), (467, "Units")],
        [(45, "Reference probe (ZZ-1)"), (230, "Optical"), (340, "710"), (467, "mV")],
        [(45, "Reporting conditions"), (230, "The documentation describes values of 700 mV for demonstration.")],
        [(45, "Name:"), (165, "Equipment vendor"), (340, "Date:"), (440, "1 Apr 2024")],
    ]
    writer = PdfWriter()
    for rows in (cover, panel, another_panel, reference_only):
        writer.add_page(PdfReader(BytesIO(make_positioned_pdf(rows))).pages[1])
    writer.add_page(PdfReader(BytesIO(make_pdf(None))).pages[0])
    output = BytesIO()
    writer.write(output)
    return output.getvalue()


class TestStructuredReports(unittest.TestCase):
    def setUp(self):
        temporary = self.enterContext(TemporaryDirectory())
        database = Path(temporary) / "review.sqlite3"
        self.http = self.enterContext(reviewer(database))
        self.other = DocumentStore(database).create_user("other-owner")
        uploaded = self.http("/api/documents", report_fixture(), "application/pdf", "synthetic.pdf")
        self.route = "/api/documents/" + uploaded["id"]

    def ask(self, query, **options):
        return self.http(self.route + "/review", json.dumps(dict(task="question", query=query, **options)).encode())

    def check_citation(self, cite, page):
        path = self.route + "/citations/" + quote(cite["passage_id"], safe="")
        source = self.http(path)
        self.assertEqual(page, cite["page"])
        self.assertEqual(page, source["page"])
        self.assertIn(" ".join(cite["excerpt"].split()), " ".join(source["excerpt"].split()))
        return path

    def test_labeled_fields_use_their_own_value_and_page(self):
        for question, value in (
            ("What's the patient's name on page 1?", "Jordan Example"),
            ("On physical page 1, what is the report date?", "14 Sep 2025"),
            ("What is the case ID?", "QA-162"),
            ("What is the reference number?", "R-0042"),
            ("Report status?", "Complete"),
        ):
            with self.subTest(question=question):
                answer = self.ask(question)
                self.assertEqual("supported_answer", answer["status"])
                self.assertEqual(value, answer["answer"])
                self.check_citation(answer["citations"][0], 1)
        for question in ("What is the passport number?", "What is the case ID on page 4?",
                         "What is the patient name on page 4?", "What is the report date on page 4?",
                         "What is the case ID on page 5?", "What is the case ID on page 9?"):
            answer = self.ask(question)
            self.assertEqual("insufficient_evidence", answer["status"])
            self.assertEqual([], answer["citations"])

    def test_result_keeps_reference_ranges_and_owner_scope(self):
        answer = self.ask("What is the CS-2 value on physical page 2?")
        self.assertEqual("84.2 mV", answer["answer"])
        self.assertEqual("recorded_result", answer["answer_method"])
        self.assertEqual("Calibration signal (CS-2)", answer["table_cell"]["row_label"])
        self.assertEqual(2, len(answer["table_cell"]["reference_ranges"]))
        self.assertIn("75 - 95", answer["citations"][0]["excerpt"])
        path = self.check_citation(answer["citations"][0], 2)
        followup = self.ask("Where does it say that?", previous_turn=answer["turn_id"])
        self.assertEqual(answer["citations"], followup["citations"])
        with self.assertRaises(HTTPError) as denied:
            self.http(path, token=self.other)
        self.assertEqual(404, denied.exception.code)

        other_result = self.ask("What is the result for CS-2 on page 3?")
        self.assertEqual("98.1 mV", other_result["answer"])
        self.check_citation(other_result["citations"][0], 3)
        for query in ("What is the CS-2 value?", "What is the CS-2 value on page 4?",
                      "What is the test result for ZZ-1 on page 4?"):
            ambiguous = self.ask(query)
            self.assertNotIn("answer", ambiguous)

    def test_summary_prefers_results_over_reporting_prose(self):
        concise = self.ask("Summarize this report in five points.")
        detailed = self.ask("Give me a detailed summary.")
        self.assertEqual(5, len(concise["summary_items"]))
        self.assertEqual(6, len(detailed["summary_items"]))
        self.assertEqual([5], detailed["unavailable_pages"])
        for item in concise["summary_items"]:
            self.assertIn(item, detailed["summary_items"])
        for item in detailed["summary_items"]:
            self.assertNotIn("700", item["text"])
            self.assertNotIn("710", item["text"])
            cite = item["citations"][0]
            self.assertIn(cite["page"], (2, 3))
            self.check_citation(cite, cite["page"])
