import unittest

from backend.app.extraction import extract_findings, extract_resume
from backend.app.ingestion.document import ingest_pdf
from pdf_fixture import make_pdf


class TestExtraction(unittest.TestCase):
    def test_findings_preserve_metrics_and_page(self):
        document = ingest_pdf(make_pdf("This report describes the pilot.", 
            "Findings\n- Cycle time fell by 14 percent.\n- Two cases needed manual review."
        ), "report.pdf")
        result = extract_findings(document)
        self.assertEqual(len(result["findings"]), 2)
        self.assertEqual(result["findings"][0].page, 2)
        self.assertIn("14 percent", result["findings"][0].excerpt)

    def test_resume_values_missing_fields_and_suggestions(self):
        document = ingest_pdf(make_pdf(
            "Avery Example\navery@example.test\nSkills: Python, SQL\n"
            "Experience\nBuilt a Python tool in 2020-2024.\nEducation\nExample University"
        ), "resume.pdf")
        result = extract_resume(document)
        fields = result["fields"]
        self.assertEqual(fields["name"]["values"][0]["value"], "Avery Example")
        self.assertEqual(fields["email"]["values"][0]["value"], "avery@example.test")
        self.assertEqual(fields["phone"], {"status": "missing", "values": []})
        self.assertEqual([entry["value"] for entry in fields["skills"]["values"]], ["Python", "SQL"])
        self.assertEqual(len(fields["experience"]["values"]), 1)
        self.assertEqual(fields["experience"]["values"][0]["citation"].page, 1)
        self.assertEqual(len(result["suggestions"]), 1)

    def test_labeled_name_and_phone(self):
        document = ingest_pdf(make_pdf("Name: Riley Example\nPhone: +1 (202) 555-0134"), "resume.pdf")
        fields = extract_resume(document)["fields"]
        self.assertEqual(fields["phone"]["values"][0]["value"], "+1 (202) 555-0134")
        self.assertEqual(fields["name"]["values"][0]["value"], "Riley Example")


    def test_wrapped_highlight_keeps_qualifying_sentence_on_correct_page(self):
        document = ingest_pdf(make_pdf("Report overview.",
            "Highlights\n- Processing fell by up to\n14 percent during the pilot.\n"
            "This applies only if all reviews were completed.\n"
            "METHODS\nData were gathered from status logs."
        ), "report.pdf")
        findings = extract_findings(document)["findings"]
        self.assertEqual(len(findings), 1)
        self.assertEqual(findings[0].page, 2)
        self.assertIn("up to 14 percent", findings[0].excerpt)
        self.assertIn("only if all reviews were completed", findings[0].excerpt)


    def test_numeric_highlight_remains_a_supported_finding(self):
        sentence = ("Real median household income was $80,610 in 2023, a 4.0 percent increase from "
                    "the 2022 estimate of $77,540 (Figure 1 and Table A-1).")
        document = ingest_pdf(make_pdf("Highlights\n- " + sentence), "report.pdf")
        findings = extract_findings(document)["findings"]
        self.assertEqual(len(findings), 1)
        self.assertIn(sentence, findings[0].excerpt)

