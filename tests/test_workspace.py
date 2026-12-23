import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from urllib.error import HTTPError
from urllib.parse import quote

from backend.app.ingestion.document import ingest_pdf
from backend.app.server import create_app
from backend.app.store import DocumentStore
from evaluation.representative import reviewer
from tests.pdf_fixture import make_pdf, make_positioned_pdf
from tests.test_tables import harvest_fixture


def lab_report():
    return make_positioned_pdf([
        [(48, "Blood test report")],
        [(48, "Test Name"), (218, "Result"), (300, "Unit"), (380, "Reference Range"), (510, "Method")],
        [(48, "Hemoglobin"), (218, "13.4"), (300, "g/dL"), (380, "12 - 16"), (510, "Optical")],
        [(48, "Antibody screen"), (218, "Negative"), (380, "Negative"), (510, "Screen")],
    ])


class TestWorkspace(unittest.TestCase):
    def setUp(self):
        self.database = Path(self.enterContext(TemporaryDirectory())) / "review.sqlite3"
        self.calls = []

        def provider(topic):
            self.calls.append(topic)
            return [{"title": topic, "provider": "English Wikipedia", "description": "Public background.",
                     "url": "https://en.wikipedia.org/wiki/" + quote(topic, safe="")}]

        app = create_app(self.database, external_provider=provider,
                         external_topics={"photosynthesis": "Photosynthesis", "why is the sky blue": "Rayleigh scattering"})
        self.request = self.enterContext(reviewer(self.database, app=app))

    def upload(self, raw):
        upload = self.request("/api/documents", raw, "application/pdf", "workspace.pdf")
        return "/api/documents/" + upload["id"]

    def review(self, route, query="", task="question", token=None, **options):
        data = json.dumps(dict(task=task, query=query, **options)).encode()
        return self.request(route + "/review", data, **({"token": token} if token else {}))

    def cite(self, route, citation, token=None):
        path = route + "/citations/" + quote(citation["passage_id"], safe="")
        source = self.request(path, **({"token": token} if token else {}))
        self.assertEqual(source["page"], citation["page"])
        self.assertIn(" ".join(citation["excerpt"].split()), " ".join(source["excerpt"].split()))
        return path

    def test_primary_task_routes_search_summary_and_explanation(self):
        route = self.upload(make_pdf(
            "Renewal begins today. Renewal renewal renewal renewal.\nThe archive is closed because the power is off.",
            "The renewal can be canceled in writing.", None))
        found = self.review(route, 'How many times does "renewal" appear in this PDF?')
        self.assertEqual(found["occurrences"], 6)
        self.assertEqual(found["match_pages"], [{"page": 1, "count": 5}, {"page": 2, "count": 1}])
        self.assertEqual(len(found["citations"]), 4)
        self.assertEqual(found["unavailable_pages"], [3])
        for citation in found["citations"]:
            self.cite(route, citation)
        self.assertEqual(self.review(route, 'Find the word "renewal" on page 2')["occurrences"], 1)
        self.assertEqual(self.review(route, "renewal", task="literal")["occurrences"], 6)
        self.assertTrue(self.review(route, "Give me a short summary.")["summary_items"])
        reason = self.review(route, "Why is the archive closed?")
        self.assertEqual(reason["answer_method"], "explicit_explanation")
        self.cite(route, reason["citations"][0])
        self.assertNotIn("answer", self.review(route, "Why is the archive open?"))

    def test_external_lookup_only_sends_the_configured_public_title(self):
        route = self.upload(make_pdf("Private field: Casey-927. The document mentions photosynthesis."))
        self.assertNotIn("web_context", self.review(route, "What is photosynthesis?"))
        self.assertEqual(self.review(route, "What is Casey-927?", external=True)["web_context"]["status"],
                         "unsupported_topic")
        self.assertEqual(self.calls, [])
        response = self.review(route, "Why is the sky blue?", external=True)
        self.assertNotIn("answer", response)
        self.assertEqual(response["web_context"]["sources"][0]["title"], "Rayleigh scattering")
        self.assertEqual(self.calls, ["Rayleigh scattering"])
        direct = self.upload(make_pdf("The capital of France is Paris."))
        answer = self.review(direct, "What is the capital of France?", external=True)
        self.assertEqual(answer["status"], "supported_answer")
        self.assertIn("Paris", answer["answer"])
        self.assertNotIn("web_context", answer)
        self.cite(direct, answer["citations"][0])
        defined = self.upload(make_pdf("Photosynthesis means making food using energy from light."))
        evidence = self.review(defined, "What is photosynthesis?", external=True)
        self.assertEqual(evidence["status"], "supported_answer")
        self.cite(defined, evidence["citations"][0])
        self.assertNotIn("web_context", evidence)
        self.assertEqual(self.calls, ["Rayleigh scattering"])

    def test_resume_blood_and_general_extraction_with_page_citations(self):
        resume = self.upload(make_pdf("Name: Taylor Example\nSkills: Python, SQL\nEducation\nBSc Applied Science\n"
                                      "Experience\nAnalyst at Example Co"))
        fields = self.review(resume, task="extract")
        self.assertEqual(fields["extraction_type"], "resume")
        self.assertEqual(fields["fields"]["education"]["values"][0]["value"], "BSc Applied Science")
        only = self.review(resume, "What skills are listed?")
        self.assertEqual(set(only["fields"]), {"skills"})
        self.cite(resume, only["fields"]["skills"]["values"][0]["citation"])

        blood = self.upload(lab_report())
        results = self.review(blood, "Extract the test results")
        self.assertEqual(results["extraction_type"], "blood")
        self.assertEqual(results["unavailable_pages"], [1])
        entries = results["sections"][0]["entries"]
        self.assertEqual([(entry["label"], entry["value"], entry["unit"], entry["reference_ranges"]) for entry in entries],
                         [("Hemoglobin", "13.4", "g/dL", ["12 - 16"]),
                          ("Antibody screen", "Negative", "", ["Negative"])])
        for entry in entries:
            self.cite(blood, entry["citation"])

        general = self.upload(make_pdf("Invoice number: P-46\nIssued: 14 Sep 2025\nTotal: $460.25\n"
                                       "The report found that every item in the inventory was delivered."))
        result = self.review(general, task="extract", document_type="general")
        sections = {section["title"]: section["entries"] for section in result["sections"]}
        self.assertIn("P-46", [entry["value"] for entry in sections["Labeled fields"]])
        self.assertEqual(sections["Printed dates"][0]["value"], "14 Sep 2025")
        self.assertEqual(sections["Printed amounts"][0]["value"], "$460.25")
        self.assertTrue(sections["Findings"])
        for entries in sections.values():
            self.cite(general, entries[0]["citation"])
        table = self.upload(harvest_fixture())
        cells = self.review(table, "Extract tables")["sections"][0]["entries"]
        row = next(entry for entry in cells if entry["label"] == "2023 / Grade A")
        self.assertEqual(row["value"], "123")
        self.cite(table, row["citation"])
        self.cite(table, row["notes"][0]["citation"])

    def test_stored_pdf_uses_current_extraction_and_owner_checks(self):
        store = DocumentStore(self.database)
        owner = store.create_user("stored-owner")
        document = ingest_pdf(lab_report(), "previous-upload.pdf")
        store.add("stored-owner", document)
        route = "/api/documents/" + document.id
        result = self.review(route, task="extract", token=owner)
        path = self.cite(route, result["sections"][0]["entries"][0]["citation"], token=owner)
        for endpoint in (path, route):
            with self.assertRaises(HTTPError) as denied:
                self.request(endpoint)
            self.assertEqual(denied.exception.code, 404)
        self.assertEqual(store.get("stored-owner", document.id)[1], document.original)
