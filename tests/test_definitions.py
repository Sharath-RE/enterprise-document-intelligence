import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.error import HTTPError
from urllib.parse import quote

from backend.app.ingestion.document import ingest_pdf
from backend.app.review import resolve_citation, review_document
from backend.app.store import DocumentStore
from evaluation.representative import reviewer
from pdf_fixture import make_pdf


def ask(request, route, query, *, external=False, token=None):
    body = json.dumps(dict(task="question", query=query, external=external)).encode()
    options = {"token": token} if token else {}
    return request(route + "/review", body, **options)


class TestDocumentDefinitions(unittest.TestCase):
    def test_wrapped_definitions_keep_distinct_contexts_and_qualifiers(self):
        document = ingest_pdf(make_pdf(
            "Field handbook:\nService\nwindow. The service window is a planned interval\n"
            "for work only if the operator approves it. It may exclude public holidays.",
            "Recovery handbook:\nIn a recovery exercise, service window means the period\n"
            "during which restoration must finish unless the controller grants more time.",
        ), "guide.pdf")
        result = review_document(document, "question", 'What does "service window" mean here?')
        self.assertEqual(result["definition_status"], "defined")
        self.assertEqual(result["searched_pages"], [1, 2])
        self.assertEqual([entry["context"] for entry in result["definitions"]],
                         ["Field handbook", "In a recovery exercise"])
        self.assertEqual([citation.page for citation in result["citations"]], [1, 2])
        self.assertIn("only if the operator approves it. It may exclude", result["answer"])
        self.assertIn("unless the controller grants more time", result["answer"])
        for citation in result["citations"]:
            self.assertIn(citation.excerpt, resolve_citation(document, citation.passage_id).excerpt)

    def test_glossary_label_and_anchored_definition_across_lines(self):
        document = ingest_pdf(make_pdf(
            "Glossary:\nPressure limit:\nThe maximum pressure permitted by the supervisor.",
            "Operating notes:\nA heat threshold\nis defined as the maximum tolerated heat.",
        ), "reference.pdf")
        for term, page in (("pressure limit", 1), ("heat threshold", 2)):
            with self.subTest(term=term):
                response = review_document(document, "definition", term)
                self.assertEqual(response["status"], "found")
                self.assertEqual(response["citations"][0].page, page)

    def test_questions_and_related_sentences_are_only_mentions(self):
        document = ingest_pdf(make_pdf(
            "Training exercise: What does hybrid search mean here?",
            "Hybrid search. Search scores are a concern for this system.",
            "The team tested hybrid search on archived examples.",
        ), "questions.pdf")
        result = review_document(document, "question", "What does hybrid search mean here?")
        self.assertEqual(result["definition_status"], "mentioned")
        self.assertNotIn("answer", result)
        self.assertEqual([citation.page for citation in result["citations"]], [1, 2, 3])
        self.assertIn("Training exercise", result["citations"][0].excerpt)

    def test_absence_is_limited_to_readable_pages(self):
        document = ingest_pdf(make_pdf(None, "The page discusses only calibration."), "partial.pdf")
        result = review_document(document, "question", "What does sensor offset mean here?")
        self.assertEqual(result["definition_status"], "absent")
        self.assertEqual(result["searched_pages"], [2])
        self.assertEqual(result["unavailable_pages"], [1])
        self.assertIn("Searched 1 readable page", result["message"])
        blank = ingest_pdf(make_pdf(None), "blank.pdf")
        result = review_document(blank, "question", "What does sensor offset mean here?")
        self.assertEqual(result["definition_status"], "unreadable")
        self.assertEqual(result["searched_pages"], [])
        self.assertEqual(result["unavailable_pages"], [1])

    def test_signed_in_lookup_is_opt_in_and_definition_citation_is_private(self):
        calls = []

        def provider(topic):
            calls.append(topic)
            return [{"title": topic, "provider": "English Wikipedia",
                     "url": "https://en.wikipedia.org/wiki/Information_retrieval"}]

        with TemporaryDirectory() as temp:
            database = Path(temp) / "review.sqlite3"
            with reviewer(database, external_provider=provider) as request:
                mention = request("/api/documents", make_pdf("Compare hybrid search with keyword search."),
                                  "application/pdf", "questions.pdf")
                route = "/api/documents/" + mention["id"]
                query = "What does hybrid search mean here?"
                result = ask(request, route, query)
                self.assertNotIn("web_context", result)
                self.assertEqual(calls, [])
                result = ask(request, route, query, external=True)
                self.assertEqual(result["definition_status"], "mentioned")
                self.assertNotIn("answer", result)
                self.assertEqual(calls, ["Information retrieval"])
                self.assertEqual(result["web_context"]["sources"][0]["provider"], "English Wikipedia")
                definition = request("/api/documents", make_pdf("Hybrid search means a combination of methods."),
                                     "application/pdf", "guide.pdf")
                private = "/api/documents/" + definition["id"]
                answer = ask(request, private, query, external=True)
                self.assertEqual(answer["definition_status"], "defined")
                self.assertNotIn("web_context", answer)
                self.assertEqual(calls, ["Information retrieval"])
                citation = answer["citations"][0]
                target = private + "/citations/" + quote(citation["passage_id"], safe="")
                self.assertIn(citation["excerpt"], request(target)["excerpt"])
                other = DocumentStore(database).create_user("different-owner")
                with self.assertRaises(HTTPError) as denied:
                    request(target, token=other)
                self.assertEqual(denied.exception.code, 404)

