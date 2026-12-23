import json
import sqlite3
import unittest
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from wsgiref.util import setup_testing_defaults

from backend.app.external import LookupUnavailable
from backend.app.server import create_app, response
from backend.app.store import DocumentStore
from pdf_fixture import make_pdf


class TestResponseHeaders(unittest.TestCase):
    def test_browser_security_headers_keep_pdf_preview_and_block_embedded_content(self):
        headers = {}

        def start(status, values):
            headers.update(values)

        response(start, 200, {"status": "ok"})
        self.assertEqual(headers["X-Content-Type-Options"], "nosniff")
        self.assertEqual(headers["Referrer-Policy"], "no-referrer")
        self.assertEqual(headers["Cross-Origin-Resource-Policy"], "same-origin")
        policy = headers["Content-Security-Policy"]
        self.assertIn("object-src 'none'", policy)
        self.assertIn("frame-src blob:", policy)
        self.assertIn("form-action 'self'", policy)


class TestAPI(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.database = Path(directory.name) / "test.sqlite3"
        self.app = create_app(self.database)
        store = DocumentStore(self.database)
        self.alice = store.create_user("alice")
        self.bob = store.create_user("bob")

    def request(self, path, method="GET", body=b"", content_type="", filename="", token=None):
        environ = {}
        setup_testing_defaults(environ)
        environ.update({
            "PATH_INFO": path, "REQUEST_METHOD": method,
            "CONTENT_TYPE": content_type, "CONTENT_LENGTH": str(len(body)),
            "HTTP_X_FILENAME": filename, "wsgi.input": BytesIO(body),
        })
        access_token = self.alice if token is None else token
        if access_token:
            environ["HTTP_AUTHORIZATION"] = "Bearer " + access_token
        response = {}

        def start(status, headers):
            response["status"] = int(status.split()[0])
            response["headers"] = dict(headers)

        data = b"".join(self.app(environ, start))
        if response["headers"]["Content-Type"] == "application/json":
            data = json.loads(data)
        return response["status"], data

    def test_upload_list_review_preview_download_and_reopen(self):
        original = make_pdf(None, "The retention period is 18 days.")
        status, uploaded = self.request("/api/documents", "POST", original, "application/pdf", "rules.pdf")
        self.assertEqual(status, 201)
        self.assertEqual(uploaded["unavailable_pages"], [1])
        self.app = create_app(self.database)
        self.assertEqual(self.request("/api/documents")[1][0]["filename"], "rules.pdf")
        path = "/api/documents/" + uploaded["id"]
        status, result = self.request(path + "/review", "POST", b'{"task":"summary","count":1}', "application/json")
        self.assertEqual(status, 200)
        citation = result["points"][0]
        self.assertEqual(self.request(path + "/citations/" + citation["passage_id"])[1], citation)
        self.assertEqual(self.request(path + "/pages/2")[1]["text"], citation["excerpt"])
        self.assertEqual(self.request(path + "/download"), (200, original))

    def test_invalid_upload_and_health(self):
        self.assertEqual(self.request("/health"), (200, {"status": "ok"}))
        self.assertEqual(self.request("/ready"), (200, {"status": "ready"}))
        self.assertEqual(self.request("/")[0], 200)
        self.assertEqual(self.request("/api/documents", "POST", b"invalid", "application/pdf")[0], 422)


    def test_cross_user_denial_and_same_content_isolation(self):
        original = make_pdf("The approved budget was fifteen dollars.")
        _, uploaded = self.request("/api/documents", "POST", original, "application/pdf", "alice.pdf")
        path = "/api/documents/" + uploaded["id"]
        _, result = self.request(path + "/review", "POST", b'{"task":"summary"}', "application/json")
        citation_path = path + "/citations/" + result["points"][0]["passage_id"]
        self.assertEqual(self.request("/api/documents", token="")[0], 401)
        self.assertEqual(self.request("/api/documents", token="invalid")[0], 401)
        self.assertEqual(self.request("/api/documents", token=self.bob), (200, []))
        for route in (path, path + "/pages/1", path + "/download", citation_path):
            with self.subTest(route=route):
                self.assertEqual(self.request(route, token=self.bob)[0], 404)
                self.assertEqual(self.request(route, token="")[0], 401)
        self.assertEqual(
            self.request(path + "/review", "POST", b'{"task":"summary"}',
                         "application/json", token=self.bob)[0], 404,
        )
        self.assertEqual(self.request("/api/documents", "POST", original,
                                      "application/pdf", token="")[0], 401)
        self.assertEqual(self.request("/api/documents", "POST", original,
                                      "application/pdf", "bob.pdf", token=self.bob)[0], 201)
        self.assertEqual(self.request(path, token=self.alice)[1]["filename"], "alice.pdf")
        self.assertEqual(self.request(path, token=self.bob)[1]["filename"], "bob.pdf")

    def test_legacy_documents_require_explicit_assignment(self):
        path = self.database.with_name("legacy.sqlite3")
        original = make_pdf("Legacy material.")
        with sqlite3.connect(path) as connection:
            connection.execute("CREATE TABLE documents (document_id TEXT PRIMARY KEY, filename TEXT, original BLOB)")
            connection.execute("INSERT INTO documents VALUES (?, ?, ?)", ("legacy", "old.pdf", original))
        connection.close()
        store = DocumentStore(path)
        store.create_user("alice")
        self.assertEqual(store.list("alice"), [])
        self.assertEqual(store.claim_legacy("alice"), 1)
        self.assertEqual(store.get("alice", "legacy"), ("old.pdf", original))
        self.assertEqual(store.claim_legacy("alice"), 0)


    def test_external_context_is_opt_in_and_only_sends_mapped_public_topic(self):
        sent = []

        def provider(topic):
            sent.append(topic)
            return [{"title": topic, "url": "https://en.wikipedia.org/wiki/Okapi_BM25"}]

        self.app = create_app(self.database, provider)
        original = make_pdf("Avery Example lists BM25. av@example.test")
        _, uploaded = self.request("/api/documents", "POST", original, "application/pdf")
        path = "/api/documents/" + uploaded["id"] + "/review"

        def review(task, query, opt_in=False):
            body = json.dumps({"task": task, "query": query, "external": opt_in}).encode()
            return self.request(path, "POST", body, "application/json")[1]

        self.assertNotIn("web_context", review("literal", "BM25", True))
        self.assertNotIn("web_context", review("definition", "BM25"))
        self.assertEqual(review("definition", "Avery Example", True)["web_context"]["status"], "unsupported_topic")
        self.assertEqual(sent, [])
        result = review("definition", "BM25", True)
        self.assertEqual(sent, ["Okapi BM25"])
        self.assertEqual(result["status"], "insufficient_evidence")
        self.assertEqual(result["citations"][0]["document_id"], uploaded["id"])
        self.assertEqual(result["web_context"]["status"], "found")

        def unavailable(topic):
            raise LookupUnavailable

        self.app = create_app(self.database, unavailable)
        self.assertEqual(review("definition", "BM25", True)["web_context"]["status"], "unavailable")

        self.app = create_app(self.database)
        self.assertEqual(review("definition", "BM25", True)["web_context"]["status"], "unavailable")


    def test_configured_hybrid_keeps_document_boundary(self):
        from unittest.mock import patch

        from backend.app.server import configured_app
        from training.retrieval_pilot import FIXTURE, fit, save_json, tune

        fixture = json.loads(FIXTURE.read_text(encoding="utf-8"))
        model = fit(fixture["train"])
        tune(model, fixture["validation"])
        checkpoint = self.database.with_name("semantic.json")
        save_json(checkpoint, model)
        with patch.dict("os.environ", {"REVIEWER_SEMANTIC_CHECKPOINT": str(checkpoint)}):
            self.app = configured_app(self.database)
        passage = "A dryer removes moisture so condensation cannot damage the displayed clay models."
        _, uploaded = self.request("/api/documents", "POST", make_pdf(None, passage),
                                   "application/pdf")
        path = "/api/documents/" + uploaded["id"]
        body = b'{"task":"question","query":"How does the gallery handle damp air and humidity?"}'
        status, result = self.request(path + "/review", "POST", body, "application/json")
        self.assertEqual(status, 200)
        self.assertEqual(result["retrieval"], "experimental_hybrid")
        self.assertEqual(result["status"], "candidate_evidence")
        citation = result["citations"][0]
        self.assertEqual((citation["excerpt"], citation["page"]), (passage, 2))
        self.assertEqual(citation["document_id"], uploaded["id"])
        self.assertEqual(self.request(path + "/review", "POST", body, "application/json", token=self.bob)[0], 404)
        self.assertEqual(self.request(path + "/citations/" + citation["passage_id"], token=self.bob)[0], 404)

