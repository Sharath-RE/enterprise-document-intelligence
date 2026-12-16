import json
import unittest
from http.client import HTTPConnection
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
from urllib.parse import quote
from wsgiref.simple_server import make_server

from pypdf import PdfWriter

from backend.app.server import QuietHandler, create_app
from backend.app.store import DocumentStore
from pdf_fixture import make_image_pdf, make_pdf


class TestLoopbackWorkflow(unittest.TestCase):
    def test_private_document_workflow_over_http(self):
        with TemporaryDirectory() as directory:
            database = Path(directory) / "test.sqlite3"
            store = DocumentStore(database)
            owner = store.create_user("owner")
            other = store.create_user("other")
            app = create_app(database)
            with make_server("127.0.0.1", 0, app, handler_class=QuietHandler) as server:
                thread = Thread(target=server.serve_forever, daemon=True)
                thread.start()
                try:
                    with self.subTest("end-to-end workflow"):
                        self.verify_workflow(server.server_port, owner, other)
                finally:
                    server.shutdown()
                    thread.join(timeout=5)

    def verify_workflow(self, port, owner, other):
        original = make_pdf(None, "Findings\n- The retention period is 18 days.")

        def request(path, method="GET", body=None, token=owner, headers=None):
            headers = dict(headers or {})
            headers["Authorization"] = "Bearer " + token
            connection = HTTPConnection("127.0.0.1", port, timeout=5)
            try:
                connection.request(method, path, body, headers)
                response = connection.getresponse()
                data = response.read()
                if response.getheader("Content-Type") == "application/json":
                    data = json.loads(data)
                return response.status, data
            finally:
                connection.close()

        self.assertEqual(request("/health"), (200, {"status": "ok"}))
        self.assertEqual(request("/ready"), (200, {"status": "ready"}))
        self.assertIn(b"Document Reviewer", request("/")[1])
        status, uploaded = request("/api/documents", "POST", original, headers={
            "Content-Type": "application/pdf", "X-Filename": quote("retention rules.pdf"),
        })
        self.assertEqual(status, 201)
        self.assertEqual(uploaded["unavailable_pages"], [1])
        self.assertEqual(request("/api/documents")[1][0]["filename"], "retention rules.pdf")
        self.assertEqual(request("/api/documents", token=other), (200, []))

        path = "/api/documents/" + uploaded["id"]
        for task, key in (("literal", "citations"), ("question", "citations"),
                          ("summary", "points"), ("findings", "findings")):
            with self.subTest(task=task):
                status, result = request(path + "/review", "POST", json.dumps({
                    "task": task, "query": "retention period", "count": 1,
                }), headers={"Content-Type": "application/json"})
                self.assertEqual(status, 200)
                citation = result[key][0]
                self.assertEqual(citation["page"], 2)
                target = path + "/citations/" + quote(citation["passage_id"], safe="")
                self.assertEqual(request(target)[1]["document_id"], uploaded["id"])
                self.assertEqual(request(target, token=other)[0], 404)
        self.assertEqual(request(path + "/download"), (200, original))
        self.assertEqual(request(path + "/download", token=other)[0], 404)


        def upload(filename, *pages):
            status, document = request("/api/documents", "POST", make_pdf(*pages), headers={
                "Content-Type": "application/pdf", "X-Filename": quote(filename),
            })
            self.assertEqual(status, 201)
            return "/api/documents/" + document["id"]

        def review(target, task, **params):
            status, result = request(target + "/review", "POST",
                                     json.dumps(dict(task=task, **params)),
                                     headers={"Content-Type": "application/json"})
            self.assertEqual(status, 200)
            return result

        late_rule = "The final exception allows emergency approval by one officer."
        policy = upload("long-policy.pdf", *(["The ordinary rule requires two signatures."] * 19), late_rule)
        resume = upload("synthetic-resume.pdf", "Name: Casey Example\ncasey@example.test\n"
                        "Skills: Python, SQL\nExperience\nBuilt a local catalog.")
        self.assertEqual(len(request("/api/documents")[1]), 3)
        self.assertEqual(request(policy)[1]["filename"], "long-policy.pdf")
        points = review(policy, "summary", count=5)["points"]
        self.assertIn((20, late_rule), [(point["page"], point["excerpt"]) for point in points])
        fields = review(resume, "resume")["fields"]
        self.assertEqual(fields["email"]["values"][0]["value"], "casey@example.test")
        self.assertEqual(fields["phone"]["status"], "missing")
        self.assertEqual(fields["experience"]["values"][0]["citation"]["page"], 1)
        missing = review(path, "question", query="What is the legal retention salary?")
        self.assertEqual(missing["status"], "insufficient_evidence")
        self.assertEqual(missing["retrieval"], "bm25")

        sentence = "Return the packed case to the IT service desk."
        checklist = upload("checklist.pdf", sentence)
        result = review(checklist, "sentence", query=sentence)
        self.assertEqual(result["explanations"][0]["text"], "Take the packed case back to the IT service desk.")
        self.assertEqual(result["explanations"][0]["citation"]["excerpt"], sentence)


        writer = PdfWriter()
        writer.append(BytesIO(make_image_pdf()))
        writer.append(BytesIO(make_pdf(
            "Pack the laptop and its charger in the carry case.\n"
            "Return the packed case to the IT service desk."
        )))
        stream = BytesIO()
        writer.write(stream)
        status, scanned = request("/api/documents", "POST", stream.getvalue(), headers={
            "Content-Type": "application/pdf", "X-Filename": "mixed-checklist.pdf",
        })
        self.assertEqual((status, scanned["unavailable_pages"]), (201, [1]))
        mixed = "/api/documents/" + scanned["id"]
        self.assertEqual(request(mixed + "/pages/1")[1], {"number": 1, "text": "", "status": "no_text"})
        found = review(mixed, "literal", query="IT service desk")
        self.assertEqual([item["page"] for item in found["citations"]], [2])
        self.assertEqual(found["unavailable_pages"], [1])
        absent = review(mixed, "literal", query="return deadline")
        self.assertEqual(absent["status"], "insufficient_evidence")
        self.assertIn("extractable text", absent["message"])
        self.assertEqual(absent["unavailable_pages"], [1])
        location = review(mixed, "question", query="Where should I take the laptop when I'm done with it?")
        self.assertEqual(location["status"], "supported_answer")
        self.assertEqual(location["citations"][0]["page"], 2)
        self.assertEqual(location["unavailable_pages"], [1])
        target = mixed + "/citations/" + quote(location["citations"][0]["passage_id"], safe="")
        self.assertEqual(request(target, token=other)[0], 404)
        deadline = review(mixed, "question", query="When is the laptop return due?")
        self.assertEqual(deadline["status"], "insufficient_evidence")
        self.assertNotIn("answer", deadline)
        self.assertIn("readable text", deadline["message"])
        self.assertEqual(deadline["unavailable_pages"], [1])


        rule = "Safety coordinators must submit each incident form within 30 days."
        exception = "Exception: Safety coordinators may submit later only if a director approves."
        policy_pages = [
            "Reception staff log all applications before noon.",
            "Managers record outstanding approvals in the ledger.",
            "Operators check protective tools before each shift.",
            rule,
            exception,
            "Regional officers review invoices each Friday.",
            "Finance staff post audited accounts in October.",
            "Facilities staff replace damaged locks promptly.",
            "The archivist assigns a unique identifier to each file.",
            "Training staff schedule an annual briefing.",
            "The team issues new permits every morning.",
            "Public records are released through the portal.",
            None,
        ]
        long_policy = upload("summary-procedure.pdf", *policy_pages)
        concise = review(long_policy, "question", query="Summarise this in five simple points")
        detailed = review(long_policy, "question", query="Give me a detailed summary")
        self.assertEqual((concise["summary_mode"], detailed["summary_mode"]), ("concise", "detailed"))
        self.assertEqual((len(concise["summary_items"]), len(detailed["summary_items"])), (5, 10))
        self.assertEqual(concise["unavailable_pages"], [13])
        self.assertLess({p["text"] for p in concise["summary_items"]},
                        {p["text"] for p in detailed["summary_items"]})
        related = next(p for p in concise["summary_items"] if rule in p["text"])
        self.assertEqual(related["text"], rule + " " + exception)
        self.assertEqual([c["page"] for c in related["citations"]], [4, 5])
        for citation in related["citations"]:
            route = long_policy + "/citations/" + quote(citation["passage_id"], safe="")
            self.assertIn(citation["excerpt"], request(route)[1]["excerpt"])
            self.assertEqual(request(route, token=other)[0], 404)

