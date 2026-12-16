import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.error import HTTPError

from backend.app.store import DocumentStore
from evaluation.representative import reviewer
from evaluation.summary_coverage import citation_path
from pdf_fixture import make_pdf


class TestConversation(unittest.TestCase):
    def test_followups_use_actual_results_and_are_scoped_by_owner_and_document(self):
        with TemporaryDirectory() as folder:
            db = Path(folder) / "conversation.sqlite3"
            with reviewer(db) as http:
                other = DocumentStore(db).create_user("other")
                omitted = "Puffins are returning to the northern cliffs."
                projected = "Northern puffins are expected to return to the cliffs next year."
                first_pdf = make_pdf(
                    "The park office publishes a schedule for ranger tours.",
                    "The visitor center offers maps and binoculars to members.",
                    "A ferry crosses the inlet several times every morning.",
                    "The reserve charges a small fee for camping permits.",
                    "The harbour authority checks its floating docks on Mondays.",
                    None, omitted, projected,
                )

                def upload(payload, **params):
                    result = http("/api/documents", payload, "application/pdf", "fixture.pdf", **params)
                    return "/api/documents/" + result["id"]

                def question(document, query, *, token=None, **context):
                    credentials = {"token": token} if token else {}
                    return http(document + "/review", json.dumps({
                        "task": "question", "query": query, **context,
                    }).encode(), **credentials)

                document = upload(first_pdf)
                summary = question(document, "Summarise this report in three points.")
                self.assertNotIn(omitted, [p["text"] for p in summary["summary_items"]])
                ambiguous = question(document, "Where does it say that?", previous_turn=summary["turn_id"])
                self.assertEqual(ambiguous["followup"], "clarification")
                self.assertEqual(ambiguous["citations"], [])
                answer = question(document, "What happened to northern puffins?", previous_turn=summary["turn_id"])
                self.assertEqual(answer["answer"], omitted)
                self.assertEqual(answer["citations"][0]["page"], 7)
                self.assertEqual(answer["unavailable_pages"], [6])
                citation = citation_path(document, answer["citations"][0])
                self.assertIn(omitted, http(citation)["excerpt"])
                ref = question(document, "Where does it say that?", previous_turn=answer["turn_id"])
                self.assertEqual(ref["citations"], answer["citations"])
                point = question(document, "Explain point 3", previous_turn=answer["turn_id"],
                                 summary_turn=summary["turn_id"])
                self.assertEqual(point["citations"], summary["summary_items"][2]["citations"])
                self.assertEqual(point["followup"], "point")
                out_of_range = question(document, "Explain point 4", summary_turn=summary["turn_id"])
                self.assertEqual(out_of_range["followup"], "clarification")

                missing = question(document, "What happened to northern puffins' replacement budget?")
                self.assertNotIn("answer", missing)
                source = question(document, "Where does it say that?", previous_turn=missing["turn_id"])
                self.assertEqual(source["followup"], "previous_abstention")
                self.assertEqual(source["citations"], [])

                other_document = upload(make_pdf(projected))
                forecast = question(other_document, "What happened to northern puffins?")
                self.assertNotIn("answer", forecast)
                unnamed = upload(make_pdf("The plant recovered after it received emergency repairs."))
                unspecified = question(unnamed, "What happened to it?")
                self.assertNotIn("answer", unspecified)
                for route, credentials in [(other_document, {}), (upload(first_pdf, token=other), {"token": other})]:
                    source = question(route, "Where does it say that?", previous_turn=answer["turn_id"],
                                      **credentials)
                    self.assertEqual(source["followup"], "no_context")
                    self.assertEqual(source["citations"], [])
                    point = question(route, "Explain point 3", summary_turn=summary["turn_id"], **credentials)
                    self.assertEqual(point["followup"], "no_context")
                with self.assertRaises(HTTPError) as denied:
                    http(citation_path(other_document, answer["citations"][0]))
                self.assertEqual(denied.exception.code, 404)
