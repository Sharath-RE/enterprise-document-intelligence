import unittest

from backend.app.ingestion.document import ingest_pdf
from backend.app.review import resolve_citation, review_document
from pdf_fixture import make_pdf


class TestReview(unittest.TestCase):
    def test_whole_word_counts_and_unavailable_pages(self):
        document = ingest_pdf(make_pdf("Extraction. Extract it. EXTRACT it.", None), "one.pdf")
        result = review_document(document, "literal", "extract")
        self.assertEqual(result["status"], "found")
        self.assertEqual(len(result["citations"]), 2)
        self.assertEqual(result["unavailable_pages"], [2])
        absent = review_document(document, "literal", "absent")
        self.assertEqual(absent["status"], "insufficient_evidence")
        self.assertEqual(absent["unavailable_pages"], [2])

    def test_similar_documents_do_not_share_citation_targets(self):
        first = ingest_pdf(make_pdf(None, "The retention period is 18 days."), "same.pdf")
        second = ingest_pdf(make_pdf("The retention period is 12 days."), "same.pdf")
        result = review_document(first, "question", "What is the retention period?")
        self.assertEqual(result["status"], "candidate_evidence")
        citation = result["citations"][0]
        self.assertEqual((citation.document_id, citation.page), (first.id, 2))
        self.assertIn("18 days", resolve_citation(first, citation.passage_id).excerpt)
        self.assertIsNone(resolve_citation(second, citation.passage_id))

    def test_definition_requires_definition_wording(self):
        mention = ingest_pdf(make_pdf("The guide mentions automatic renewal."), "one.pdf")
        definition = ingest_pdf(make_pdf("Automatic renewal means the agreement continues."), "two.pdf")
        self.assertEqual(review_document(mention, "definition", "automatic renewal")["status"],
                         "insufficient_evidence")
        self.assertEqual(review_document(definition, "definition", "automatic renewal")["status"], "found")

    def test_sentence_and_insufficient_question(self):
        document = ingest_pdf(make_pdf("Training ends on the final day."), "one.pdf")
        result = review_document(document, "sentence", "Training ends on the final day.")
        self.assertEqual(result["status"], "source_found")
        self.assertEqual(result["citations"][0].excerpt, "Training ends on the final day.")
        self.assertEqual(review_document(document, "question", "What is the training salary?")["status"],
                         "insufficient_evidence")

    def test_literal_crosses_chunk_boundary(self):
        text = " ".join(["word"] * 99 + ["annual", "renewal"])
        document = ingest_pdf(make_pdf(text), "one.pdf")
        citation = review_document(document, "literal", "annual renewal")["citations"][0]
        self.assertTrue(citation.passage_id.endswith(":source"))
        self.assertIn(citation.excerpt, resolve_citation(document, citation.passage_id).excerpt)


    def test_sentence_templates_preserve_details_and_source(self):
        cases = [
            ("The meeting room can accommodate up to 12 people at a time.",
             "At most 12 people can use the meeting room at once."),
            ("Return the packed case to the IT service desk.",
             "Take the packed case back to the IT service desk."),
            ("The evening sky show begins at 7:30 p.m.",
             "The evening sky show starts at 7:30 p.m."),
        ]
        for source, expected in cases:
            with self.subTest(source=source):
                document = ingest_pdf(make_pdf(None, source), "example.pdf")
                result = review_document(document, "sentence", source)
                explanation = result["explanations"][0]
                self.assertEqual(explanation["method"], "template")
                self.assertEqual(explanation["text"], expected)
                self.assertEqual(explanation["citation"].page, 2)
                self.assertEqual(explanation["citation"].excerpt, source)

    def test_sentence_template_abstains_on_conditions_and_absent_source(self):
        text = "Return the packed case to the desk only if security approves."
        document = ingest_pdf(make_pdf(text), "example.pdf")
        result = review_document(document, "sentence", text)
        self.assertEqual(result["status"], "source_found")
        self.assertEqual(result["explanations"], [])
        missing = review_document(document, "sentence", "Return the packed case to the west door.")
        self.assertEqual(missing["status"], "insufficient_evidence")
        self.assertEqual(missing["explanations"], [])


    def test_returns_location_with_both_sentences_and_abstains_on_missing_due_date(self):
        packing = "Pack the laptop and its charger in the carry case."
        returning = "Return the packed case to the IT service desk."
        document = ingest_pdf(make_pdf(None, "Checklist\n" + packing + "\n" + returning), "checklist.pdf")
        result = review_document(document, "question", "Where should I take the laptop when I'm done with it?")
        self.assertEqual(result["status"], "supported_answer")
        self.assertEqual(result["answer_method"], "extractive")
        evidence = result["citations"][0]
        self.assertEqual((evidence.document_id, evidence.page), (document.id, 2))
        self.assertEqual(evidence.excerpt, packing + " " + returning)
        self.assertEqual(result["related_passages"][0].page, 2)
        missing = review_document(document, "question", "When is the laptop return due?")
        self.assertEqual(missing["status"], "insufficient_evidence")
        self.assertNotIn("answer", missing)
        self.assertEqual(missing["citations"][0].page, 2)
        self.assertEqual(missing["unavailable_pages"], [1])

    def test_location_does_not_assert_conflicting_or_conditional_destinations(self):
        one = "Return the laptop to the service desk."
        for text in (one + " Return the laptop to the warehouse.",
                     "Return the laptop to the warehouse only if approved.",
                     "Return the laptop to the warehouse. This applies only if approved.",
                     "Pack the monitor in the carry case. Return the packed case to the warehouse."):
            with self.subTest(text=text):
                document = ingest_pdf(make_pdf(text), "rules.pdf")
                result = review_document(document, "question", "Where should I return the laptop?")
                self.assertNotIn("answer", result)

    def test_count_and_definition_keep_verbatim_qualification(self):
        document = ingest_pdf(make_pdf(
            "The program includes up to three visits only if approved.",
            "Flex time is defined as a schedule adjustment approved by the supervisor.",
        ), "rules.pdf")
        quantity = review_document(document, "question", "How many visits are listed?")
        self.assertEqual(quantity["answer"], "The program includes up to three visits only if approved.")
        self.assertEqual(quantity["citations"][0].page, 1)
        definition = review_document(document, "question", "How is flex time defined?")
        self.assertIn("approved by the supervisor", definition["answer"])
        self.assertEqual(definition["citations"][0].page, 2)
        self.assertNotIn("answer", review_document(document, "question", "How many weekend visits are listed?"))


    def test_count_keeps_conflicting_thousands_separate(self):
        document = ingest_pdf(make_pdf(
            "The program includes 1,200 seats.",
            "The program includes 200 seats.",
        ), "capacity.pdf")
        self.assertNotIn("answer", review_document(document, "question", "How many seats are listed?"))

    def test_event_count_binds_amount_to_subject_action_and_scope(self):
        support = "Four field crews along the northern shore arrived before noon."
        document = ingest_pdf(make_pdf(
            "An estimate said nine field crews could arrive before noon.",
            "Five field crews were scheduled before noon and two trucks arrived before noon.",
            support,
        ), "field-notes.pdf")
        result = review_document(document, "question", "How many field crews arrived before noon?")
        self.assertEqual(result["answer"], support)
        self.assertEqual(result["citations"][0].page, 3)
        for query in ("How many field crews arrived after noon?", "How many surveyors arrived before noon?"):
            with self.subTest(query=query):
                absent = review_document(document, "question", query)
                self.assertEqual(absent["status"], "insufficient_evidence")
                self.assertIn("count", absent["message"])
                self.assertEqual(absent["citations"], [])

    def test_event_count_rejects_ranges_wrong_measures_and_later_clause_qualifiers(self):
        for text in (
            "Between four and six field crews arrived before noon.",
            "Five truckloads of field crews arrived before noon.",
            "Five field crews arrived in the evening and trucks arrived before noon.",
            "No records show that five field crews arrived before noon.",
        ):
            with self.subTest(text=text):
                document = ingest_pdf(make_pdf(text), "field-notes.pdf")
                result = review_document(document, "question", "How many field crews arrived before noon?")
                self.assertEqual(result["status"], "insufficient_evidence")
                self.assertEqual(result["citations"], [])

    def test_did_question_preserves_observation_and_requires_same_subject(self):
        expected = "Terns are returning to their nests and feeding grounds on the far bank."
        document = ingest_pdf(make_pdf(
            "Herons were observed nearby and geese are returning on the far bank.",
            "Terns returned around noon and other birds returned on the far bank.",
            expected,
        ), "observations.pdf")
        result = review_document(document, "question", "Did terns return on the far bank?")
        self.assertEqual(result["answer"], expected)
        self.assertEqual(result["citations"][0].page, 3)
        wrong_subject = review_document(document, "question", "Did herons return on the far bank?")
        self.assertNotIn("answer", wrong_subject)

    def test_question_definition_does_not_strip_scope(self):
        document = ingest_pdf(make_pdf(
            "For temporary staff, flex time is defined as a manager-approved adjustment.",
        ), "rules.pdf")
        result = review_document(document, "question", "How is flex time defined?")
        self.assertIn("For temporary staff", result["answer"])
        self.assertEqual(result["definitions"][0]["context"], "For temporary staff")

