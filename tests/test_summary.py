import unittest

from backend.app.ingestion.document import ingest_pdf
from backend.app.review import resolve_citation
from backend.app.summary import summarize_document
from pdf_fixture import make_pdf


class TestSummary(unittest.TestCase):
    def test_long_document_includes_the_final_exception(self):
        pages = ["The ordinary rule requires two approvals."] * 19
        pages.append("The final exception allows emergency approval by one officer.")
        document = ingest_pdf(make_pdf(*pages), "rules.pdf")
        result = summarize_document(document, 5)
        self.assertEqual([point.page for point in result["points"]], [1, 20])
        last = result["points"][-1]
        self.assertIn("final exception", last.excerpt)
        self.assertIn(last.excerpt, resolve_citation(document, last.passage_id).excerpt)

    def test_fills_requested_count_and_reports_missing_pages(self):
        document = ingest_pdf(make_pdf(
            "Staff submit written forms. Managers record review outcomes. Officers issue final permits.",
            None,
        ), "rules.pdf")
        self.assertEqual(len(summarize_document(document, 2)["points"]), 2)
        self.assertEqual(summarize_document(document, 2)["unavailable_pages"], [2])
        with self.assertRaises(ValueError):
            summarize_document(document, 0)

    def test_unreadable_document_has_no_points(self):
        document = ingest_pdf(make_pdf(None), "blank.pdf")
        self.assertEqual(summarize_document(document, 5)["status"], "insufficient_evidence")

    def test_ignores_contents_and_table_fragments_and_keeps_late_conditions(self):
        samples = [
            "Contents\nOverview ........... 2\nConditions ........... 9",
            "Weekly Operations Report 2\nWorkers submit written requests before the review starts.",
            "Weekly Operations Report 3\nThe office records every approved request in its ledger.",
            "Weekly Operations Report 4\nome and public assis ontr em. N 40,770 N N 16,280 N N 47,740 N N 28,310 N 0.593 196128 .",
            "Weekly Operations Report 5\nInspectors check the final records before closing the file.",
            "Weekly Operations Report 6\nThe final exception allows up to two requests unless the office is closed.",
        ]
        document = ingest_pdf(make_pdf(*samples), "report.pdf")
        points = summarize_document(document, 4)["points"]
        self.assertEqual(len(points), 4)
        self.assertEqual([point.page for point in points], [2, 3, 5, 6])
        self.assertTrue(all("Weekly Operations Report" not in point.excerpt for point in points))
        self.assertIn("up to two requests unless", points[-1].excerpt)

    def test_similar_sentences_keep_changed_limits(self):
        document = ingest_pdf(make_pdf(
            "The office allows up to 12 applications per month.",
            "The office allows up to 13 applications per month.",
        ), "limits.pdf")
        result = summarize_document(document, 2)
        self.assertEqual([point.page for point in result["points"]], [1, 2])

    def test_summary_skips_pages_full_of_positioned_fragments(self):
        fragments = "Chart values\n" + "\n".join(["cu", "la", "re", "mo", "tion"] * 5)
        fragments += "\nBef sible espondents to f c ols."
        document = ingest_pdf(make_pdf(
            "The manager records decisions in the case log.",
            fragments,
            "The final exception applies only if a supervisor is notified.",
        ), "layout.pdf")
        points = summarize_document(document, 2)["points"]
        self.assertEqual([point.page for point in points], [1, 3])
        self.assertIn("only if", points[-1].excerpt)

    def test_late_inline_label_stays_with_its_definition(self):
        source = ingest_pdf(make_pdf(
            "The plant catalog describes available watering methods.",
            "Manual irrigation. Staff fill a container and water all indoor seedlings.\n"
            "Timer irrigation. An electric timer opens a valve on a fixed schedule.\n"
            "Sensor irrigation. A moisture sensor opens a valve after checking the soil.",
        ), "catalog.pdf")
        points = summarize_document(source, 2)["points"]
        self.assertEqual([point.page for point in points], [1, 2])
        self.assertIn("Sensor irrigation. A moisture sensor", points[1].excerpt)
        target = resolve_citation(source, points[1].passage_id)
        self.assertIn(points[1].excerpt, target.excerpt)

    def test_wrapped_prose_does_not_become_an_inline_label(self):
        from backend.app.summary import summary_sentences

        text = "The comparison covers the residents of\nWest Harbor. Individual results are confidential.\n"
        text += "The final chart combines samples from\nNorth Dock. Researchers used the same protocol."
        points = list(summary_sentences(text))
        self.assertIn(("The comparison covers the residents of West Harbor.", 0.0), points)
        self.assertIn(("The final chart combines samples from North Dock.", 0.0), points)


    def test_rule_and_next_page_exception_keep_actor_and_both_sources(self):
        rule = "Supervisors must submit incident forms within 30 days."
        exception = "Exception: Supervisors may submit later only if the director approves."
        document = ingest_pdf(make_pdf(
            "Page 1 of 2\n" + rule + "\nPage 1 of 2",
            "Page 2 of 2\n" + exception,
        ), "policy.pdf")
        response = summarize_document(document, 5)
        points = response["summary_items"]
        self.assertEqual(len(points), 1)
        self.assertEqual(points[0]["text"], rule + " " + exception)
        self.assertEqual([citation.page for citation in points[0]["citations"]], [1, 2])
        for citation in points[0]["citations"]:
            self.assertIn(citation.excerpt, resolve_citation(document, citation.passage_id).excerpt)

    def test_continuation_can_cross_table_but_never_cross_unreadable_page(self):
        tail = "Inspectors must retain all case files for"
        continuation = "seven years unless a judge requires longer retention."
        table = "Table 1. Quarterly inventory\nHomes 12 13 20"
        document = ingest_pdf(make_pdf(tail, table, continuation), "report.pdf")
        points = summarize_document(document, 5)["summary_items"]
        self.assertEqual([c.page for c in points[0]["citations"]], [1, 3])
        self.assertIn("unless a judge", points[0]["text"])
        gap = ingest_pdf(make_pdf(tail, None, continuation), "partial.pdf")
        result = summarize_document(gap, 5)
        self.assertEqual(result["unavailable_pages"], [2])
        self.assertEqual(result["summary_items"], [])

    def test_detailed_extends_concise_with_distinct_supported_points(self):
        document = ingest_pdf(make_pdf(
            "The director releases planned training dates.",
            "The office posts revised opening hours.",
            "Managers record defects in the ledger.",
            "Auditors inspect invoices for duplicate charges.",
            "Visitors sign a register before departure.",
            "The archive tracks document transfers on Fridays.",
            "Operators must clean safety gear within eight hours.",
            "Technicians inspect grease levels each morning.",
            "Maintenance staff schedule lift repairs next spring.",
            "The finance team reviews new declarations.",
            "The reception desk stocks identity cards.",
            None,
        ), "report.pdf")
        concise = summarize_document(document, 5)
        detailed = summarize_document(document, 10, "detailed")
        short = {p["text"] for p in concise["summary_items"]}
        long = {p["text"] for p in detailed["summary_items"]}
        self.assertEqual((len(short), len(long)), (5, 10))
        self.assertLess(short, long)
        self.assertEqual(detailed["unavailable_pages"], [12])

    def test_detailed_recovers_prose_below_a_table_and_joins_its_continuation(self):
        condition = "seven years unless a judge requires longer retention."
        report = make_pdf(
            "The office issues new identification cards on weekday mornings.",
            "The reception desk stocks blank forms for new applications.",
            "Managers schedule a meeting with auditors every October.",
            "The monthly bulletin includes upcoming public meetings.",
            "Receipts include the date on which payment was received.",
            "Table 1. Quarterly inventory\nForms 12 13 20 11\n\nRecords Retention\n"
            "The filing room serves all regional service offices. "
            "The clerk stores paper records in a locked cabinet. "
            "Inspectors must retain all case files for",
            "Table 2. Supplies\nFolders 22 10 17 15",
            condition,
            None,
        )
        document = ingest_pdf(report, "inventory-and-records.pdf")
        concise = summarize_document(document, 5)["summary_items"]
        detailed = summarize_document(document, 10, "detailed")
        points = detailed["summary_items"]
        self.assertLess({p["text"] for p in concise}, {p["text"] for p in points})
        self.assertEqual(detailed["unavailable_pages"], [9])
        bundle = next(p for p in points if condition in p["text"])
        self.assertIn("Inspectors must retain all case files", bundle["text"])
        self.assertEqual([c.page for c in bundle["citations"]], [6, 8])
        for cite in bundle["citations"]:
            self.assertIn(cite.excerpt, resolve_citation(document, cite.passage_id).excerpt)
        self.assertFalse(any("Forms 12" in p["text"] or "Folders 22" in p["text"] for p in points))

    def test_extra_slot_prefers_distinct_evidence_over_a_similar_measured_result(self):
        repeated = "The plant reported 50 percent lower weekday electricity use after installing new motors."
        distinct = "Only sealed containers are eligible for collection after the seasonal closure."
        document = ingest_pdf(make_pdf(
            "Abstract\nThe plant reported 55 percent lower weekday electricity use after installing new motors.",
            "The director posted this year's revised training calendar early.",
            "Volunteers prepare boxes of seedlings for park visitors.",
            "The library deposited a collection of maps with the archive.",
            "All visitors must present identification unless the desk has verified their details.\n\n"
            + repeated + "\n\n" + distinct,
        ), "operations.pdf")
        concise = {p["text"] for p in summarize_document(document, 5)["summary_items"]}
        detailed = {p["text"] for p in summarize_document(document, 6, "detailed")["summary_items"]}
        self.assertEqual(detailed - concise, {distinct})
        self.assertNotIn(repeated, detailed)

    def test_summary_intent_leaves_other_questions_for_normal_review(self):
        from backend.app.summary import requested_summary

        self.assertEqual(requested_summary("Summarise this in five simple points"), ("concise", 5))
        self.assertEqual(requested_summary("Give me a detailed summary"), ("detailed", 10))
        self.assertEqual(requested_summary("Summarize the report in 8 points."), ("concise", 8))
        self.assertIsNone(requested_summary("What does a summary mean here?"))


    def test_abstract_prioritizes_a_readable_measured_result(self):
        result = "The pilot processing rate increased by 18 percent from the previous period."
        document = ingest_pdf(make_pdf(
            "Abstract\nAll comparison tests use the usual confidence threshold unless otherwise noted.\n"
            + result + "\n"
            "Weighted chart /one.tab/two.tab Figure shows the documented range of estimates.",
        ), "pilot.pdf")
        item = summarize_document(document, 1)["summary_items"][0]
        self.assertEqual(item["text"], result)
        self.assertEqual(item["citations"][0].page, 1)



    def test_preserves_document_wide_qualification_in_late_group(self):
        qualification = "All comparative results use the same reporting standard unless otherwise noted."
        doc = ingest_pdf(make_pdf(
            "The director maintains the register of prior submissions.",
            "Some applicants qualify only if their original permits are active. " + qualification,
        ), "policy.pdf")
        result = summarize_document(doc, 2)
        self.assertIn(qualification, [point["text"] for point in result["summary_items"]])


    def test_report_abstract_and_appendix_outrank_publisher_and_references(self):
        lead = "Trial output increased by 20 percent after the new procedure."
        appendix = "All trials must exclude repeat observations unless the assessor approves."
        doc = ingest_pdf(make_pdf(
            "The publisher must approve copying within ten days.",
            "Abstract\n" + lead + "\nStaff recorded their observations during the study.",
            "References Cited\nExternal author reported a separate result.",
            "The second reference provides only publishing information.",
            "Appendix A. Methods\n" + appendix,
        ), "trial.pdf")
        points = summarize_document(doc, 3)["points"]
        self.assertIn(lead, [p.excerpt for p in points])
        self.assertTrue(any(appendix in p.excerpt for p in points))
        self.assertTrue(all(p.page in (2, 5) for p in points))
