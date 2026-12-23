"""Compare experimental source copying and the signed-in extractive reviewer."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from backend.app.facts import page_statements
from backend.app.ingestion.document import ingest_pdf
from backend.app.review import lexical_question, page_citation
from backend.app.search.bm25 import rank_passages
from evaluation.detail_review import ask
from evaluation.representative import contains, reviewer
from evaluation.summary_coverage import read, upload, verified
from training.dataset import load_jsonl, validate
from training.grounded_selector import load_selector, score_passages


def supported(reply, row):
    return (row["status"] == "supported" and bool(reply["answer"])
            and contains(reply["answer"], row["expected_phrases"])
            and any(item["page"] == expected["page"] and contains(item["excerpt"], row["expected_phrases"])
                    for item in reply["citations"] for expected in row["citations"]))


def select(model, vocabulary, threshold, question, document, http, route):
    ranked = rank_passages(lexical_question(question), [(p.page, p.text) for p in document.passages])
    pages = {page for _, page, _ in ranked[:3]}
    statements = {}
    for page in document.pages:
        if page.number in pages:
            for statement in page_statements(page):
                excerpt = statement.lstrip("• ")
                if 15 <= len(excerpt) <= 250:
                    statements.setdefault(excerpt, page.number)
    scores = score_passages(model, vocabulary, question, statements)
    result = {"answer": "", "citations": [], "score": scores[0][0] if scores else None,
              "candidate_count": len(scores)}
    if scores and scores[0][0] >= threshold:
        excerpt = scores[0][1]
        citation = vars(page_citation(document, statements[excerpt], excerpt))
        if verified(http, route, citation):
            result.update(answer=citation["excerpt"], citations=[citation])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("sources", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new report path.")
    torch.set_num_threads(3)
    model, vocabulary, threshold = load_selector(args.checkpoint)
    rows = [row for row in validate(load_jsonl(args.dataset)) if row["split"] == "test"]
    sources = {source["group"]: source for source in read(args.sources)}
    results, documents = [], {}
    with TemporaryDirectory() as temp, reviewer(Path(temp) / "review.sqlite3") as http:
        for row in rows:
            group = row["document_group"]
            if group not in documents:
                pdf = Path(sources[group]["path"])
                documents[group] = ingest_pdf(pdf.read_bytes(), pdf.name), upload(http, pdf)
            document, route = documents[group]
            if document.id != row["document_id"]:
                raise ValueError("Unexpected held-out PDF revision.")
            baseline = ask(http, route, row["instruction"])
            baseline_reply = {"answer": baseline.get("answer") or "",
                              "citations": [cite for cite in baseline["citations"] if verified(http, route, cite)]}
            predicted = select(model, vocabulary, threshold, row["instruction"], document, http, route)
            results.append({"id": row["id"], "question": row["instruction"],
                            "expected_status": row["status"], "expected_phrases": row["expected_phrases"],
                            "baseline": dict(baseline_reply, supported=supported(baseline_reply, row)),
                            "selector": dict(predicted, supported=supported(predicted, row))})
    counts = {}
    for mode in ("baseline", "selector"):
        counts[mode] = {
            "supported": sum(case[mode]["supported"] for case in results),
            "answerable": sum(case["expected_status"] == "supported" for case in results),
            "missing_abstentions": sum(case["expected_status"] != "supported" and not case[mode]["answer"]
                                       for case in results),
            "missing": sum(case["expected_status"] != "supported" for case in results),
            "unsupported_assertions": sum(bool(case[mode]["answer"]) and not case[mode]["supported"]
                                          for case in results),
        }
    with args.output.open("x", encoding="utf-8") as output:
        json.dump({"counts": counts, "threshold": threshold, "cases": results}, output, indent=2)
        output.write("\n")
    print(counts)


if __name__ == "__main__":
    main()
