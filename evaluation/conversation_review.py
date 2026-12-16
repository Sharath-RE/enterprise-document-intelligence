"""Evaluate frozen follow-up dialogues through signed-in loopback HTTP."""
import argparse
import json
from collections import Counter
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from evaluation.representative import reviewer
from evaluation.summary_coverage import read, regressions, upload, verified
from evaluation.summary_review import normalized


FIXTURE = Path(__file__).with_name("conversation_cases.json")
DEVELOPMENT = Path("data/representative/usgs-elwha-dam-removal.pdf")


def run_dialogue(http, document, dialogue, counts):
    previous = summary = None
    transcript = []
    for case in dialogue["turns"]:
        body = {"task": "question", "query": case["query"]}
        if previous:
            body["previous_turn"] = previous["turn_id"]
        if summary:
            body["summary_turn"] = summary["turn_id"]
        answer = http(document + "/review", json.dumps(body).encode())
        expected = case["expect"]
        citations = answer.get("citations", [])
        all_citations = citations + [
            item for point in answer.get("summary_items", []) for item in point["citations"]]
        wrong_document = sum(c["document_id"] != document.rsplit("/", 1)[-1] for c in all_citations)
        counts["wrong_document_citations"] += wrong_document
        counts["citations_total"] += len(all_citations)
        checks = {"selected_document_only": wrong_document == 0}
        if expected == "summary":
            checks["summary"] = len(answer.get("summary_items", [])) == 5
            summary = answer
        if expected in {"source", "point", "supported_answer"}:
            support = (answer["status"] == "supported_answer" and bool(citations)
                       and all(c["document_id"] == document.rsplit("/", 1)[-1]
                               and verified(http, document, c) for c in citations)
                       and any(c["page"] == case["page"]
                               and normalized(case["anchor"]) in normalized(c["excerpt"]) for c in citations))
            if case.get("omitted_from_summary"):
                support = support and not any(
                    normalized(case["anchor"]) in normalized(p["text"]) for p in summary["summary_items"])
            checks["fully_supported"] = support
        if expected == "source":
            checks["reference_resolved"] = (answer.get("followup") == "source" and bool(citations)
                                            and citations == previous["citations"])
        if expected == "point":
            item = summary["summary_items"][case["number"] - 1]
            checks["reference_resolved"] = (answer.get("followup") == "point"
                                            and citations == item["citations"] and answer.get("answer") == item["text"])
        if expected == "clarification":
            checks["appropriate_clarification_or_abstention"] = (
                answer.get("status") == "clarification_required" and not citations and not answer.get("answer"))
        elif expected in {"abstention", "previous_abstention"}:
            checks["appropriate_clarification_or_abstention"] = (
                answer.get("status") in {"insufficient_evidence", "candidate_evidence"} and not answer.get("answer")
                and (expected == "abstention" or (answer.get("followup") == expected and not citations)))
        for metric, passed in checks.items():
            if metric != "selected_document_only":
                counts[metric + "_total"] += 1
                counts[metric] += passed
        transcript.append({"expected": case, "actual": answer, "checks": checks})
        if answer.get("turn_id") or answer.get("followup") != "clarification":
            previous = answer if answer.get("turn_id") else None
    return {"id": dialogue["id"], "turns": transcript,
            "passed": all(all(turn["checks"].values()) for turn in transcript)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output path to preserve previous reports.")
    fixture = read(FIXTURE)
    pdf = Path(fixture["source"]["path"])
    if sha256(pdf.read_bytes()).hexdigest() != fixture["source"]["sha256"]:
        raise ValueError("Independent PDF differs from the frozen revision.")
    counts = Counter()
    development_counts = Counter()
    anchor = "Salmon are returning to the main stem and tributaries upstream of the former dams."
    with TemporaryDirectory(prefix="conversation-eval-") as temp:
        db = Path(temp) / "review.sqlite3"
        with reviewer(db) as http:
            doc = upload(http, pdf)
            independent = [run_dialogue(http, doc, dialogue, counts) for dialogue in fixture["dialogues"]]
            dev = upload(http, DEVELOPMENT)
            development = run_dialogue(http, dev, {"id": "elwha", "turns": [
                {"query": "Summarise this report in five points.", "expect": "summary"},
                {"query": "What happened to upstream salmon?", "expect": "supported_answer",
                 "page": 1, "anchor": anchor, "omitted_from_summary": True},
                {"query": "Where does it say that?", "expect": "source", "page": 1, "anchor": anchor},
            ]}, development_counts)
            first = development["turns"][0]["actual"]["summary_items"][0]["citations"][0]
            checks = regressions(http, db, dev, first)
            baseline = read(Path("checkpoints/phase19_before.json"))
            before = baseline["turns"][0]["response"]["summary_items"]
            checks["elwha_summary_unchanged"] = before == development["turns"][0]["actual"]["summary_items"]
    report = {
        "source": fixture["source"], "development": development, "independent": independent,
        "counts": dict(counts), "regressions": checks,
    }
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(report, output, indent=2)
        output.write("\n")
    print(report["counts"])
    print("Dialogues:", {item["id"]: item["passed"] for item in independent + [development]})
    print("Regressions:", checks)
    if not all(checks.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
