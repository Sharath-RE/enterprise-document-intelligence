"""Compare default and opt-in replies on signed-in grounded regression cases."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from urllib.error import HTTPError

from backend.app.server import configured_app
from backend.app.store import DocumentStore
from evaluation.detail_review import ask
from evaluation.representative import contains, reviewer
from evaluation.summary_coverage import citation_path, upload, verified
from training.dataset import load_jsonl, validate


def run(rows, sources, directory, config=None):
    database = directory / "review.sqlite3"
    environment = {"REVIEWER_TRAINED_RETRIEVER": str(config) if config else "",
                   "REVIEWER_SEMANTIC_CHECKPOINT": "", "REVIEWER_WIKI_USER_AGENT": ""}
    with patch.dict("os.environ", environment):
        app = configured_app(database)
    results, documents = {}, {}
    denied = False
    with reviewer(database, app=app) as http:
        for row in rows:
            group = row["document_group"]
            if group not in documents:
                route = upload(http, Path(sources[group]["path"]))
                if not route.endswith("/" + row["document_id"]):
                    raise ValueError(f"Source revision differs for {group}.")
                documents[group] = route
            route = documents[group]
            reply = ask(http, route, row["instruction"])
            citations = reply.get("citations", [])
            checks = [verified(http, route, cite) for cite in citations]
            results[row["id"]] = {
                "question": row["instruction"], "expected_status": row["status"],
                "received_status": reply["status"], "retrieval": reply.get("retrieval"),
                "answer": reply.get("answer"), "citations": citations, "citation_checks": checks,
                "expected_answer_phrases_match": bool(reply.get("answer")) and row["status"] == "supported"
                and contains(reply["answer"], row["expected_phrases"]),
            }
            if citations and reply.get("answer") and not denied:
                other = DocumentStore(database).create_user("other")
                try:
                    http(citation_path(route, citations[0]), token=other)
                except HTTPError as error:
                    denied = error.code == 404
    return results, denied


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("source_manifest", type=Path)
    parser.add_argument("config", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new report path.")
    rows = [row for row in validate(load_jsonl(args.dataset)) if row["split"] == "test"]
    sources = {source["group"]: source for source in json.loads(args.source_manifest.read_text(encoding="utf-8"))}
    with TemporaryDirectory(prefix="trained-hybrid-check-") as temp:
        default, owner_default = run(rows, sources, Path(temp) / "default")
        hybrid, owner_hybrid = run(rows, sources, Path(temp) / "hybrid", args.config)
    supported = [key for key, row in default.items() if row["answer"]]
    missing = [key for key, row in default.items() if row["expected_status"] == "insufficient_evidence"]
    same_answers = sum(
        hybrid[key]["answer"] == default[key]["answer"] and hybrid[key]["citations"] == default[key]["citations"]
        for key in supported)
    citation_checks = [check for row in hybrid.values() for check in row["citation_checks"]]
    summary = {
        "cases": len(rows),
        "preserved_asserted_answers_and_citations": same_answers, "baseline_asserted_answers": len(supported),
        "missing_without_assertion": sum(not hybrid[key]["answer"] for key in missing), "missing_total": len(missing),
        "trained_route_cases": sum(row["retrieval"] == "trained_hybrid" for row in hybrid.values()),
        "opened_citations": sum(citation_checks), "citations_total": len(citation_checks),
        "cross_owner_denied": owner_default and owner_hybrid,
    }
    with args.output.open("x", encoding="utf-8") as output:
        json.dump({"summary": summary, "default": default, "hybrid": hybrid}, output, indent=2)
        output.write("\n")
    print(summary)
    if (same_answers != len(supported) or any(hybrid[key]["answer"] for key in missing)
            or not all(citation_checks) or not summary["cross_owner_denied"] or not summary["trained_route_cases"]):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
