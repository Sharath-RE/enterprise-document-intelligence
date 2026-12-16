"""Evaluate concise and detailed summaries over the signed-in review route."""
import argparse
import json
import re
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.error import HTTPError
from urllib.parse import quote

from backend.app.store import DocumentStore
from evaluation.representative import reviewer


FIXTURE = Path(__file__).with_name("summary_cases.json")
CENSUS = Path("data/representative/census-income.pdf")
NIST = Path("data/representative/nist-cloud.pdf")
PROMPTS = {
    "concise": "Summarise this in five simple points",
    "detailed": "Give me a detailed summary",
}


def normalized(text):
    words = " ".join(text.casefold().split())
    return re.sub(r"(?<=[a-z])-\s+(?=[a-z])", "", words)


def supports_requirements(point, requirements):
    return all(any(
        cite["page"] in condition["pages"]
        and all(normalized(anchor) in normalized(cite["excerpt"]) for anchor in condition["anchors"])
        for cite in point["citations"]
    ) for condition in requirements)


def score_facts(facts, points):
    covered, dropped, omitted_qualified = [], [], []
    for fact in facts:
        matching = [point for point in points if supports_requirements(point, fact["evidence"])]
        if any(supports_requirements(point, fact["qualifications"]) for point in matching):
            covered.append(fact["id"])
        elif matching:
            dropped.append(fact["id"])
        elif fact["qualifications"]:
            omitted_qualified.append(fact["id"])
    return {"covered": covered, "lost_qualifications": dropped,
            "qualified_facts_omitted": omitted_qualified, "expected": len(facts)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output path to preserve older checkpoints.")
    fixture = json.loads(FIXTURE.read_text(encoding="utf-8"))
    source = fixture["source"]
    reserved = Path(source["path"])
    if sha256(reserved.read_bytes()).hexdigest() != source["sha256"]:
        raise ValueError("The reserved document revision differs from the frozen scorecard.")

    with TemporaryDirectory(prefix="summary-evaluation-") as temp:
        db = Path(temp) / "summary.sqlite3"
        with reviewer(db) as http:
            resolved = {}

            def upload(file):
                state = http("/api/documents", file.read_bytes(), "application/pdf", quote(file.name))
                return "/api/documents/" + state["id"]

            def question(route, query):
                return http(route + "/review", json.dumps({"task": "question", "query": query}).encode())

            def citation_route(document, citation):
                return document + "/citations/" + quote(citation["passage_id"], safe="")

            def verified(document, citation):
                path = citation_route(document, citation)
                if path not in resolved:
                    resolved[path] = http(path)
                source_text = resolved[path]
                return (source_text["page"] == citation["page"]
                        and source_text["document_id"] == citation["document_id"]
                        and normalized(citation["excerpt"]) in normalized(source_text["excerpt"]))

            def evaluate_mode(document, prompt, facts):
                response = question(document, prompt)
                items = response.get("summary_items", [])
                support = [bool(point["citations"]) and all(verified(document, c) for c in point["citations"])
                           and " ".join(point["text"].split()) ==
                           " ".join(" ".join(c["excerpt"].split()) for c in point["citations"])
                           for point in items]
                return {
                    "question": prompt, "response": response, "point_support": support,
                    "fully_supported": sum(support), "unsupported": len(items) - sum(support),
                    "facts": score_facts(facts, [point for point, passed in zip(items, support) if passed]),
                }

            heldout_route = upload(reserved)
            heldout = {mode: evaluate_mode(heldout_route, prompt, fixture["facts"])
                       for mode, prompt in PROMPTS.items()}
            census_route = upload(CENSUS)
            development = evaluate_mode(census_route, PROMPTS["concise"], [])
            preserved = any(
                cite["page"] == 56 and "90 percent confidence level unless otherwise noted"
                in normalized(cite["excerpt"])
                for point in development["response"]["summary_items"] for cite in point["citations"]
            )
            cell = question(census_route, "According to Table B-5, what was 2023 post-tax income at the 10th percentile?")
            nist_route = upload(NIST)
            definition = question(nist_route, "What does hybrid cloud mean here?")
            denied = False
            first = heldout["concise"]["response"]["summary_items"][0]["citations"][0]
            other = DocumentStore(db).create_user("nonowner")
            try:
                http(citation_route(heldout_route, first), token=other)
            except HTTPError as error:
                denied = error.code == 404
            checks = {
                "nist_definition_page_7": definition.get("definition_status") == "defined" and any(
                    cite["page"] == 7 and verified(nist_route, cite) for cite in definition["citations"]),
                "census_table_page_55": cell.get("table_cell", {}).get("value") == "18,780" and any(
                    cite["page"] == 55 and verified(census_route, cite) for cite in cell["citations"]),
                "census_qualification_page_56": preserved,
                "nonowner_citation_denied": denied,
            }

    result = {"source": source, "held_out": heldout, "census_after": development,
              "expected_unavailable_pages": fixture["unavailable_pages"], "regressions": checks}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as report:
        json.dump(result, report, indent=2)
        report.write("\n")
    for mode, evaluated in heldout.items():
        print(mode, evaluated["fully_supported"], evaluated["unsupported"], evaluated["facts"])
    print("Regressions:", checks)


if __name__ == "__main__":
    main()

