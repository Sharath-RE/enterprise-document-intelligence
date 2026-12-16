"""Compare Phase 18 coverage over signed-in HTTP using frozen scorecards."""
import argparse
import json
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.error import HTTPError
from urllib.parse import quote

from backend.app.store import DocumentStore
from evaluation.representative import reviewer
from evaluation.summary_review import CENSUS, FIXTURE, NIST, PROMPTS, normalized, score_facts


INDEPENDENT = Path(__file__).with_name("summary_coverage_cases.json")
CHECKPOINTS = Path("checkpoints")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def upload(http, pdf):
    state = http("/api/documents", pdf.read_bytes(), "application/pdf", quote(pdf.name))
    return "/api/documents/" + state["id"]


def ask(http, document, query):
    return http(document + "/review", json.dumps({"task": "question", "query": query}).encode())


def citation_path(document, citation):
    return document + "/citations/" + quote(citation["passage_id"], safe="")


def verified(http, document, citation):
    source = http(citation_path(document, citation))
    return (source["document_id"] == citation["document_id"] and source["page"] == citation["page"]
            and normalized(citation["excerpt"]) in normalized(source["excerpt"]))


def evaluate(http, fixture):
    source = fixture["source"]
    pdf = Path(source["path"])
    if sha256(pdf.read_bytes()).hexdigest() != source["sha256"]:
        raise ValueError(f"PDF differs from frozen scorecard: {pdf}")
    document = upload(http, pdf)
    modes = {}
    for mode, prompt in PROMPTS.items():
        response = ask(http, document, prompt)
        items = response["summary_items"]
        support = []
        for point in items:
            citations = point["citations"]
            support.append(bool(citations) and all(verified(http, document, c) for c in citations)
                           and normalized(point["text"]) == normalized(
                               " ".join(c["excerpt"] for c in citations)))
        modes[mode] = {
            "question": prompt, "response": response, "point_support": support,
            "fully_supported": sum(support), "unsupported": len(items) - sum(support),
            "facts": score_facts(fixture["facts"], [p for p, valid in zip(items, support) if valid]),
        }
    return modes, document


def compare(fixture, before, after):
    facts = {fact["id"]: fact["claim"] for fact in fixture["facts"]}

    def describe(ids):
        return {key: facts[key] for key in facts if key in ids}

    result = {}
    for label, modes in (("before", before), ("after", after)):
        concise, detailed = (set(modes[mode]["facts"]["covered"]) for mode in PROMPTS)
        result[label] = {
            "modes": {mode: {
                "covered": len(covered), "expected": len(facts),
                "fully_supported": modes[mode]["fully_supported"],
                "returned": len(modes[mode]["response"]["summary_items"]),
                "unsupported": modes[mode]["unsupported"],
                "lost_qualifications": modes[mode]["facts"]["lost_qualifications"],
                "omissions": describe(set(facts) - covered),
            } for mode, covered in (("concise", concise), ("detailed", detailed))},
            "additional_facts_in_detailed": describe(detailed - concise),
        }
    result["coverage_regressions"] = {
        mode: describe(set(before[mode]["facts"]["covered"]) - set(after[mode]["facts"]["covered"]))
        for mode in PROMPTS
    }
    return result


def regressions(http, db, document, first):
    census = upload(http, CENSUS)
    cell = ask(http, census, "According to Table B-5, what was 2023 post-tax income at the 10th percentile?")
    points = ask(http, census, PROMPTS["concise"])["summary_items"]
    nist = upload(http, NIST)
    definition = ask(http, nist, "What does hybrid cloud mean here?")
    denied = False
    try:
        http(citation_path(document, first), token=DocumentStore(db).create_user("nonowner"))
    except HTTPError as error:
        denied = error.code == 404
    return {
        "nist_definition_page_7": definition.get("definition_status") == "defined" and any(
            c["page"] == 7 and verified(http, nist, c) for c in definition["citations"]),
        "census_table_page_55": cell.get("table_cell", {}).get("value") == "18,780" and any(
            c["page"] == 55 and verified(http, census, c) for c in cell["citations"]),
        "census_qualification_page_56": any(
            c["page"] == 56 and "90 percent confidence level unless otherwise noted" in normalized(c["excerpt"])
            and verified(http, census, c) for point in points for c in point["citations"]),
        "nonowner_citation_denied": denied,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=("before", "after"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output path to preserve older checkpoints.")

    independent = read(INDEPENDENT)
    with TemporaryDirectory(prefix="summary-coverage-") as temp:
        db = Path(temp) / "summary.sqlite3"
        with reviewer(db) as http:
            held_out, document = evaluate(http, independent)
            result = {"stage": args.stage, "source": independent["source"], "independent": held_out}
            if args.stage == "after":
                development = read(FIXTURE)
                dev_after, _ = evaluate(http, development)
                dev_before = read(CHECKPOINTS / "phase17_summary_complete.json")["held_out"]
                held_before = read(CHECKPOINTS / "phase18_before.json")["independent"]
                first = held_out["concise"]["response"]["summary_items"][0]["citations"][0]
                result.update(development=dev_after, development_source=development["source"],
                              regressions=regressions(http, db, document, first),
                              comparison={"development": compare(development, dev_before, dev_after),
                                          "independent": compare(independent, held_before, held_out)})

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as report:
        json.dump(result, report, indent=2)
        report.write("\n")
    for name in ("development", "independent"):
        if name in result:
            for mode, values in result[name].items():
                print(name, mode, values["fully_supported"], values["unsupported"], values["facts"])
    print(result.get("regressions", {}))
    if not all(result.get("regressions", {}).values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
