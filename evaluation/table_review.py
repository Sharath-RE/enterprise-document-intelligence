"""Evaluate verified table values using the signed-in review endpoint."""
import argparse
import json
from collections import Counter
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import quote

from evaluation.representative import normalized, reviewer


FIXTURE = Path(__file__).with_name("table_cases.json")


def evaluate(record, request):
    file = Path(record["path"])
    pdf = file.read_bytes()
    if sha256(pdf).hexdigest() != record["sha256"]:
        raise ValueError(f"Unexpected source revision for {file}")
    upload = request("/api/documents", pdf, "application/pdf", file.name)
    route = "/api/documents/" + upload["id"]
    excerpts = {}
    output = []

    def resolves(citation):
        path = route + "/citations/" + quote(citation["passage_id"], safe="")
        if path not in excerpts:
            excerpts[path] = request(path)
        actual = excerpts[path]
        return (actual["document_id"] == upload["id"] and actual["page"] == citation["page"]
                and normalized(citation["excerpt"]) in normalized(actual["excerpt"]))

    for case in record["cases"]:
        response = request(route + "/review", json.dumps(dict(task="question", query=case["query"])).encode())
        expected = case["expected"]
        cell = response.get("table_cell")
        citations = response["citations"]
        verified = []
        if not (cell or response.get("answer")):
            verdict = "abstention"
        else:
            verified = [citation["page"] for citation in citations if resolves(citation)]
            notes = [(note["marker"], note["page"], normalized(note["text"])) for note in (cell or {}).get("footnotes", [])]
            correct = bool(cell and expected and all(cell.get(field) == expected[field]
                           for field in ("value", "row_label", "column_heading", "unit", "page"))
                           and expected["page"] in verified
                           and len(notes) == len(expected["notes"])
                           and all(page in verified and any(
                               marker == actual_marker and page == actual_page and normalized(snippet) in text
                               for actual_marker, actual_page, text in notes
                           ) for marker, page, snippet in expected["notes"]))
            verdict = "correct_cited" if correct else "wrong_cell"
        output.append({**case, "outcome": verdict, "verified_citation_pages": verified,
                       "reason_matches": case.get("reason", "") in response["message"], "response": response})

    counts = Counter(item["outcome"] for item in output)
    return {"source": record["source"], "sha256": record["sha256"],
            "counts": {key: counts[key] for key in ("correct_cited", "wrong_cell", "abstention")},
            "expected_abstentions": sum(item["expected"] is None for item in output),
            "cases": output}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new report path so the earlier checkpoint is preserved.")
    records = json.loads(FIXTURE.read_text(encoding="utf-8"))
    with TemporaryDirectory(prefix="table-review-") as temporary:
        with reviewer(Path(temporary) / "evaluation.sqlite3") as request:
            results = {}
            for record in records:
                results[record["id"]] = evaluate(record, request)
                print(record["id"], results[record["id"]]["counts"], flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

