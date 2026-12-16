"""Evaluate document definitions through the authenticated local reviewer route."""
import argparse
import json
from collections import Counter
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.error import HTTPError
from urllib.parse import quote

from pypdf import PdfWriter

from backend.app.store import DocumentStore
from evaluation.representative import normalized, reviewer


FIXTURE = Path(__file__).with_name("definition_cases.json")
NIST = Path("data/representative/nist-cloud.pdf")
INTERVIEW = Path("AI_Engineer_Interview_Question_Bank_India.pdf")


def request_question(http, route, case):
    body = dict(task="question", query=case["query"], external=case.get("external", False))
    result = http(route + "/review", json.dumps(body).encode())
    resolved = []
    for cite in result["citations"]:
        target = http(route + "/citations/" + quote(cite["passage_id"], safe=""))
        resolved.append(target["document_id"] == cite["document_id"]
                        and target["page"] == cite["page"]
                        and normalized(cite["excerpt"]) in normalized(target["excerpt"]))
    return {**case, "response": result, "verified_citations": resolved}


def outcome(item):
    response = item["response"]
    expected, actual = item["expected"], response.get("definition_status")
    if actual == "defined" and expected != "defined":
        return "false_pdf_definition"
    if actual == expected == "defined":
        answer = normalized(response.get("answer", ""))
        if (response["citations"] and all(item["verified_citations"])
                and [cite["page"] for cite in response["citations"]] == item["pages"]
                and all(normalized(anchor) in answer for anchor in item["anchors"])):
            return "correct_cited_definition"
    if actual == expected == "mentioned":
        if ([cite["page"] for cite in response["citations"]] == item["pages"]
                and all(item["verified_citations"]) and "answer" not in response):
            return "correct_mention_only"
    if actual == expected and actual in {"absent", "unreadable"}:
        if ("answer" not in response and not response["citations"]
                and response["term"].casefold() == item["term"].casefold()
                and response["searched_pages"] == item["searched_pages"]
                and response["unavailable_pages"] == item.get("unavailable_pages", [])):
            return "correct_absence_or_unreadable"
    return "other_failure"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new checkpoint path to preserve earlier reports.")
    fixture = json.loads(FIXTURE.read_text(encoding="utf-8"))
    source = fixture["source"]
    pdf = Path(source["path"]).read_bytes()
    if sha256(pdf).hexdigest() != source["sha256"]:
        raise ValueError("Held-out PDF does not match the frozen revision.")

    calls = []

    def provider(topic):
        calls.append(topic)
        return [{"title": topic, "provider": "English Wikipedia",
                 "url": "https://en.wikipedia.org/wiki/Information_retrieval"}]

    with TemporaryDirectory(prefix="definition-evaluation-") as directory:
        database = Path(directory) / "evaluation.sqlite3"
        with reviewer(database, external_provider=provider) as http:
            def upload(original, filename):
                data = http("/api/documents", original, "application/pdf", quote(filename))
                return "/api/documents/" + data["id"], http("/api/documents/" + data["id"])

            public, metadata = upload(pdf, Path(source["path"]).name)
            readable = [page["number"] for page in metadata["pages"] if page["status"] == "readable"]
            unavailable = [page["number"] for page in metadata["pages"] if page["status"] != "readable"]
            holdout = [request_question(http, public, dict(case, searched_pages=readable,
                                                          unavailable_pages=unavailable))
                       for case in fixture["cases"]]
            for item in holdout:
                item["outcome"] = outcome(item)

            nist, _ = upload(NIST.read_bytes(), "nist-cloud.pdf")
            interview, _ = upload(INTERVIEW.read_bytes(), INTERVIEW.name)
            nist_case = {
                "id": "nist-inline-definition", "query": "What does hybrid cloud mean here?",
                "expected": "defined", "pages": [7],
                "anchors": ["two or more distinct", "remain unique entities",
                            "standardized or proprietary", "data and application portability"],
            }
            mention = {"id": "interview-mention", "query": "What does hybrid search mean here?",
                       "expected": "mentioned", "pages": [12]}
            development = [
                request_question(http, nist, nist_case),
                request_question(http, interview, mention),
                request_question(http, interview, dict(mention, id="interview-opt-in", external=True)),
            ]
            opt_in_verified = (
                "web_context" not in development[1]["response"]
                and development[2]["response"].get("web_context", {}).get("status") == "found"
                and calls == ["Information retrieval"]
            )

            # A nonextractable physical page precedes the readable public control.
            mixed = PdfWriter()
            mixed.add_blank_page(612, 792)
            mixed.append(BytesIO(NIST.read_bytes()))
            buffer = BytesIO()
            mixed.write(buffer)
            partial, pages = upload(buffer.getvalue(), "mixed-control.pdf")
            development.append(request_question(http, partial, {
                "id": "mixed-absence", "query": "What does xylophone tuning mean here?",
                "expected": "absent", "term": "xylophone tuning",
                "searched_pages": [p["number"] for p in pages["pages"] if p["status"] == "readable"],
                "unavailable_pages": [1],
            }))
            for item in development:
                item["outcome"] = outcome(item)
            citation = development[0]["response"]["citations"][0]
            target = nist + "/citations/" + quote(citation["passage_id"], safe="")
            other = DocumentStore(database).create_user("non-owner")
            try:
                http(target, token=other)
            except HTTPError as error:
                denied = error.code == 404
            else:
                denied = False

            census, _ = upload(Path("data/representative/census-income.pdf").read_bytes(), "census-income.pdf")
            regression = request_question(http, census, {
                "id": "census-table-regression",
                "query": "According to Table B-5, what was 2023 post-tax income at the 10th percentile?",
            })
            cell = regression["response"].get("table_cell", {})
            regression["passed"] = (cell.get("value") == "18,780" and cell.get("page") == 55
                                    and bool(regression["verified_citations"])
                                    and all(regression["verified_citations"]))

    counts = Counter(item["outcome"] for item in holdout)
    report = {
        "source": source, "holdout": holdout, "development_controls": development,
        "held_out_counts": {key: counts[key] for key in (
            "correct_cited_definition", "false_pdf_definition", "correct_mention_only",
            "correct_absence_or_unreadable", "other_failure",
        )},
        "provider_check": {"kind": "recording test double", "calls": calls, "passed": opt_in_verified},
        "nonowner_citation_denied": denied, "table_regression": regression,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(report, file, indent=2, ensure_ascii=False)
        file.write("\n")
    print("Held-out results:", report["held_out_counts"], flush=True)
    print("Development:", [(item["id"], item["outcome"]) for item in development], flush=True)


if __name__ == "__main__":
    main()

