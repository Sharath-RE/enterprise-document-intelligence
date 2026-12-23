"""Run the frozen measurement questions over the default signed-in reviewer."""
import argparse
import json
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from evaluation.representative import reviewer
from evaluation.summary_coverage import ask, read, upload, verified
from evaluation.summary_review import normalized


FIXTURE = Path(__file__).with_name("measurement_transfer_cases.json")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new checkpoint path.")
    fixture = read(FIXTURE)
    source = fixture["source"]
    pdf = Path(source["path"])
    if sha256(pdf.read_bytes()).hexdigest() != source["sha256"]:
        raise ValueError("The fixture PDF differs from its frozen revision.")

    rows = []
    with TemporaryDirectory(prefix="measurement-transfer-") as temp:
        with reviewer(Path(temp) / "review.sqlite3") as http:
            document = upload(http, pdf)
            for case in fixture["cases"]:
                evidence = case["expected"] or case["distractor"]
                page = http(f"{document}/pages/{evidence['page']}")
                if normalized(evidence["excerpt"]) not in normalized(page["text"]):
                    raise ValueError(f"Frozen excerpt missing on the declared page for {case['id']}.")
                reply = ask(http, document, case["query"])
                checks = [
                    {"page": cite["page"], "opened_and_matched": verified(http, document, cite)}
                    for cite in reply["citations"]
                ]
                expected = case["expected"]
                answer = reply.get("answer")
                supported = False
                if expected:
                    anchors = [normalized(expected["excerpt"])]
                    if expected.get("qualifier_anchor"):
                        anchors.append(normalized(expected["qualifier_anchor"]))
                    supported = (reply["status"] == "supported_answer"
                                 and all(anchor in normalized(answer or "") for anchor in anchors)
                                 and any(check["opened_and_matched"] and cite["page"] == expected["page"]
                                         and all(anchor in normalized(cite["excerpt"]) for anchor in anchors)
                                         for cite, check in zip(reply["citations"], checks)))
                rows.append({
                    **case, "response": reply, "citation_checks": checks,
                    "supported_answer": supported,
                    "withheld_answer": not bool(answer),
                    "asserted_unsupported_answer": bool(answer) and not supported,
                })

    available = [row for row in rows if row["expected"]]
    missing = [row for row in rows if row["expected"] is None]
    counts = {
        "supported_answers": sum(row["supported_answer"] for row in available),
        "answerable_total": len(available),
        "answerable_abstentions": sum(row["response"]["status"] == "insufficient_evidence" for row in available),
        "missing_with_answer_withheld": sum(row["withheld_answer"] for row in missing),
        "missing_total": len(missing),
        "missing_abstentions": sum(row["response"]["status"] == "insufficient_evidence" for row in missing),
        "missing_wrong_answers": sum(row["asserted_unsupported_answer"] for row in missing),
        "unsupported_claims": sum(row["asserted_unsupported_answer"] for row in rows),
        "related_excerpt_only": sum(row["withheld_answer"] and bool(row["response"]["citations"]) for row in rows),
        "citations_opened_and_matched": sum(check["opened_and_matched"] for row in rows for check in row["citation_checks"]),
        "citations_total": sum(len(row["citation_checks"]) for row in rows),
    }
    with args.output.open("x", encoding="utf-8") as output:
        json.dump({"source": source, "counts": counts, "cases": rows}, output, indent=2)
        output.write("\n")
    for row in rows:
        print(row["id"], row["response"]["status"], row["citation_checks"])
    print(counts)


if __name__ == "__main__":
    main()
