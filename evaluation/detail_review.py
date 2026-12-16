"""Score requested detail and physical citation pages independently over HTTP."""
import argparse
import json
from collections import Counter
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from evaluation.representative import reviewer
from evaluation.summary_coverage import read, upload, verified
from evaluation.summary_review import normalized


FIXTURE = Path(__file__).with_name("detail_cases.json")


def ask(http, route, query, previous=None):
    payload = {"task": "question", "query": query}
    if previous:
        payload["previous_turn"] = previous
    return http(route + "/review", json.dumps(payload).encode())


def score(http, route, case, reply):
    citations = reply.get("citations", [])
    if case.get("count_absent"):
        message = normalized(reply.get("message") or "")
        return {"count_abstention": (reply["status"] == "insufficient_evidence"
                                    and not reply.get("answer") and not citations
                                    and "count" in message and "readable text" in message)}
    anchors = [normalized(case[key]) for key in ("anchor", "additional_anchor") if key in case]
    supported = (reply["status"] == "supported_answer"
                 and all(anchor in normalized(reply.get("answer", "")) for anchor in anchors)
                 and any(all(anchor in normalized(c["excerpt"]) for anchor in anchors)
                         and verified(http, route, c) for c in citations))
    pages_correct = bool(citations) and all(c["page"] == case["page"] for c in citations)
    return {"answer_supported": supported, "citation_page_correct": pages_correct}


def evaluate(http, routes, fixture):
    results, counts = [], Counter()
    for case in fixture["cases"]:
        route = routes[case["source"]]
        reply = ask(http, route, case["query"])
        checks = score(http, route, case, reply)
        record = {"expected": case, "reply": reply, "checks": checks}
        if case.get("followup"):
            followup = ask(http, route, "Where does it say that?", reply.get("turn_id"))
            record["followup"] = followup
            if case.get("count_absent"):
                checks["previous_abstention"] = (followup.get("followup") == "previous_abstention"
                                                 and not followup.get("citations") and not followup.get("answer"))
            else:
                checked = score(http, route, case, followup)
                checks.update({"followup_" + key: value for key, value in checked.items()})
                checks["followup_same_evidence"] = (followup.get("followup") == "source"
                                                    and followup.get("citations") == reply.get("citations"))
        for label, passed in checks.items():
            counts[label + "_total"] += 1
            counts[label] += passed
        results.append(record)
    return results, dict(counts)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output path.")
    fixture = read(FIXTURE)
    sources = {key: Path(source["path"]) for key, source in fixture["sources"].items()}
    for key, pdf in sources.items():
        if sha256(pdf.read_bytes()).hexdigest() != fixture["sources"][key]["sha256"]:
            raise ValueError(f"PDF differs from its frozen revision: {pdf}")
    with TemporaryDirectory(prefix="detail-eval-") as temp, reviewer(Path(temp) / "review.sqlite3") as http:
        routes = {key: upload(http, pdf) for key, pdf in sources.items()}
        results, counts = evaluate(http, routes, fixture)
    report = {"sources": fixture["sources"], "cases": results, "counts": counts}
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(report, output, indent=2)
        output.write("\n")
    for record in results:
        print(record["expected"]["id"], record["reply"]["status"], record["checks"])
    print(counts)


if __name__ == "__main__":
    main()
