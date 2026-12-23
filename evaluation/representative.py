"""Measure the normal reviewer over authenticated loopback HTTP."""
import argparse
import json
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
from urllib.parse import quote
from urllib.request import Request, urlopen
from wsgiref.simple_server import make_server

from backend.app.server import QuietHandler, create_app
from backend.app.store import DocumentStore


MANIFEST = Path(__file__).with_name("representative_cases.json")


def normalized(text):
    return " ".join(text.casefold().split())


def contains(text, terms):
    return all(normalized(term) in normalized(text) for term in terms)


@contextmanager
def reviewer(database, external_provider=None, *, app=None):
    if app is None:
        app = create_app(database, external_provider=external_provider)
    token = DocumentStore(database).create_user("evaluation")
    with make_server("127.0.0.1", 0, app, handler_class=QuietHandler) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()

        def request(route, body=None, content_type="application/json", filename="", token=token):
            url = f"http://127.0.0.1:{server.server_port}" + route
            headers = {"Authorization": "Bearer " + token, "Content-Type": content_type, "X-Filename": filename}
            with urlopen(Request(url, body, headers), timeout=90) as result:
                return json.load(result)

        try:
            yield request
        finally:
            server.shutdown()
            thread.join()


def evaluate_document(record, request):
    pdf = Path(record["path"])
    original = pdf.read_bytes()
    digest = sha256(original).hexdigest()
    if digest != record["sha256"]:
        raise ValueError(f"Unexpected bytes in {pdf}; verify ground truth before relabeling.")
    uploaded = request("/api/documents", original, "application/pdf", pdf.name)
    route = "/api/documents/" + uploaded["id"]
    metadata = request(route)
    page_cache = {}

    def page_text(page):
        if page not in page_cache:
            page_cache[page] = request(f"{route}/pages/{page}")["text"]
        return page_cache[page]

    def quoted_correctly(citation):
        if citation["document_id"] != digest:
            return False
        if citation["passage_id"].endswith(":table"):
            id_ = quote(citation["passage_id"], safe="")
            target = request(f"{route}/citations/{id_}")
            return (target["document_id"] == digest and target["page"] == citation["page"]
                    and normalized(citation["excerpt"]) in normalized(target["excerpt"]))
        return normalized(citation["excerpt"]) in normalized(page_text(citation["page"]))

    def review(task, **params):
        return request(route + "/review", json.dumps(dict(task=task, **params)).encode())

    cases = []
    for case in record["cases"]:
        expected = case["expected"]
        if expected and not contains(page_text(expected["page"]), expected["anchors"]):
            raise ValueError(f"The declared reference is absent for {case['id']}.")
        response = review("question", query=case["query"])
        citations = response["citations"]
        # On older reviewer versions the only retrieved passages are the displayed citations.
        retrieved = response.get("related_passages", citations)
        quote_checks = [quoted_correctly(citation) for citation in citations]
        retrieval_hit = any(
            item["page"] == expected["page"] and contains(item["excerpt"], expected["anchors"])
            for item in retrieved
        ) if expected else None
        answer = response.get("answer")
        asserted = bool(answer)
        page_supports_answer = bool(expected and asserted
            and contains(answer, expected["answer_phrases"])
            and any(correct and citation["page"] == expected["page"]
                    and contains(citation["excerpt"], expected["anchors"])
                    for citation, correct in zip(citations, quote_checks)))
        cases.append({
            **case, "received_candidate": bool(retrieved), "retrieval_hit": retrieval_hit,
            "asserted_answer": asserted, "cited_page_supports_answer": page_supports_answer,
            "displayed_citations_resolve_on_page": quote_checks,
            "response": response,
        })

    probes = []
    for probe in record.get("probes", []):
        task = probe["task"]
        response = review(task, **probe.get("params", {}))
        items = response["points" if task == "summary" else "findings"]
        probes.append({
            **probe, "selected_pages": [item["page"] for item in items],
            "every_excerpt_matches_page": all(quoted_correctly(item) for item in items),
            "reference_present": any(item["page"] == probe["page"]
                                     and contains(item["excerpt"], probe["anchors"]) for item in items),
            "response": response,
        })
    return {"source": record["source"], "split": record["split"], "sha256": digest,
            "pages": len(metadata["pages"]), "unavailable_pages": uploaded["unavailable_pages"],
            "cases": cases, "probes": probes}


def metrics(documents):
    cases = [case for document in documents for case in document["cases"]]
    answerable = [case for case in cases if case["expected"]]
    missing = [case for case in cases if not case["expected"]]
    return {
        "answerable": len(answerable), "missing": len(missing),
        "retrieval_hits": sum(case["retrieval_hit"] for case in answerable),
        "supported_answers": sum(case["cited_page_supports_answer"] for case in answerable),
        "unnecessary_abstentions": sum(
            case["response"]["status"] == "insufficient_evidence" for case in answerable
        ),
        "candidate_only_answerable": sum(
            case["response"]["status"] == "candidate_evidence" for case in answerable
        ),
        "incorrect_missing_answers": sum(case["asserted_answer"] for case in missing),
        "missing_with_candidates": sum(case["received_candidate"] for case in missing),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--probes-only", action="store_true", help="Run only summary and findings probes.")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new report path so the earlier checkpoint is preserved.")
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    if args.probes_only:
        manifest = [dict(record, cases=[]) for record in manifest if record.get("probes")]
    with TemporaryDirectory(prefix="representative-review-") as directory:
        with reviewer(Path(directory) / "evaluation.sqlite3") as request:
            documents = []
            for record in manifest:
                document = evaluate_document(record, request)
                documents.append(document)
                print(record["id"], document["pages"], metrics([document]), flush=True)
    report = {} if args.probes_only else {
        split: metrics([doc for doc in documents if doc["split"] == split])
        for split in sorted({record["split"] for record in manifest})
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    mode = "probes_only" if args.probes_only else "full"
    temporary.write_text(json.dumps({"mode": mode, "metrics": report, "documents": documents}, indent=2) + "\n",
                         encoding="utf-8")
    temporary.replace(args.output)
    print(json.dumps(report))


if __name__ == "__main__":
    main()

