import argparse
import json
import logging
import os
import re
import sqlite3
from dataclasses import asdict, is_dataclass
from functools import partial
from http import HTTPStatus
from pathlib import Path
from urllib.parse import unquote
from wsgiref.simple_server import WSGIRequestHandler, make_server

from backend.app.conversation import ConversationTurns
from backend.app.external import configured_topics, external_context, public_topic_request, wikipedia_lookup
from backend.app.extraction import extract_data, extract_findings, extract_resume
from backend.app.ingestion.document import ingest_pdf
from backend.app.ingestion.pdf_reader import DocumentError
from backend.app.review import resolve_citation, review_document
from backend.app.search.semantic import load_model
from backend.app.store import DocumentStore
from backend.app.summary import DETAIL_COUNT, FIVE, summarize_document
from backend.app.workspace import review_question


STATIC = Path(__file__).with_name("static")
ASSETS = {"/": ("index.html", "text/html"), "/app.js": ("app.js", "text/javascript"),
          "/styles.css": ("styles.css", "text/css")}
DOCUMENT_URL = re.compile(r"/api/documents/([0-9a-f]{64})(?:/(.*))?")
UPLOAD_LIMIT = 20 * 1024 * 1024
JSON_LIMIT = 64 * 1024


class RequestError(ValueError):
    def __init__(self, status, message):
        super().__init__(message)
        self.status = status


def read_body(environ, content_type, limit):
    if environ.get("CONTENT_TYPE", "").partition(";")[0] != content_type:
        raise RequestError(415, f"Expected {content_type}.")
    try:
        length = int(environ.get("CONTENT_LENGTH", ""))
    except ValueError:
        raise RequestError(411, "A valid content length is required.") from None
    if length > limit:
        raise RequestError(413, "Request exceeds the upload or input limit.")
    if length <= 0:
        raise RequestError(400, "Request body is empty.")
    body = environ["wsgi.input"].read(length)
    if len(body) != length:
        raise RequestError(400, "Request body is incomplete.")
    return body


def request_json(environ):
    try:
        data = json.loads(read_body(environ, "application/json", JSON_LIMIT))
    except (UnicodeError, json.JSONDecodeError, RecursionError):
        raise RequestError(400, "Expected valid JSON.") from None
    if not isinstance(data, dict):
        raise RequestError(400, "Expected a JSON object.")
    return data


def json_default(value):
    if is_dataclass(value) and not isinstance(value, type):
        return asdict(value)
    raise TypeError("Unsupported response value.")


def response(start, status, body, content_type="application/json", extra=()):
    if content_type == "application/json":
        body = json.dumps(body, default=json_default).encode("utf-8")
    start(f"{status} {HTTPStatus(status).phrase}", [
        ("Content-Type", content_type),
        ("Content-Length", str(len(body))),
        ("Cache-Control", "no-store"),
        ("X-Content-Type-Options", "nosniff"),
        ("Referrer-Policy", "no-referrer"),
        ("Cross-Origin-Resource-Policy", "same-origin"),
        ("Permissions-Policy", "camera=(), microphone=(), geolocation=()"),
        ("Content-Security-Policy",
         "default-src 'self'; frame-src blob:; object-src 'none'; "
         "base-uri 'none'; form-action 'self'; frame-ancestors 'none'"),
        *extra,
    ])
    return [body]


def upload_name(value):
    name = re.split(r"[/\\]", unquote(value))[-1].strip()[:180]
    return "".join(char for char in name if char.isprintable()) or "document.pdf"


def create_app(database_path, external_provider=None, semantic_model=None, trained_retriever=None,
               scan_preview=None, external_topics=None):
    store = DocumentStore(database_path)
    turns = ConversationTurns()

    def application(environ, start):
        method, path = environ["REQUEST_METHOD"], environ["PATH_INFO"]

        def send(status, body, content_type="application/json", extra=()):
            return response(start, status, body, content_type, extra)

        try:
            if method == "GET" and path in ASSETS:
                filename, content_type = ASSETS[path]
                return send(200, (STATIC / filename).read_bytes(), f"{content_type}; charset=utf-8")
            if method == "GET" and path == "/health":
                return send(200, {"status": "ok"})
            if method == "GET" and path == "/ready":
                try:
                    store.check_ready()
                except sqlite3.Error:
                    return send(503, {"status": "unavailable"})
                return send(200, {"status": "ready"})
            if not path.startswith("/api/"):
                raise RequestError(404, "Resource unavailable.")
            scheme, _, token = environ.get("HTTP_AUTHORIZATION", "").partition(" ")
            owner = store.owner_for_token(token) if scheme.casefold() == "bearer" and 1 <= len(token) <= 100 else None
            if owner is None:
                return send(401, {"error": "A valid access token is required."}, extra=[
                    ("WWW-Authenticate", 'Bearer realm="document-reviewer"'),
                ])
            if path == "/api/documents":
                if method == "GET":
                    return send(200, store.list(owner))
                if method == "POST":
                    original = read_body(environ, "application/pdf", UPLOAD_LIMIT)
                    document = ingest_pdf(original, upload_name(environ.get("HTTP_X_FILENAME", "")))
                    store.add(owner, document)
                    return send(201, {
                        "id": document.id,
                        "status": document.status,
                        "unavailable_pages": document.unavailable_pages,
                    })
            route = DOCUMENT_URL.fullmatch(path)
            if not route:
                raise RequestError(404, "Resource unavailable.")
            document_id, action = route.groups()
            row = store.get(owner, document_id)
            if not row:
                raise RequestError(404, "Document unavailable.")
            filename, original = row
            if method == "GET" and action == "download":
                return send(200, original, "application/pdf", [
                    ("Content-Disposition", 'attachment; filename="document.pdf"'),
                ])
            document = ingest_pdf(original, filename)
            if method == "GET" and action is None:
                metadata = {
                    "id": document.id, "filename": filename, "status": document.status,
                    "pages": [{"number": page.number, "status": page.status} for page in document.pages],
                }
                if scan_preview is not None:
                    metadata["ocr_preview"] = True
                return send(200, metadata)
            if method == "GET" and action and action.startswith("citations/"):
                citation = resolve_citation(document, action.removeprefix("citations/"))
                if not citation:
                    raise RequestError(404, "Citation unavailable.")
                return send(200, citation)
            if method == "GET" and action and action.startswith("pages/"):
                number = action.removeprefix("pages/")
                for page in document.pages:
                    if str(page.number) == number:
                        if scan_preview is not None and page.status != "readable":
                            return send(200, {**asdict(page), "ocr": scan_preview.read(original, page.number)})
                        return send(200, page)
                raise RequestError(404, "Page unavailable.")
            if method == "POST" and action == "review":
                data = request_json(environ)
                task = data.get("task")
                if not isinstance(task, str):
                    raise RequestError(400, "Choose a review task.")
                query = data.get("query")
                if task == "summary":
                    mode = data.get("mode", "concise")
                    count = data.get("count", DETAIL_COUNT if mode == "detailed" else FIVE)
                    result = summarize_document(document, count, mode)
                elif task == "extract":
                    result = extract_data(document, data.get("document_type", "auto"))
                elif task == "findings":
                    result = extract_findings(document)
                elif task == "resume":
                    result = extract_resume(document)
                else:
                    if not isinstance(query, str):
                        raise RequestError(400, "Enter a word, phrase, sentence, or question.")
                    if task == "question":
                        result = turns.followup(owner, document, query, data)
                        if result is None:
                            result = review_question(document, query, semantic_model, trained_retriever)
                    else:
                        result = review_document(document, task, query, semantic_model, trained_retriever)
                    if (data.get("external") is True and task in {"question", "definition"}
                            and result.get("status") in {"insufficient_evidence", "candidate_evidence"}
                            and not result.get("record_not_verified")
                            and not any(key in result for key in ("followup", "extraction_type", "match_pages", "summary_items"))):
                        topic = public_topic_request(" ".join(query.split()), result.get("term"))
                        result["web_context"] = external_context(topic, external_provider, external_topics)
                if task in {"question", "summary", "definition", "extract"}:
                    turns.remember(owner, document.id, result)
                return send(200, result)
            raise RequestError(404, "Resource unavailable.")
        except RequestError as error:
            return send(error.status, {"error": str(error)})
        except DocumentError as error:
            return send(422, {"error": str(error), "code": error.code})
        except ValueError as error:
            return send(400, {"error": str(error)})

    return application


class QuietHandler(WSGIRequestHandler):
    def log_request(self, code="-", size="-"):
        pass


def configured_app(database_path=None):
    path = database_path or Path(os.environ.get("REVIEWER_DATABASE") or "data/reviewer.sqlite3")
    # PDF parser warnings can include internal data from an uploaded document.
    logger = logging.getLogger("pypdf")
    if not logger.handlers:
        logger.addHandler(logging.NullHandler())
    logger.propagate = False
    user_agent = os.environ.get("REVIEWER_WIKI_USER_AGENT")
    provider = partial(wikipedia_lookup, user_agent=user_agent) if user_agent else None
    external_topics = configured_topics(os.environ.get("REVIEWER_WIKI_TOPICS"))
    checkpoint = os.environ.get("REVIEWER_SEMANTIC_CHECKPOINT")
    trained_config = os.environ.get("REVIEWER_TRAINED_RETRIEVER")
    ocr_checkpoint = os.environ.get("REVIEWER_OCR_CHECKPOINT")
    scan_preview = None
    if ocr_checkpoint:
        from backend.app.ingestion.ocr import ScanPreview
        scan_preview = ScanPreview(Path(ocr_checkpoint))
    if trained_config:
        if checkpoint:
            raise ValueError("Select one experimental retrieval checkpoint.")
        from backend.app.search.trained import TrainedRetriever
        return create_app(path, provider, trained_retriever=TrainedRetriever(Path(trained_config)),
                          scan_preview=scan_preview, external_topics=external_topics)
    model = load_model(checkpoint) if checkpoint else None
    return create_app(path, provider, model, scan_preview=scan_preview, external_topics=external_topics)


def main():
    parser = argparse.ArgumentParser(description="Run the local PDF reviewer.")
    parser.add_argument("--port", type=int, default=8000)
    default_database = Path(os.environ.get("REVIEWER_DATABASE") or "data/reviewer.sqlite3")
    parser.add_argument("--database", type=Path, default=default_database)
    operation = parser.add_mutually_exclusive_group()
    operation.add_argument("--create-user", metavar="USERNAME")
    operation.add_argument("--claim-legacy-for", metavar="USERNAME")
    args = parser.parse_args()
    if args.create_user is not None:
        if not re.fullmatch(r"[A-Za-z0-9_.-]{1,64}", args.create_user):
            parser.error("Username must be 1 to 64 letters, digits, underscores, dots, or dashes.")
        try:
            token = DocumentStore(args.database).create_user(args.create_user)
        except sqlite3.IntegrityError:
            parser.error("That username already exists.")
        print(token)
        return
    if args.claim_legacy_for:
        try:
            count = DocumentStore(args.database).claim_legacy(args.claim_legacy_for)
        except ValueError as error:
            parser.error(str(error))
        print(f"Assigned {count} legacy document(s).")
        return
    with make_server("127.0.0.1", args.port, configured_app(args.database),
                     handler_class=QuietHandler) as server:
        print(f"Document reviewer at http://127.0.0.1:{server.server_port}", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()

