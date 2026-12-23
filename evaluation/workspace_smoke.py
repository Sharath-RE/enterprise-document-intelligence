"""Check Waitress startup, sign-in, PDF review and persistence across a restart."""
import argparse
import json
import os
from pathlib import Path
from shutil import which
import socket
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import monotonic, sleep
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import Request, urlopen
from uuid import uuid4

from tests.pdf_fixture import make_pdf


def available_port():
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        return listener.getsockname()[1]


def check(port, token, restart):
    def request(path, body=None, *, expected=200, authenticated=True, kind="application/json"):
        headers = {"Content-Type": kind, "X-Filename": "inventory.pdf"}
        if authenticated:
            headers["Authorization"] = "Bearer " + token
        try:
            with urlopen(Request(f"http://127.0.0.1:{port}" + path, body, headers), timeout=8) as response:
                assert response.status == expected
                return response.read()
        except HTTPError as error:
            assert error.code == expected, (error.code, expected)
            return error.read()

    def ready():
        deadline = monotonic() + 25
        while monotonic() < deadline:
            try:
                assert json.loads(request("/ready", authenticated=False))["status"] == "ready"
                return
            except URLError:
                sleep(0.2)
        raise RuntimeError("Waitress never became ready.")

    ready()
    assert json.loads(request("/health", authenticated=False))["status"] == "ok"
    assert b'id="pdf-preview"' in request("/", authenticated=False)
    request("/api/documents", expected=401, authenticated=False)
    source = "The program includes twelve cabinets."
    pdf = make_pdf("Inventory reference.", source)
    document = json.loads(request("/api/documents", pdf, expected=201, kind="application/pdf"))
    route = "/api/documents/" + document["id"]

    def review():
        assert request(route + "/download") == pdf
        payload = json.dumps({"task": "question", "query": "How many cabinets are listed?"}).encode()
        reply = json.loads(request(route + "/review", payload))
        assert reply["status"] == "supported_answer" and reply["answer"] == source
        citation = reply["citations"][0]
        opened = json.loads(request(route + "/citations/" + quote(citation["passage_id"], safe="")))
        assert opened["page"] == 2 and source in opened["excerpt"]
    review()
    restart()
    ready()
    review()
    assert json.loads(request("/api/documents"))[0]["id"] == document["id"]
    return {"health_ready": True, "anonymous_status": 401, "authenticated_review": True,
            "citation_physical_page": 2, "same_pdf_and_account_after_restart": True}


def run_local():
    with TemporaryDirectory(prefix="reviewer-waitress-") as temp:
        port = available_port()
        env = dict(os.environ, REVIEWER_DATABASE=str(Path(temp) / "review.sqlite3"),
                   REVIEWER_SEMANTIC_CHECKPOINT="", REVIEWER_TRAINED_RETRIEVER="", REVIEWER_OCR_CHECKPOINT="")
        token = subprocess.check_output(
            [sys.executable, "-m", "backend.app.server", "--create-user", "smoke"], env=env, text=True).strip()
        # Windows venv launchers can leave the actual server alive if the launcher is killed.
        # EOF reaches the server process itself and lets the launcher reap it.
        runner = (
            "import os, sys; from threading import Thread; from waitress.runner import run; "
            "Thread(target=lambda: (sys.stdin.buffer.read(), os._exit(0)), daemon=True).start(); run()"
        )
        command = [sys.executable, "-c", runner,
                   f"--listen=127.0.0.1:{port}", "--max-request-body-size=20971520",
                   "--call", "backend.app.server:configured_app"]
        with (Path(temp) / "waitress.log").open("w", encoding="utf-8") as log:
            def start():
                return subprocess.Popen(command, env=env, stdin=subprocess.PIPE, stdout=log, stderr=log)

            def stop(process):
                process.stdin.close()
                process.wait(timeout=10)

            process = start()

            def restart():
                nonlocal process
                stop(process)
                process = start()

            try:
                return check(port, token, restart)
            finally:
                stop(process)


def run_compose():
    port = available_port()
    command = ["docker", "compose", "-p", "reviewer-smoke-" + uuid4().hex[:10]]
    env = dict(os.environ, REVIEWER_PORT=str(port))

    def compose(*args):
        return subprocess.check_output([*command, *args], env=env, text=True)

    compose("build", "reviewer")
    try:
        token = compose("run", "--rm", "reviewer", "python", "-m", "backend.app.server",
                        "--create-user", "smoke").strip()
        compose("up", "-d", "--wait")
        return check(port, token, lambda: compose("up", "-d", "--force-recreate", "--wait"))
    finally:
        compose("down", "--volumes")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compose", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output path.")
    if args.compose and which("docker") is None:
        parser.error("Docker CLI is unavailable. Compose verification needs a running Docker engine.")
    report = {"mode": "compose" if args.compose else "host_waitress",
              **(run_compose() if args.compose else run_local())}
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(report, output, indent=2)
        output.write("\n")
    print(report)


if __name__ == "__main__":
    main()
