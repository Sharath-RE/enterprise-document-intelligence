# Enterprise Document Intelligence

I built this project to review PDFs locally and check answers against the page they came from. A user can upload a document, ask a question, search for an exact phrase, or extract structured fields.

The application runs on one computer or a private server. Its normal question and answer path does not call a hosted AI service. The current reviewer uses BM25 retrieval and extractive or template-based answer logic. It does not use a generative language model.

## What it does

- **Ask a question** routes requests to factual Q&A, summaries, definitions, explanations, document searches, or structured extraction.
- **Find word or phrase** reports case-insensitive matches in readable text, with a total count and counts by physical page.
- **Extract data** provides résumé, blood-report, and general-document profiles. Résumés include identity, skills, education, and experience. Blood reports include test names, recorded values, units, and printed ranges. General extraction can include labeled values, dates, amounts, table cells, and findings.
- Answers, summary points, extracted fields, and search excerpts can include citations. Selecting one checks access again and opens the cited physical page.
- Follow-up questions use the current selected document and signed-in owner. Switching documents or signing out clears the browser conversation.
- If a page has no extractable text, the reviewer marks it unavailable. It does not treat an unreadable page as proof that a fact is absent.
- External background is optional. An administrator can configure an allowlist of public Wikipedia topics. The user must opt in, and the application sends only the mapped article title to Wikipedia. It does not send the PDF or the user's question.

## How a PDF becomes a cited answer

1. The browser uploads the PDF to the local Python application. SQLite stores the original bytes with the account that uploaded them.
2. The application reads the stored PDF with pypdf. It extracts text page by page and keeps each physical page number.
3. The request router selects a task. Ordinary factual questions use the local BM25 ranker. Phrase search scans readable page text. Summaries, definitions, and structured extraction use the existing local extraction and template code.
4. Answer rules check that a requested fact is present in the evidence. If the detail cannot be verified, the reviewer reports insufficient evidence and may show related passages separately.
5. The citation contains the document and physical page. The citation route checks the signed-in owner before returning its excerpt. The browser uses the citation to open the corresponding page in its PDF preview.

~~~mermaid
flowchart TD
    Browser[Browser workspace] -->|Bearer token and PDF| API[Python WSGI application]
    API --> Owner[Owner check]
    Owner --> Store[(SQLite: account and original PDF)]
    Store --> Reader[pypdf page extraction]
    Reader --> Router[Task routing]
    Router --> BM25[BM25 question retrieval]
    Router --> Phrase[Literal phrase search]
    Router --> Extract[Summary and structured extraction]
    BM25 --> Verify[Local evidence checks]
    Phrase --> Verify
    Extract --> Verify
    Verify --> Cite[Owner-checked physical-page citation]
    Cite --> Browser
    Router -. user opt-in and configured topic only .-> Wiki[Wikipedia]
~~~

## Technology

- Python 3.11
- pypdf for readable PDF text
- SQLite for accounts and uploaded PDF bytes
- A small local BM25 implementation for passage retrieval
- HTML, CSS, and JavaScript for the browser interface
- Waitress for the optional WSGI deployment package
- PyTorch for optional training and model experiments only

The application does not need a database server, pretrained model, paid API, or cloud account. The experimental semantic retriever and scanned-page preview are disabled unless configured. Their results do not replace the default evidence checks.

## Install on Windows

Install Python 3.11, open PowerShell in the project directory, then run:

~~~powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
~~~

## Install on Linux

Install Python 3.11 and its venv package, then run:

~~~bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
~~~

## Create an account and run the app

Create the first local account:

~~~console
python -m backend.app.server --create-user reader1
~~~

The command prints a random bearer token once. Copy it into a password manager or another private location. The database stores a SHA-256 digest rather than the token itself. Do not paste the token into an issue, commit it, or include it in a screenshot.

Start the application:

~~~console
python -m backend.app.server
~~~

Open http://127.0.0.1:8000, sign in with the token, and upload a PDF. The default database is data/reviewer.sqlite3. Override it with REVIEWER_DATABASE or the server's --database option. The Python entry point binds to loopback and uses the standard-library WSGI server for local use.

## Optional settings

| Setting | Purpose |
| --- | --- |
| REVIEWER_DATABASE | SQLite database path. |
| REVIEWER_WIKI_USER_AGENT | Enables the Wikipedia provider when set to an identifying user agent that follows Wikipedia's access guidance. |
| REVIEWER_WIKI_TOPICS | JSON object mapping allowed user-facing topic names to Wikipedia article titles. Only configured titles can be sent. |
| REVIEWER_SEMANTIC_CHECKPOINT | Selects the earlier experimental local retrieval checkpoint. |
| REVIEWER_TRAINED_RETRIEVER | Selects the later experimental local retrieval configuration. Do not set this together with the preceding retrieval setting. |
| REVIEWER_OCR_CHECKPOINT | Enables the experimental scanned-page preview. Its tentative OCR text is not used in answers or citations. |
| REVIEWER_PORT | Host port for the optional Compose setup. |

No external lookup is performed unless the user opts in and the provider and topic allowlist are configured. External context is labeled separately from PDF evidence. The normal document review stays local.

The OCR preview also needs the optional PyTorch, Pillow, and pypdfium2 packages, plus a local checkpoint. See the [training guide](training/README.md#experimental-scanned-page-preview) for those extra dependencies.

## Run tests

The application dependency is in requirements.txt. The complete unit suite also tests optional PyTorch components. Install its test dependencies and run:

~~~console
python -m pip install -r requirements-test.txt
python -m unittest discover -s tests -v
~~~

Tests build synthetic PDFs in temporary directories. They do not need the local uploads, private PDFs, checkpoints, or databases. The public GitHub Actions workflow runs this command on Python 3.11 for pull requests and pushes to main.

## Evaluation

The repository includes a small authored synthetic retrieval pilot. In its 12 answerable test questions, BM25 placed the expected passage first for 10, the randomly initialized semantic pilot for 10, and their hybrid for 12. The hybrid also retrieved a candidate for 4 of 5 questions whose requested information was missing. This measures passage ranking on a small synthetic set. It does not measure supported answers or citation accuracy, so BM25 remains the default. The larger PDF scorecards use local PDFs and datasets that are not included here.

## Optional Waitress and Compose

The default Python command is intended for local use. For a local Waitress process, install requirements-deploy.txt and run:

~~~console
python -m pip install -r requirements-deploy.txt
waitress-serve --listen=127.0.0.1:8000 --call backend.app.server:configured_app
~~~

Docker Compose is also provided, but it is not required. It runs Waitress as an unprivileged container user, stores the SQLite file in a named volume, exposes the host port on loopback, and has a readiness health check:

~~~console
docker compose up --build
~~~

With the service running, create an account in a one-off container that uses the same persistent volume:

~~~console
docker compose run --rm reviewer python -m backend.app.server --create-user reader1
~~~

The command prints the token in that terminal. Keep it private.

Use a TLS-terminating proxy and a restricted network before exposing any instance beyond a trusted local network. The application does not configure TLS.

## Screenshots

Screenshots are not included yet. Add reviewed screenshots here after capturing the current application without real documents, account tokens, or personal information.

**Screenshot placeholder:** desktop review workspace.

**Screenshot placeholder:** narrow-screen review workspace.

## Limitations

- Text extraction does not perform reliable OCR. Scanned pages are marked unreadable. The optional OCR preview is experimental and is not evidence for answers.
- Complex tables, multi-sentence reasoning, and facts spread across distant passages can be missed. A related excerpt is not by itself a verified answer.
- Résumé and blood-report extraction uses local rules and layout heuristics. Review every extracted field against its citation.
- Summaries and explanations are extractive or template-based. There is no trained generative model in the normal answer path.
- The custom retrieval and OCR experiments did not meet the project's gates for default use. No model-quality claim is made here.
- There is no account recovery, token revocation UI, rate limiter, document deletion workflow, encrypted-at-rest database, or built-in TLS.
- A request body is limited to 20 MiB for PDFs and 64 KiB for JSON. These limits do not protect the app from every parser or resource-exhaustion attack.
- Evaluation datasets, public-document downloads, private PDFs, checkpoints, and result reports are local files ignored by Git. A clean clone cannot reproduce evaluations that depend on those assets.

## Security and privacy

The app authenticates API requests with bearer tokens and scopes document reads and citations to the owner. The browser keeps the token in memory and does not save it to local storage. API responses include restrictive browser security headers. SQLite and PDF contents remain on the configured host unless an administrator enables external lookup.

The default app uses plain HTTP on loopback. Do not expose it to an untrusted network without a TLS proxy and additional deployment review. Host account permissions, backups, malware, and access to the SQLite file are outside the application's protection. Avoid sharing real PDFs, personal details, or tokens in bug reports.

For a vulnerability, do not post details in a public issue. Use GitHub's private vulnerability reporting if it is enabled. No separate private security contact is currently documented; if private reporting is unavailable, ask the repository maintainer for a private disclosure route without posting technical details publicly.

## Roadmap

These are future improvements, not completed features:

- More reliable OCR for scanned PDFs
- Better table extraction and row/column validation
- Multi-sentence evidence reasoning
- Reproducible retrieval evaluation on newly reserved documents
- Additional document formats
- Accessibility testing and improvements
- Performance and resource-limit testing

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for setup, tests, and pull request guidance. Use the bug and feature issue templates when opening an issue. Do not attach private documents or credentials.

## Licence

There is no LICENSE file yet. MIT is a possible default, but the maintainer must first confirm the right to license all included code and choose the copyright holder. Until a licence is added, this repository does not state permission to reuse or redistribute its contents.

## Acknowledgements

This project uses [pypdf](https://pypi.org/project/pypdf/) for PDF text extraction and [Waitress](https://pypi.org/project/waitress/) for the optional WSGI server. The standard library provides SQLite access and the local WSGI entry point. PyTorch is an optional dependency for model experiments.
