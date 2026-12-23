# Enterprise Document Intelligence

Enterprise Document Intelligence is a local-first PDF review application designed to help users extract information, ask questions, search documents, and verify answers against the original PDF pages.

The application processes documents locally on a trusted computer. Its normal question-and-answer workflow does not require a hosted AI service, paid API, cloud infrastructure, or pretrained language model.

The current reviewer uses BM25 retrieval, extractive processing, and rule-based or template-based answer generation. It does not use a generative language model in its normal review workflow.

## Features

- **Document question answering:** Ask questions about uploaded PDFs and receive answers supported by document evidence.
- **Phrase search:** Find case-insensitive word or phrase matches, including total occurrences and counts by physical page.
- **Structured data extraction:** Extract information from résumés, blood reports, and general documents.
- **Résumé extraction:** Identify information such as personal details, skills, education, and work experience.
- **Blood report extraction:** Identify test names, recorded values, units, and printed reference ranges.
- **General document extraction:** Extract labeled values, dates, amounts, table cells, and findings.
- **Physical-page citations:** Review the source excerpt and open the corresponding PDF page to verify an answer.
- **Document summaries:** Generate extractive and template-based summaries from readable PDF content.
- **Follow-up questions:** Continue reviewing the currently selected document. Switching documents clears the browser conversation.
- **Evidence-aware responses:** When the requested information cannot be verified, the reviewer reports insufficient evidence instead of presenting an unsupported answer.
- **Optional external context:** Users can explicitly opt into configured Wikipedia topics. Only the mapped article title is sent to Wikipedia, not the PDF or question.

## How It Works

1. The browser uploads a PDF to the local Python application.
2. SQLite stores the original PDF bytes in the local document collection.
3. The application uses pypdf to extract readable text page by page while preserving physical page numbers.
4. The request router identifies the requested task, such as question answering, phrase search, summarization, or structured extraction.
5. Ordinary factual questions use the local BM25 passage retriever.
6. Local evidence checks determine whether the requested information is supported by the retrieved passages.
7. The application returns an answer or reports insufficient evidence when verification is not possible.
8. Citations connect the response to the source document and physical PDF page.
9. The browser displays the relevant excerpt and allows the user to inspect the original PDF page.

### Architecture

```mermaid
flowchart TD
    Browser[Local Browser Workspace] -->|PDF and Review Requests| API[Python WSGI Application]
    API --> Store[(SQLite: Original PDFs)]
    Store --> Reader[pypdf Page Extraction]
    Reader --> Router[Task Routing]

    Router --> BM25[BM25 Question Retrieval]
    Router --> Phrase[Literal Phrase Search]
    Router --> Extract[Summary and Structured Extraction]

    BM25 --> Verify[Local Evidence Checks]
    Phrase --> Verify
    Extract --> Verify

    Verify --> Cite[Physical-Page Citations]
    Cite --> Browser

    Router -. Optional User Opt-In .-> Wiki[Wikipedia]
```

## Technology Stack

| Component | Technology |
|---|---|
| Backend | Python 3.11 |
| PDF processing | pypdf |
| Database | SQLite |
| Information retrieval | Custom local BM25 implementation |
| Frontend | HTML, CSS, JavaScript |
| WSGI server | Python standard-library WSGI server |
| Optional deployment | Waitress |
| Experimental ML | PyTorch |

The default application does not require a database server, pretrained model, paid API, or cloud account.

The experimental semantic retriever and scanned-page OCR preview are disabled unless explicitly configured. Their results do not replace the default evidence checks.

## Screenshots

The following screenshots demonstrate the application's main workflows.

### 1. Main Application

![Main application interface](docs/screenshots/main-interface.png)

### 2. PDF Upload

![PDF upload interface](docs/screenshots/pdf-upload.png)

### 3. Question Answering with Citations

![Question answering with source citations](docs/screenshots/cited-answer.png)

### 4. Physical-Page Evidence Inspection

![PDF evidence inspection](docs/screenshots/evidence-inspection.png)

### 5. Document Summary

![Document summary interface](docs/screenshots/document-summary.png)

> Replace these image references with actual screenshots captured from the running application. Do not commit private documents, personal information, or sensitive data in screenshots.

## Installation

### Requirements

- Python 3.11
- Git
- Windows or Linux

### Windows

Open PowerShell in the repository directory:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### Linux

Install Python 3.11 and its venv package, then run:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Running the Application

Start the application:

```bash
python -m backend.app.server
```

Open the application in your browser:

```text
http://127.0.0.1:8000
```

No login is required.

Upload a PDF, select the document, and start asking questions, searching for phrases, or extracting structured information.

The default database is:

```text
data/reviewer.sqlite3
```

Override the database location using `REVIEWER_DATABASE` or the server's `--database` option.

The standard Python entry point binds to `127.0.0.1` using the standard-library WSGI server.

## Configuration

| Environment variable | Purpose |
|---|---|
| `REVIEWER_DATABASE` | SQLite database path |
| `REVIEWER_WIKI_USER_AGENT` | Identifying user agent for the optional Wikipedia provider |
| `REVIEWER_WIKI_TOPICS` | JSON mapping of allowed topic names to Wikipedia article titles |
| `REVIEWER_SEMANTIC_CHECKPOINT` | Earlier experimental local retrieval checkpoint |
| `REVIEWER_TRAINED_RETRIEVER` | Later experimental local retrieval configuration; do not combine with the preceding retrieval setting |
| `REVIEWER_OCR_CHECKPOINT` | Enables experimental scanned-page preview |
| `REVIEWER_PORT` | Host port for the optional Docker Compose setup |

External lookup is not performed unless the user opts in and the provider and topic allowlist are configured.

External context is labeled separately from PDF evidence. The normal document review workflow remains local.

The optional OCR preview requires PyTorch, Pillow, pypdfium2, and a local checkpoint. See the [training guide](training/README.md#experimental-scanned-page-preview).

## Running Tests

Install the test dependencies:

```bash
python -m pip install -r requirements-test.txt
```

Run the unit test suite:

```bash
python -m unittest discover -s tests -v
```

Tests generate synthetic PDFs in temporary directories. They do not require private PDFs, local uploads, checkpoints, or databases.

The GitHub Actions workflow runs the test suite using Python 3.11 for pushes to `main` and pull requests.

## Evaluation

The repository includes a small authored synthetic retrieval pilot.

In its 12 answerable test questions:

| Retrieval method | Expected passage ranked first |
|---|---:|
| BM25 | 10/12 |
| Randomly initialized semantic pilot | 10/12 |
| Hybrid retrieval | 12/12 |

The hybrid retriever also retrieved a candidate for 4 of 5 questions where the requested information was missing.

These results measure passage ranking on a small synthetic dataset. They do not establish answer correctness, citation accuracy, or production-level reliability.

BM25 remains the default retrieval method.

Larger PDF evaluation datasets and reports are local assets and are not included in the public repository.

## Optional Waitress Deployment

The default Python command is intended for local use.

To run using Waitress, install the deployment dependencies:

```bash
python -m pip install -r requirements-deploy.txt
```

Start the server:

```bash
waitress-serve --listen=127.0.0.1:8000 --call backend.app.server:configured_app
```

## Optional Docker Compose

Docker Compose is provided for local deployment but is not required.

Start the application:

```bash
docker compose up --build
```

The Compose configuration uses an unprivileged container user, a named volume for SQLite storage, a loopback-bound host port, and a readiness health check.

Do not expose the application beyond trusted local use.

## Limitations

- Text extraction does not provide reliable OCR. Scanned pages may be marked unreadable.
- The optional OCR preview is experimental and its tentative text is not used as evidence for answers or citations.
- Complex tables, multi-sentence reasoning, and facts spread across distant passages may not be retrieved correctly.
- A related passage does not automatically establish that an answer is correct.
- Résumé and blood-report extraction relies on local rules and layout heuristics. Extracted fields should be checked against their citations.
- Summaries and explanations are extractive or template-based.
- No generative language model is used in the normal question-and-answer path.
- Experimental retrieval and OCR components have not met the project's requirements for default use.
- There is no login, rate limiter, document deletion workflow, encrypted-at-rest database, or built-in TLS.
- PDF requests are limited to 20 MiB and JSON requests to 64 KiB. These limits do not protect against every parser or resource-exhaustion attack.
- Evaluation datasets, private PDFs, model checkpoints, and local result reports are excluded from Git. A clean clone cannot reproduce evaluations that depend on these assets.

## Security and Privacy

This application is designed for personal use on one trusted computer.

Authentication has been removed. Any person or process able to reach the application port can read, upload, and review all stored PDFs.

The default entry point binds to:

```text
127.0.0.1
```

Do not change this to a public or shared network interface unless appropriate authentication and security controls have been implemented.

Additional considerations:

- The default application uses HTTP on loopback.
- SQLite and uploaded PDF files are stored locally.
- Host account permissions, malware, backups, and direct database access are outside the application's protection.
- Optional Wikipedia lookup sends only an explicitly configured, allowlisted public topic title.
- Browser security headers do not replace authentication or access control.
- Avoid attaching private PDFs, personal information, database files, or credentials to public issues.

For vulnerability reports, use GitHub's private vulnerability reporting if it is enabled. Do not publish vulnerability details in public issues.

## Roadmap

Planned improvements include:

- More reliable OCR for scanned PDFs.
- Improved table extraction and row/column validation.
- Better multi-sentence evidence reasoning.
- Reproducible retrieval evaluation on additional datasets.
- Support for additional document formats.
- Accessibility testing and improvements.
- Performance and resource-limit testing.

These are planned improvements, not completed features.

## Contributing

Contributions, bug reports, and suggestions are welcome.

Before contributing:

1. Read [CONTRIBUTING.md](CONTRIBUTING.md).
2. Review the existing issue templates.
3. Run the test suite before submitting a pull request.
4. Do not include private documents, credentials, or personal information in contributions.

Please follow the repository's [Code of Conduct](CODE_OF_CONDUCT.md).

## Licence

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.

## Acknowledgements

This project uses:

- [pypdf](https://pypi.org/project/pypdf/) for PDF text extraction.
- [Waitress](https://pypi.org/project/waitress/) for the optional WSGI deployment server.
- [PyTorch](https://pytorch.org/) for optional model experiments.

SQLite and the default WSGI server are provided by the Python standard library.