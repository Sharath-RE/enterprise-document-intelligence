# Open-Source Readiness Audit

Reviewed: 23 December 2026

> Update: This audit records the pre-removal authentication design. The local app now has no login or access control, and the default server remains on loopback. The database migration and current security boundary are documented in [AUTH_REMOVAL_REPORT.md](AUTH_REMOVAL_REPORT.md). Earlier notes below about account ownership describe the code inspected at the time of this audit, not the current implementation.

## Scope

I inspected the complete publishable working-tree file inventory, the existing Git history and status, the backend, UI, tests, evaluation scripts, training code, dependency files, README, ignore rules, and optional container configuration. Ignored local databases, uploads, PDFs, training data, checkpoints, and private notes were treated as private and were not copied into the release file set.

The current branch is main and points to origin/main. The working tree contains ongoing product changes and local research additions from earlier phases. No commit, tag, push, or GitHub repository change was made.

## Existing architecture

- The browser is a plain HTML, CSS, and JavaScript application served by the Python WSGI application.
- The API uses bearer tokens. The CLI creates accounts and prints a random token once. SQLite stores a SHA-256 digest of the token and keeps documents under an owner-qualified key.
- Uploads are capped at 20 MiB and JSON request bodies at 64 KiB. The original PDF bytes are stored in SQLite.
- The reviewer loads the owner-scoped PDF bytes and extracts readable page text with pypdf. Pages keep one-based physical page numbers. Textless or unreadable pages are reported separately.
- The normal question route uses local request interpretation, BM25 passage ranking, answer-specific extraction, and evidence checks. Summaries and explanations are extractive or template-based. Literal search scans the readable text. Structured extraction uses local layout and rules.
- Citation reads check the current owner and document again. The UI opens the selected physical page and renders user-provided text with textContent.
- A user must opt into external background. The configured Wikipedia integration maps allowed topic names to public article titles and sends only the mapped title. The PDF and raw question are not sent.
- Optional semantic retrieval and OCR preview load local checkpoints only when the corresponding environment setting is supplied. Neither is the default answer path.

## Existing features

The working tree includes upload, document selection, PDF preview, factual Q&A, summaries, findings, definitions, follow-ups, literal search with page counts, résumé extraction, blood-report extraction, general structured fields, citations, unreadable-page status, optional Wikipedia context, optional retrieval experiments, and an experimental OCR preview.

The tracked tests use synthetic PDFs and temporary SQLite databases. Existing tests cover route behavior, ownership isolation, citations, PDF reading, retrieval, summaries, definitions, extraction, and training utilities. Tests do not need the user's local documents.

## Security observations

### Controls present

- API reads, downloads, page access, reviews, and citation access use an owner-scoped database lookup. Tests check that a second owner cannot access the first owner's document or citations.
- SQL statements use bound values.
- The app requires bearer authorization for API routes and does not use cookie-based sessions. The browser keeps the token in memory.
- Request body sizes and content types are checked. Uploaded names are metadata, not filesystem paths.
- The UI uses textContent for document-derived strings. The API sets no-store and nosniff headers.
- This release pass adds a restrictive object policy, same-origin resource policy, no-referrer policy, disabled unneeded browser permissions, and form restrictions while retaining the blob-backed PDF preview. A regression test covers these headers.
- A heuristic scan found no high-confidence private-key or token patterns in the single commit reachable in local history. A separate scan found no listed machine paths or medical identifiers in the public candidate files. These are targeted scans, not a complete secret audit.

### Risks and gaps

- The standard-library server binds to loopback and uses plain HTTP. Compose maps its host port to loopback and uses Waitress in the container, but there is no built-in TLS.
- Tokens have no expiry, revocation, or recovery workflow. There is no rate limiter, account deletion, document deletion endpoint, or retention policy.
- SQLite, PDFs, and backups are not encrypted by the application. Host filesystem permissions and local administrator access determine protection at rest.
- A 20 MiB limit does not bound decompressed PDF size, page count, parser time, or memory. Malformed or adversarial PDFs may still consume significant resources.
- Cross-origin requests are not enabled, and the browser sends an Authorization header rather than relying on ambient cookies. There is no separate CSRF token mechanism.
- The app does not provide a security audit log. Parser warnings are suppressed to avoid writing document content to logs.
- The release has no configured private security contact or confirmed GitHub private vulnerability reporting setting.
- The root PDF ignore rule is intentionally limited to PDFs at the project root. PDFs required as fixtures under tests or evaluation can still be included and reviewed.

No security certification or production-readiness claim is made.

## Dependencies and installation

The core runtime dependency is pypdf in requirements.txt. Waitress is separated into requirements-deploy.txt. The optional model tests need PyTorch, listed in requirements-test.txt. The application itself does not need PyTorch. Python 3.11 is the documented version.

The README contains Windows and Linux virtual-environment setup, account creation, local startup, test commands, configuration notes, optional Waitress and Compose steps, limitations, screenshots placeholders, security guidance, roadmap, contribution instructions, licensing status, and acknowledgements.

## Test and evaluation observations

Before release edits, the core environment ran 103 tests successfully. After adding the security-header regression, the core environment ran 104 tests successfully with 18 optional model tests skipped because PyTorch was absent. With local CPU PyTorch 2.10.0, all 104 tests ran and passed.

I copied the 143 non-ignored candidate files to a fresh temporary directory. The application imported and all 104 tests passed there without private PDFs, databases, training data, checkpoints, or private notes. The documented account-creation command also succeeded against a temporary database, and its generated token was not printed in the test output. JavaScript syntax and git diff checks passed.

The exact pilot command used unique ignored paths:

~~~powershell
.\.venv\Scripts\python.exe -B -m training.retrieval_pilot --checkpoint checkpoints\oss_readiness_5e7b956d84ad4f1190094ac3df51bf70_model.json --report checkpoints\oss_readiness_5e7b956d84ad4f1190094ac3df51bf70_report.json
~~~

On validation, BM25 was first on 5/10 and top three on 7/10 (MRR 0.583); semantic was first on 9/10 and top three on 9/10 (MRR 0.900); hybrid was first and top three on 10/10 (MRR 1.000). On its 12 answerable test queries, BM25 was first on 10/12 and hybrid on 12/12. BM25 retrieved a candidate on all 5 missing-information questions, while hybrid did so on 4/5. This is retrieval-only scoring on a small authored synthetic set, not answer-support or citation evaluation. BM25 remains the default.

The evaluation directory contains frozen case files and runners. Most full-PDF evaluations require private or downloaded PDFs and datasets under Git-ignored local directories. They cannot be reproduced from a clean clone yet. The public release must not present those local scores as independently reproducible benchmarks. No new model-quality claim is introduced here. HTTP workflows and the JavaScript syntax were checked, but a real Chromium session was not repeated in this release pass.

## Changes completed for this release preparation

- Replaced README.md with setup, architecture, workflows, citations, optional settings, limitations, security notes, roadmap, and release placeholders.
- Added this audit and a release report.
- Added contribution, conduct, security, changelog, issue, and pull-request files.
- Added a Python 3.11 Actions test workflow and optional PyTorch test requirements.
- Expanded ignore rules for editor debris and local model exports without ignoring PDF fixtures in nested test directories.
- Added response-header hardening and a direct regression test.
- Passed the configured Wikipedia topic allowlist through the optional Compose service environment.
- Added a training-guide note explaining that historical experiment results require Git-ignored local data and checkpoints.
- Replaced a hard-coded Windows font directory in the training guide with the WINDIR environment variable.

## Recommended improvements

1. Confirm code ownership and the intended copyright holder. Then select and add a licence. MIT is a reasonable option to consider, but no licence was created because rights were not confirmed.
2. Enable GitHub private vulnerability reporting or publish a private security contact.
3. Add account-token revocation and account/document deletion with carefully tested ownership and retention behavior.
4. Add parser resource controls for page count, decompression, and processing time, with regression tests.
5. Define a secure storage and backup policy for deployments that hold personal documents.
6. Package a small, licensed, reproducible evaluation fixture and publish its source terms, expected evidence, commands, and results.
7. Exercise Compose from a clean container host before making any container deployment claim.
8. Capture safe UI screenshots and add keyboard/accessibility checks.

## Readiness conclusion

The local code and documentation are prepared for maintainer review. The repository is not ready to claim a licensed or production-secure release. Licence ownership is unresolved, network deployment still needs security work, and most local evaluation results cannot be reproduced from a clean clone.
