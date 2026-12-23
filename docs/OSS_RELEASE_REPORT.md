# Open-Source Release Preparation Report

Reviewed: 23 December 2026

> Update: This report reflects the state before authentication removal. Current local use requires no login and has no access control; the default server binds to loopback. See [AUTH_REMOVAL_REPORT.md](AUTH_REMOVAL_REPORT.md) for the migration and current security considerations. Authentication-specific observations below are historical.

## Summary

The local working tree is prepared for maintainer review. Nothing was committed, tagged, pushed, or published. The application was not rewritten and no user database, PDF, configuration, checkpoint, or private guide was deleted.

## Repository audit findings

The reviewer is a Python 3.11 WSGI application with a plain browser UI. It stores original PDF bytes and random-token digests in SQLite, extracts readable page text with pypdf, ranks ordinary question passages with local BM25, and checks evidence before showing an answer. Document and citation reads are owner-scoped. Optional retrieval experiments and OCR preview remain disabled unless configured.

The local Git history has one commit. A heuristic secret scan found no high-confidence private-key or token patterns in its reachable blobs. Candidate public files had no user-machine paths or personal medical identifiers. Email matches were limited to synthetic example.test values in test fixtures. These scans are not a guarantee that all secrets or sensitive information have been found.

## Files created

- docs/OSS_READINESS_AUDIT.md
- docs/OSS_RELEASE_REPORT.md
- CONTRIBUTING.md
- CODE_OF_CONDUCT.md
- SECURITY.md
- CHANGELOG.md
- requirements-test.txt
- .github/workflows/tests.yml
- .github/ISSUE_TEMPLATE/bug_report.yml
- .github/ISSUE_TEMPLATE/feature_request.yml
- .github/pull_request_template.md

## Files modified

- README.md
- .gitignore
- backend/app/server.py
- compose.yaml
- tests/test_api.py
- training/README.md

Other product and experiment files already had local changes from earlier phases. They remain in the working tree for maintainer review and were not discarded.

## Security improvements

Response headers now include a restrictive object policy, same-origin resource policy, no-referrer policy, disabled camera/microphone/geolocation, and same-origin form restrictions. The existing blob PDF preview remains allowed. A regression test checks the headers.

The existing body limits, owner-qualified data access, bearer-token handling, citation owner checks, and safe text rendering were reviewed. No security certification is claimed. Remaining gaps include plain HTTP, no token revocation, no deletion or retention workflow, no database encryption, and incomplete controls for resource-exhaustion PDFs.

## Documentation improvements

README.md now includes features, architecture and a Mermaid diagram, PDF-to-citation flow, stack, Windows and Linux commands, first account creation, local launch, tests, optional settings, optional Waitress/Compose, screenshots placeholders, limitations, security, roadmap, contribution, licence status, and acknowledgements.

The training guide now says that many historic experiment inputs and checkpoints are Git-ignored, so those results cannot all be reproduced from a clean clone.

## CI improvements

A GitHub Actions workflow runs on pull requests and pushes to main, uses Python 3.11, installs requirements.txt and CPU PyTorch for the optional model tests, then runs unittest discovery. It does not need local PDFs, user data, checkpoints, API keys, or an external database.

## Test results

- Baseline before release changes: 103 tests discovered and passed in the core virtual environment.
- A fresh Python 3.11 environment installed requirements.txt from the clean source copy, imported the app, and passed all 104 core tests in 5.847 seconds. The 18 optional model tests were skipped because PyTorch was not installed.
- Full post-change run: 104 tests passed in 8.716 seconds with local CPU PyTorch 2.10.0 available, including optional model tests.
- A fresh temporary copy of the final 143 non-ignored candidate files imported the application and passed all 104 tests in 9.659 seconds. It did not contain ignored PDFs, databases, training data, or checkpoints.
- The README account-creation command succeeded against a disposable database. Its random token was captured only by the verification process and was not printed.
- node --check backend/app/static/app.js passed.
- git diff --check passed after removing the extra trailing blank line in README.md.
- PyYAML parsed the workflow, both issue forms, and Compose configuration. The workflow was checked for main-branch push, pull request, and Python 3.11 settings. GitHub Actions itself was not run, and actionlint is not installed.
- The final public candidate scan found 143 files and no PDF, database, training-data, checkpoint, or private-note candidates.

~~~powershell
.\data\torch-cpu-env\Scripts\python.exe -B -m unittest discover -s tests -v
node --check backend/app/static/app.js
git diff --check
~~~

The tracked synthetic retrieval pilot was rerun with a new model and report under ignored checkpoints. Validation first-hit counts were BM25 5/10, semantic 9/10, and hybrid 10/10. On 12 answerable synthetic test questions, BM25 was first on 10/12 and hybrid on 12/12. Missing-question candidate counts were BM25 5/5 and hybrid 4/5. This measures retrieval only; it does not measure supported answers or citations. The exact output paths are listed in docs/OSS_READINESS_AUDIT.md. BM25 remains the application default.

Full-PDF evaluation scripts that depend on Git-ignored documents or training data were not run as release checks. Existing historical results are not presented as clean-clone reproducible benchmarks.

## Remaining risks

- There is no LICENSE file because code ownership and the copyright holder were not confirmed.
- GitHub private vulnerability reporting may not be enabled, and no private security contact is published.
- The app does not include TLS, account-token revocation, rate limiting, database encryption, or user deletion workflows.
- PDF parser resource use is not bounded beyond the request-body limit.
- Most historical PDF evaluation data and model checkpoints are local and excluded from the public file set.
- Docker and actionlint are not installed, so container startup and GitHub Actions execution were not reverified in this environment.
- A real Chromium UI session was not repeated; browser JavaScript syntax, app import, and HTTP tests passed.

## Manual maintainer actions

1. Confirm the right to release all included code and choose a copyright holder before adding a licence. MIT is a recommended option to consider.
2. Review all staged and unstaged files, especially the prior untracked experiment code, before publication.
3. Enable GitHub private vulnerability reporting or establish a private disclosure contact.
4. Decide whether the optional experimental training scripts belong in the initial public set.
5. Capture safe screenshots, run a Chromium smoke, and run Compose on a host with Docker installed.

## Review and push commands

These commands are instructions only. They were not run.

~~~bash
git status --short
git diff --check
git diff --stat
git add -A
git diff --cached --check
git diff --cached --stat
git commit -m "Prepare project for open-source review"
git push origin main
~~~

Review the staged file list and resolve licensing before running the commit or push commands.
