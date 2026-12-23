# Authentication Removal Report

Date: 23 December 2026

## Summary

The browser opens the document dashboard directly. API requests need no access token. The standard server still binds to `127.0.0.1`; the application is for trusted local use only.

## Files modified

- `backend/app/server.py`, `backend/app/store.py`, and `backend/app/conversation.py`
- `backend/app/static/app.js`, `backend/app/static/index.html`, and `backend/app/static/styles.css`
- `tests/test_api.py`, `tests/test_conversation.py`, `tests/test_definitions.py`, `tests/test_http.py`, `tests/test_structured_reports.py`, `tests/test_tables.py`, and `tests/test_workspace.py`
- `evaluation/conversation_review.py`, `evaluation/definition_review.py`, `evaluation/grounded_selector_check.py`, `evaluation/measurement_transfer.py`, `evaluation/ocr_preview_check.py`, `evaluation/representative.py`, `evaluation/summary_coverage.py`, `evaluation/summary_review.py`, `evaluation/table_review.py`, `evaluation/trained_hybrid_check.py`, and `evaluation/workspace_smoke.py`
- `README.md`, `SECURITY.md`, `CONTRIBUTING.md`, `CHANGELOG.md`, `.github/ISSUE_TEMPLATE/bug_report.yml`, `docs/OSS_READINESS_AUDIT.md`, and `docs/OSS_RELEASE_REPORT.md`
- `docs/AUTH_REMOVAL_REPORT.md`

## Components removed

- The access-token form, login state, logout control, and authorization headers were removed from the browser.
- The API no longer parses or validates Bearer credentials. User creation and legacy-claim CLI options were removed.
- Runtime token hashing, token validation, user creation, and owner-qualified document access were removed from the store.
- In-memory follow-up context is scoped to its document ID. It is cleared by the browser when the selected document changes.
- No authentication-only dependency was present, so `requirements.txt` did not need a change.

## Database migration

`DocumentStore` migrates old databases transactionally in place on startup. It copies each document ID, filename, and original PDF bytes into a local document table, removes the user and token table, and then removes the old owner column. If old owners used the same document ID, the additional row gets a stable SHA-256 alias so both PDFs remain accessible. Existing `legacy_documents` rows are merged. An unfamiliar table that references the old ownership schema makes migration stop before changing the database.

The inspected schema had only `users` and `documents`; it had no stored extraction, citation, or conversation tables. Page text and citations are rebuilt from the preserved PDF bytes. Follow-up context is held in memory.

The existing `data/reviewer.sqlite3` was migrated in place. All 3 PDF records retained their filenames and original-byte SHA-256 values. The `users` table is gone, `PRAGMA foreign_key_check` returned no rows, and `PRAGMA integrity_check` returned `ok`. The app listed, opened metadata for, and downloaded all 3 records without login.

## Verification

- `python -m unittest discover -s tests -v` — 106 tests run, 88 passed, 18 skipped because the optional PyTorch test environment is unavailable; 0 failures.
- `python evaluation/workspace_smoke.py --output <temporary report path>` — Waitress started on loopback; upload, cited review, physical page 2 citation, and persistence after restart passed without login.
- `node --check backend/app/static/app.js` — passed.
- `.venv\Scripts\python.exe -m backend.app.server --help` — passed; only `--port` and `--database` remain.
- `.venv\Scripts\python.exe -c "from backend.app.server import configured_app; print('application import ok')"` — passed.
- Migration was first checked on a copy. It preserved all PDF filenames and byte hashes, removed the user table, passed SQLite integrity and foreign-key checks, and did not rewrite the database on a second startup.

## Remaining security considerations

The application has no authentication or access control. Any process or person that can reach its port can access every stored document. Keep it on a trusted personal computer and do not expose it through a LAN, reverse proxy, public interface, or shared container port. The built-in server and documented Waitress command bind to loopback; Docker Compose also publishes the host port on loopback. SQLite files are not encrypted, and host permissions, backups, malware, and local processes remain outside application controls. Browser security headers do not provide access control.
