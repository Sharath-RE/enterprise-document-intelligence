# Changelog

Notable changes are recorded here. This project has not published a tagged release.

## 1.0.0 release notes draft — not released

- Local PDF upload and text review with physical-page citations.
- SQLite storage for local uploaded PDFs; no login is required.
- BM25-based question retrieval, literal phrase search, summaries, follow-ups, definitions, and structured extraction.
- Optional, explicitly enabled Wikipedia background lookup for allowlisted public topics.
- Experimental local retrieval and scanned-page OCR previews remain disabled by default.
- Python 3.11 setup instructions, contribution and security guidance, issue templates, and a Python 3.11 GitHub Actions test workflow.

## Unreleased

- Removed login and access-token authentication for local personal use. Existing document records are migrated in place when the application starts.
- The unauthenticated service stays bound to loopback by default. Do not expose it to a shared or untrusted network.

The draft is not a claim of production readiness. Release still depends on maintainer review, licensing confirmation, and the limitations listed in README.md.
