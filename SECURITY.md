# Security Policy

## Supported versions

There is no numbered release yet. Security fixes should be made against the current main branch.

## Reporting a vulnerability

Do not report a vulnerability in a public issue, discussion, pull request, or screenshot.

Use GitHub's private vulnerability reporting for this repository if the maintainer has enabled it. No separate private security email or service is currently published. If private reporting is unavailable, ask the repository maintainer for a private disclosure route without posting technical details or exploit steps publicly.

Include only the information needed to understand the issue. Do not send real PDFs, personal records, account tokens, database files, or other sensitive data. A synthetic reproducer is preferred.

## Current security limits

The application uses bearer-token authentication and checks document ownership on document and citation reads. Its local entry point uses plain HTTP on loopback. It does not provide built-in TLS, rate limiting, token revocation, account recovery, or encrypted database storage. A 20 MiB PDF body limit does not prevent every parser or resource-exhaustion attack.

Do not expose the application to untrusted networks without a TLS-terminating proxy and a separate deployment review. Read the Security and privacy section of README.md before using real documents.
