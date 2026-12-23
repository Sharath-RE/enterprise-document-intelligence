# Security Policy

## Supported versions

There is no numbered release yet. Security fixes should be made against the current main branch.

## Reporting a vulnerability

Do not report a vulnerability in a public issue, discussion, pull request, or screenshot.

Use GitHub's private vulnerability reporting for this repository if the maintainer has enabled it. No separate private security email or service is currently published. If private reporting is unavailable, ask the repository maintainer for a private disclosure route without posting technical details or exploit steps publicly.

Include only the information needed to understand the issue. Do not send real PDFs, personal records, database files, or other sensitive data. A synthetic reproducer is preferred.

## Current security limits

The application has no login or access control. Anyone or any process that can reach the service can read and modify all documents in its local database. The standard entry point binds to 127.0.0.1 and uses plain HTTP. It does not provide built-in TLS, rate limiting, or encrypted database storage. A 20 MiB PDF body limit does not prevent every parser or resource-exhaustion attack.

Use this application only on a trusted local computer. Do not expose it to any shared or untrusted network, including through a proxy. Read the Security and privacy section of README.md before using real documents.
