# Contributing

Thank you for considering a change. Keep contributions focused and preserve the local-first document review workflow.

## Development setup

Use Python 3.11. From a fresh clone, create and activate a virtual environment, then install the full test requirements.

~~~bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-test.txt
~~~

On Windows PowerShell, use py -3.11 -m venv .venv and activate with .\.venv\Scripts\Activate.ps1. The core application only needs requirements.txt. PyTorch is included in the test requirements for optional model tests.

## Run checks

~~~bash
python -m unittest discover -s tests -v
git diff --check
~~~

The unit suite creates temporary synthetic PDFs and databases. Do not add real resumes, medical reports, private PDFs, user databases, bearer tokens, downloaded corpora, or model checkpoints to a change. Local data paths are ignored by Git.

The tests use unittest and the existing project structure. Follow the surrounding code style, use descriptive names, keep functions small, and avoid adding runtime dependencies when the standard library or current stack is sufficient. There is no formatter or linter configured at this time.

## Bugs and feature ideas

Use the repository bug and feature templates. Include the operating system, Python version, steps to reproduce, expected behavior, actual behavior, and a small synthetic example when possible. Never attach real PDFs, personal information, authentication tokens, database files, or secret configuration.

Security issues must not be filed as public issues. Follow SECURITY.md.

## Pull requests

1. Create a branch from main.
2. Make one focused change and add a regression test for a verified defect.
3. Run the full unit suite and record the exact command and result.
4. Check the final diff for private data and generated files.
5. Open a pull request that explains the change, its user impact, test results, and any remaining limitation.

Do not include evaluation claims unless the input documents, expected labels, and commands are available to reviewers. Ask before adding a new dependency or changing stored-data behavior.
