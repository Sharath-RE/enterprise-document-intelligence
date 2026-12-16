# Enterprise Document Intelligence

I wanted a way to review a PDF and check where each answer came from. I built a local browser app that lets me upload a PDF, ask questions about it, and open the evidence on the physical page.

## What it does

- Finds words, phrases, and definitions in the selected PDF.
- Answers some questions from the document, including stated counts, observed changes, and supported table values.
- Builds cited summaries and extracts findings and résumé fields.
- Lets me ask “Where does it say that?” after a supported answer or “Explain point 3” after a summary.

## How a PDF becomes a cited answer

1. I sign in with a local token and upload a PDF. The app stores it in SQLite under my account.
2. The reader uses pypdf to extract text page by page. The app splits the readable text into passages and keeps the physical page number.
3. BM25 ranks related passages. Answer rules check whether the text supports the requested detail. For a count, the quantity has to describe the subject and action in the question. The app can show related excerpts or say it could not verify the answer.
4. The answer includes a source excerpt. **Inspect page** opens the cited text from the PDF. The server checks document ownership again when I open it.

### One example

I uploaded the Elwha dam-removal report and asked, “Did salmon return upstream of the former dams?” The reviewer returned “Salmon are returning to the main stem and tributaries upstream of the former dams.” When I asked “Where does it say that?” it showed the same evidence on physical page 1. The report gives no verified upstream salmon count in its readable text. [USGS report, page 1](https://pubs.usgs.gov/fs/2018/3025/fs20183025.pdf#page=1)

## Stack

I used Python 3.11, pypdf, SQLite, and a browser UI written in HTML, CSS, and JavaScript. The local server uses Python's WSGI server. BM25 is the default search method. There is also a small experimental retrieval model that learns from synthetic examples. The default reviewer uses extraction rules and templates. [Retrieval experiment](training/README.md)

## Run it locally

Install Git and Python 3.11. Use Windows PowerShell from the repository root.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m backend.app.server --create-user reviewer
.\.venv\Scripts\python.exe -m backend.app.server
```

Create the account once. Open http://127.0.0.1:8000 and sign in with the token printed by the account command. Upload a PDF with selectable text, select it, and choose **Question**. The app creates its local database under `data/`.

## Run the tests

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

The tests generate their own PDFs and use temporary databases. The evaluation folder contains a separate set of benchmark scripts and case definitions. Some of those scripts require local benchmark PDFs or saved comparison runs.

## Current limits

- The app reads embedded text. It flags scanned pages without readable text. I would like to add OCR.
- Unusual table layouts and questions that need arithmetic or evidence across several sentences may need manual review.
- Follow-up context covers the latest answer and the last summary for the selected PDF. It clears when I switch PDFs or sign out.
- Optional Wikipedia lookup for supported public terms requires a configured provider and an explicit request. The result appears separately from PDF evidence.
