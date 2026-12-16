from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO

from backend.app.ingestion.chunking import chunk_page
from backend.app.ingestion.pdf_reader import Page, extract_pages


@dataclass(frozen=True)
class Passage:
    document_id: str
    page: int
    text: str
    id: str


@dataclass(frozen=True)
class Document:
    id: str
    filename: str
    original: bytes
    pages: tuple[Page, ...]
    passages: tuple[Passage, ...]

    @property
    def unavailable_pages(self):
        return [page.number for page in self.pages if page.status != "readable"]

    @property
    def status(self):
        if not self.pages:
            return "empty"
        if not self.passages:
            return "no_readable_text"
        return "partial" if self.unavailable_pages else "readable"


def ingest_pdf(original: bytes, filename: str) -> Document:
    document_id = sha256(original).hexdigest()
    pages = extract_pages(BytesIO(original))
    passages = tuple(
        Passage(document_id, page.number, text, f"{document_id}:{page.number}:{index}")
        for page in pages
        for index, (_, text) in enumerate(chunk_page(page.number, page.text), 1)
    )
    return Document(document_id, filename, original, pages, passages)

