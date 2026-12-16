import argparse
from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader
from pypdf.errors import PdfReadError


class DocumentError(ValueError):
    def __init__(self, code, message):
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class Page:
    number: int
    text: str
    status: str


def extract_pages(pdf_file):
    if b"%PDF-" not in pdf_file.read(1024):
        raise DocumentError("invalid_pdf", "The file does not have a PDF header.")
    pdf_file.seek(0)
    try:
        reader = PdfReader(pdf_file)
        if reader.is_encrypted:
            raise DocumentError("encrypted_pdf", "Encrypted PDFs are unsupported.")
        page_count = len(reader.pages)
    except DocumentError:
        raise
    except (PdfReadError, ValueError, TypeError, KeyError, IndexError, OSError) as error:
        raise DocumentError("invalid_pdf", "The PDF page structure could not be read.") from error

    pages = []
    for index in range(page_count):
        try:
            text = (reader.pages[index].extract_text() or "").strip()
        except Exception:
            # A broken page must not hide text from the other pages.
            pages.append(Page(index + 1, "", "extraction_failed"))
        else:
            pages.append(Page(index + 1, text, "readable" if text else "no_text"))
    return tuple(pages)


def read_pdf_pages(pdf_path: Path) -> list[tuple[int, str]]:
    with pdf_path.open("rb") as pdf_file:
        return [(page.number, page.text) for page in extract_pages(pdf_file)]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Read a PDF page by page.")
    parser.add_argument("pdf_path", type=Path)
    args = parser.parse_args()
    try:
        with args.pdf_path.open("rb") as pdf_file:
            pages = extract_pages(pdf_file)
    except (DocumentError, OSError) as error:
        parser.exit(1, f"{error}\n")
    if not pages:
        print("This PDF has no pages.")
    for page in pages:
        print(f"\nPage {page.number}")
        print(page.text or f"[{page.status}]")

