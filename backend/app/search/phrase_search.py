# backend\app\search\phrase_search.py
import argparse

from pathlib import Path
from backend.app.ingestion.pdf_reader import read_pdf_pages


def find_pages(pages, phrase):
    search_text = phrase.strip().casefold()
    if not search_text:
        return []

    matching_pages = []

    for page_number, text in pages:
        if search_text in text.casefold():
            matching_pages.append(page_number)

    return matching_pages


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Find a phrase in a PDF.")
    parser.add_argument("pdf_path", type=Path, help="Path to the PDF to search")
    args = parser.parse_args()
    pdf_path = args.pdf_path
    pages = read_pdf_pages(pdf_path)

    phrase = input("Enter a phrase to find: ")
    matching_pages = find_pages(pages, phrase)
    search_text = phrase.strip().casefold()

    for page_number, text in pages:
        if page_number in matching_pages:
            for line in text.splitlines():
                if search_text in line.casefold():
                    print(f"Page {page_number} | {line.strip()}")