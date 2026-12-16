import re
import argparse
from pathlib import Path

from backend.app.ingestion.chunking import chunk_page
from backend.app.ingestion.pdf_reader import read_pdf_pages

def search_words(text):
    return set(re.findall(r"\w+", text.casefold()))


def score_passage(query, passage):
    query_words = search_words(query)
    passage_words = search_words(passage)
    return len(query_words.intersection(passage_words))


def rank_passages(query, chunks):
    matches = []

    for page_number, passage in chunks:
        score = score_passage(query, passage)
        if score > 0:
            matches.append((score, page_number, passage))

    matches.sort(key=lambda match: match[0], reverse=True)
    return matches

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Search passages in a PDF.")
    parser.add_argument("pdf_path", type=Path)
    args = parser.parse_args()

    chunks = []
    for page_number, text in read_pdf_pages(args.pdf_path):
        chunks.extend(chunk_page(page_number, text))

    query = input("Enter search words: ").strip()
    matches = rank_passages(query, chunks)

    if not matches:
        print("No matching words found in the extracted text.")

    for score, page_number, passage in matches[:3]:
        print(f"\nScore {score} | Page {page_number}")
        print(passage)