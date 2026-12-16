import argparse
import json
import re
from pathlib import Path

from backend.app.ingestion.chunking import chunk_page
from backend.app.ingestion.pdf_reader import read_pdf_pages
from backend.app.search.bm25 import rank_passages as bm25_search
from backend.app.search.ranked_search import rank_passages as word_overlap_search
from backend.app.search.ranked_search import search_words


def expected_passage(case, page, passage):
    return page == case["expected_page"] and re.search(
        rf"\b{re.escape(case['expected_text'])}\b", passage
    ) is not None


def shared_words(query, passage):
    return ", ".join(sorted(search_words(query) & search_words(passage))) or "(none)"


def evaluate(name, search, cases, chunks):
    ranks = []
    tied_winners = 0
    print(f"\n{name} ({len(cases)} answerable cases)")
    for case in cases:
        query = case["query"]
        expected = [
            text for page, text in chunks if expected_passage(case, page, text)
        ]
        if not expected:
            raise ValueError(f"Expected evidence is missing for {query!r}")

        matches = search(query, chunks)
        rank = next(
            (index for index, (_, page, text) in enumerate(matches, 1)
             if expected_passage(case, page, text)),
            0,
        )
        ranks.append(rank)
        status = "HIT" if rank == 1 else "MISS"
        print(f"  {status} | {query} | expected rank {rank or 'unranked'}")
        if matches:
            score, page, text = matches[0]
            ties = sum(candidate[0] == score for candidate in matches)
            tied_winners += ties > 1
            print(f"    Winner page {page}, score {score:.4f}, tied at top: {ties}")
            print(f"    Winner shared words: {shared_words(query, text)}")
            if rank != 1:
                print(f"    Winner passage: {text}")
        else:
            print("    No positively scored passage")

        for text in expected:
            print(f"    Expected page {case['expected_page']} {case['expected_text']}")
            print(f"    Expected shared words: {shared_words(query, text)}")
        if rank:
            score = matches[rank - 1][0]
            ties = sum(candidate[0] == score for candidate in matches)
            print(f"    Passages tied at expected score: {ties}")

    size = len(ranks)
    hits = ranks.count(1)
    top_three = sum(0 < rank <= 3 for rank in ranks)
    print(f"  First-result hits: {hits}/{size}")
    print(f"  First-result misses: {size - hits}/{size}")
    print(f"  Top-3 hits: {top_three}/{size} ({top_three / size:.1%})")
    print(f"  Mean reciprocal rank: {sum(1 / rank for rank in ranks if rank) / size:.4f}")
    print(f"  Cases tied at top: {tied_winners}/{size} (source order breaks ties)")


def load_cases(filename):
    return json.loads(Path(__file__).with_name(filename).read_text(encoding="utf-8-sig"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("pdf_path", type=Path)
    args = parser.parse_args()
    original = load_cases("retrieval_cases.json")
    extended = load_cases("additional_cases.json")
    chunks = [
        chunk for page, text in read_pdf_pages(args.pdf_path)
        for chunk in chunk_page(page, text)
    ]
    missing = extended["missing"]
    for name, search in [("Word overlap", word_overlap_search), ("BM25", bm25_search)]:
        evaluate(f"{name} / original", search, original, chunks)
        evaluate(f"{name} / expanded", search, original + extended["answerable"], chunks)
        print(f"\n{name} / missing information ({len(missing)} cases)")
        false_leads = 0
        for query in missing:
            matches = search(query, chunks)
            false_leads += bool(matches)
            if matches:
                score, page, text = matches[0]
                ties = sum(candidate[0] == score for candidate in matches)
                print(f"  {query} | returned page {page}, tied at top: {ties}")
                print(f"    Shared words: {shared_words(query, text)}")
            else:
                print(f"  {query} | no positively scored passage")
        print(f"  Missing cases with a lexical result: {false_leads}/{len(missing)}")


if __name__ == "__main__":
    main()

