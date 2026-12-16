import math
import re
from collections import Counter

def inverse_document_frequency(total_passages, passages_with_term):
    return math.log1p(
        (total_passages - passages_with_term + 0.5)
        / (passages_with_term + 0.5)
    )

def term_frequencies(passage):
    words = re.findall(r"\w+", passage.casefold())
    return Counter(words)

def term_frequency_weight(count, passage_length, average_length, k1=1.2, b=0.75):
    length_factor = 1 - b + b * (passage_length / average_length)
    return count * (k1 + 1) / (count + k1 * length_factor)

def score_passage(query, passage, document_frequencies, total_passages, average_length):
    counts = term_frequencies(passage)
    passage_length = sum(counts.values())
    score = 0.0

    for term in term_frequencies(query):
        if term in counts:
            rarity = inverse_document_frequency(total_passages, document_frequencies[term])
            weight = term_frequency_weight(counts[term], passage_length, average_length)
            score += rarity * weight

    return score


def collection_stats(chunks):
    document_frequencies = Counter()
    total_terms = 0

    for page_number, passage in chunks:
        counts = term_frequencies(passage)
        document_frequencies.update(counts.keys())
        total_terms += sum(counts.values())

    total_passages = len(chunks)
    average_length = total_terms / total_passages if total_passages else 0.0
    return document_frequencies, total_passages, average_length

def rank_passages(query, chunks):
    frequencies, total, average = collection_stats(chunks)
    matches = []

    for page_number, passage in chunks:
        score = score_passage(query, passage, frequencies, total, average)
        if score > 0:
            matches.append((score, page_number, passage))

    matches.sort(key=lambda match: match[0], reverse=True)
    return matches



if __name__ == "__main__":
    counts = {"search": 10, "hybrid": 1, "bm25": 1}

    for term, count in counts.items():
        weight = inverse_document_frequency(87, count)
        print(f"{term}: {weight:.2f}")