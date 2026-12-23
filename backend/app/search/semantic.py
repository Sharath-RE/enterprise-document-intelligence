"""A small supervised topic encoder for the experimental retrieval mode."""
import json
import math
from pathlib import Path

from backend.app.search.bm25 import rank_passages
from backend.app.search.ranked_search import search_words


STOP_WORDS = set("""
a an and are as at be by can could did do does for from had has have how i if
in is it its me my of on or s should that the their this to was were what when
where which who why will with would you your
""".split())


def tokens(text):
    return sorted(search_words(text) - STOP_WORDS)


def probabilities(logits):
    largest = max(logits)
    exp = [math.exp(value - largest) for value in logits]
    total = sum(exp)
    return [value / total for value in exp]


def embedding(weights, words):
    rows = [weights[word] for word in words if word in weights]
    if not rows:
        return None, 0.0
    logits = [sum(column) / len(rows) for column in zip(*rows)]
    return probabilities(logits), len(rows) / len(words)


def semantic_matches(model, query, chunks, floor, coverage):
    weights = model["weights"]
    query_vector, fraction = embedding(weights, tokens(query))
    if query_vector is None or fraction < coverage:
        return []
    matches = []
    for page, text in chunks:
        passage, _ = embedding(weights, tokens(text))
        if passage is None:
            continue
        # The dot product is the probability of drawing the same topic from both vectors.
        score = sum(left * right for left, right in zip(query_vector, passage))
        if score >= floor:
            matches.append((score, page, text))
    return sorted(matches, key=lambda match: -match[0])


def hybrid_matches(model, query, chunks):
    policy = model["hybrid"]
    lexical = rank_passages(query, chunks)
    learned = semantic_matches(model, query, chunks, policy["floor"], policy["coverage"])
    if not lexical or lexical[0][0] < policy["lexical_floor"]:
        lexical = []
    return fuse_matches(lexical, learned, policy["lexical_weight"])


def fuse_matches(lexical, learned, lexical_weight):
    scores = {}
    for matches, weight in ((lexical, lexical_weight), (learned, 1.0)):
        for rank, (_, page, text) in enumerate(matches[:10], 1):
            key = page, text
            scores[key] = scores.get(key, 0.0) + weight / (10 + rank)
    return [(score, page, text) for (page, text), score in
            sorted(scores.items(), key=lambda item: -item[1])]


def load_model(path):
    model = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(model, dict) or model.get("format") != 1:
        raise ValueError("Unsupported semantic checkpoint format.")
    return model

