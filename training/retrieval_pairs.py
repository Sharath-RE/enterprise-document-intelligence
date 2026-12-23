"""Select positive and negative retrieval passages within one document split."""
from dataclasses import dataclass

from backend.app.search.bm25 import rank_passages
from training.dataset import SPLITS, normalized


@dataclass(frozen=True)
class Passage:
    document_id: str
    group: str
    page: int
    text: str


@dataclass(frozen=True)
class Pair:
    example_id: str
    split: str
    question: str
    positive: Passage
    negative: Passage
    negative_kind: str


def passages(row, key):
    return [Passage(cite["document_id"], row["document_group"], cite["page"], cite["excerpt"])
            for cite in row.get(key, [])]


def contrastive_pairs(rows, split="train", negatives_per_positive=2):
    if split not in SPLITS or negatives_per_positive < 1:
        raise ValueError("Choose a valid split and a positive negative count.")
    members = [row for row in rows if row["split"] == split]
    # A deterministic, same-split fallback for rows without annotated negatives.
    pool = list(dict.fromkeys(passage for row in members for passage in passages(row, "citations")))
    pairs = []
    for row in members:
        positive = passages(row, "citations")
        if row["status"] != "supported" or not positive:
            continue
        gold = {normalized(passage.text) for passage in positive}
        negatives = list(dict.fromkeys(passages(row, "distractors")))
        kind = "annotated"
        if not negatives:
            kind = "other_document"
            candidates = [(index, passage.text) for index, passage in enumerate(pool)
                          if passage.group != row["document_group"]
                          and all(normalized(passage.text) not in text and text not in normalized(passage.text)
                                  for text in gold)]
            ranked = [index for _, index, _ in rank_passages(row["instruction"], candidates)]
            indices = list(dict.fromkeys(ranked + [index for index, _ in candidates]))
            negatives = [pool[index] for index in indices[:negatives_per_positive]]
        for passage in positive:
            for negative in negatives[:negatives_per_positive]:
                pairs.append(Pair(row["id"], split, row["instruction"], passage, negative, kind))
    return pairs
