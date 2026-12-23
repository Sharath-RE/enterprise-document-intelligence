"""Deterministic word and number tokenization for the retrieval experiments."""
import json
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass
from functools import cached_property


PAD, UNK = 0, 1
RESERVED = ("<pad>", "<unk>")
TOKEN = re.compile(r"(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|[^\W\d_]+(?:'[^\W\d_]+)*|[^\s]")
PUNCTUATION = str.maketrans({"’": "'", "‘": "'", "−": "-", "–": "-", "—": "-"})


def tokenize(text):
    text = unicodedata.normalize("NFKC", text).casefold().translate(PUNCTUATION)
    return [token.replace(",", "") if token[0].isdecimal() else token for token in TOKEN.findall(text)]


@dataclass(frozen=True)
class Vocabulary:
    terms: tuple[str, ...]

    def __post_init__(self):
        if (self.terms[:2] != RESERVED or not all(isinstance(term, str) and term for term in self.terms)
                or len(set(self.terms)) != len(self.terms)):
            raise ValueError("Invalid vocabulary token list.")

    @cached_property
    def ids(self):
        return {term: index for index, term in enumerate(self.terms)}

    @classmethod
    def fit(cls, rows, max_size=8192):
        if max_size <= len(RESERVED):
            raise ValueError("Vocabulary cap must leave room for ordinary tokens.")
        counts = Counter()
        for row in rows:
            if row["split"] != "train":
                continue
            counts.update(tokenize(row["instruction"]))
            for cite in (*row["citations"], *row.get("distractors", [])):
                counts.update(tokenize(cite["excerpt"]))
        if not counts:
            raise ValueError("No tokenizable training text.")
        ranked = sorted(counts, key=lambda token: (-counts[token], token))
        return cls(RESERVED + tuple(ranked[:max_size - len(RESERVED)]))

    def encode(self, text, length):
        if length < 1:
            raise ValueError("Encoded length must be positive.")
        encoded = [self.ids.get(token, UNK) for token in tokenize(text)[:length]]
        return encoded + [PAD] * (length - len(encoded))

    def payload(self):
        return {"format": 1, "terms": list(self.terms)}

    @classmethod
    def from_payload(cls, payload):
        if (not isinstance(payload, dict) or payload.get("format") != 1
                or not isinstance(payload.get("terms"), list)):
            raise ValueError("Unsupported vocabulary format.")
        return cls(tuple(payload["terms"]))

    def save(self, path):
        with path.open("x", encoding="utf-8") as output:
            json.dump(self.payload(), output, ensure_ascii=False, indent=2)
            output.write("\n")

    @classmethod
    def load(cls, path):
        return cls.from_payload(json.loads(path.read_text(encoding="utf-8")))
