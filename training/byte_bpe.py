"""Trainable byte-level BPE with offsets into the unmodified Python string."""
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import cached_property, lru_cache
import heapq
import re

from training.span_qa import SPECIAL

PIECES = re.compile(r'\w+|\s+|[^\w\s]')
FIRST_BYTE = len(SPECIAL)
FIRST_MERGE = FIRST_BYTE + 256


def pairs(symbols):
    return zip(symbols, symbols[1:])


def merge(symbols, pair, replacement):
    output, index = [], 0
    while index < len(symbols):
        if index + 1 < len(symbols) and (symbols[index], symbols[index + 1]) == pair:
            output.append(replacement)
            index += 2
        else:
            output.append(symbols[index])
            index += 1
    return tuple(output)


@dataclass(frozen=True)
class ByteToken:
    id: int
    start: int
    end: int
    starts_character: bool
    ends_character: bool
    piece: str


@dataclass(frozen=True)
class ByteBPE:
    merges: tuple

    def __post_init__(self):
        for index, pair in enumerate(self.merges, FIRST_MERGE):
            if len(pair) != 2 or any(type(part) is not int or not FIRST_BYTE <= part < index for part in pair):
                raise ValueError('Invalid BPE merge table.')
        if len(set(self.merges)) != len(self.merges):
            raise ValueError('Duplicate BPE merge.')

    @property
    def size(self):
        return FIRST_MERGE + len(self.merges)

    @cached_property
    def ranks(self):
        return {pair: index for index, pair in enumerate(self.merges, FIRST_MERGE)}

    @cached_property
    def byte_lengths(self):
        lengths = [0] * FIRST_BYTE + [1] * 256
        for left, right in self.merges:
            lengths.append(lengths[left] + lengths[right])
        return tuple(lengths)

    @classmethod
    def fit(cls, rows, merges=3000):
        if not rows or any(row['split'] != 'train' for row in rows):
            raise ValueError('Byte BPE fitting requires only training rows.')
        weights = Counter()
        seen = set()
        for row in rows:
            texts = [row['question']]
            passage = row['passage']
            if passage not in seen:
                seen.add(passage)
                texts.append(passage)
            for text in texts:
                weights.update(m.group().encode('utf-8') for m in PIECES.finditer(text))
        return cls._fit_counts(weights, merges)

    @classmethod
    def fit_texts(cls, texts, merges=3000):
        """Fit from texts selected by the caller's training-only split."""
        weights = Counter(match.group().encode('utf-8') for text in texts for match in PIECES.finditer(text))
        if not weights:
            raise ValueError('Byte BPE fitting requires nonempty training text.')
        return cls._fit_counts(weights, merges)

    @classmethod
    def _fit_counts(cls, weights, merges):
        entries = list(weights.items())
        symbols = [tuple(FIRST_BYTE + byte for byte in word) for word, _ in entries]
        frequencies = Counter()
        postings = defaultdict(set)

        def update(i, sign, touched):
            for pair, count in Counter(pairs(symbols[i])).items():
                frequencies[pair] += count * entries[i][1] * sign
                touched.add(pair)
                if sign > 0:
                    postings[pair].add(i)
                else:
                    postings[pair].discard(i)

        for i in range(len(symbols)):
            update(i, 1, set())
        queue = [(-count, pair) for pair, count in frequencies.items()]
        heapq.heapify(queue)
        rules = []
        while queue and len(rules) < merges:
            weight, pair = heapq.heappop(queue)
            if -weight != frequencies[pair]:
                continue
            if -weight < 2:
                break
            replacement = FIRST_MERGE + len(rules)
            changed = set()
            for i in tuple(postings[pair]):
                update(i, -1, changed)
                symbols[i] = merge(symbols[i], pair, replacement)
                update(i, 1, changed)
            rules.append(pair)
            for key in changed:
                if frequencies[key] >= 2:
                    heapq.heappush(queue, (-frequencies[key], key))
        return cls(tuple(rules))

    @cached_property
    def encode_piece(self):
        ranks = self.ranks

        @lru_cache(maxsize=24000)
        def encode(piece):
            symbols = tuple(FIRST_BYTE + byte for byte in piece.encode('utf-8'))
            while len(symbols) > 1:
                choices = ((ranks[pair], pair) for pair in pairs(symbols) if pair in ranks)
                rule = min(choices, default=None)
                if rule is None:
                    break
                rank, pair = rule
                symbols = merge(symbols, pair, rank)
            return symbols
        return encode

    def tokens(self, text, *, keep_space=True):
        for match in PIECES.finditer(text):
            piece = match.group()
            if not keep_space and piece.isspace():
                continue
            boundaries = [0]
            for character in piece:
                boundaries.append(boundaries[-1] + len(character.encode('utf-8')))
            boundary_set = set(boundaries)
            at, base = 0, match.start()
            for symbol in self.encode_piece(piece):
                end = at + self.byte_lengths[symbol]
                yield ByteToken(symbol, base + bisect_right(boundaries, at) - 1,
                                base + bisect_left(boundaries, end),
                                at in boundary_set, end in boundary_set, piece.casefold())
                at = end
