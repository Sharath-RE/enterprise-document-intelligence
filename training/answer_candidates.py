"""Exact source spans and lightweight question-conditioned context features."""
from bisect import bisect_left, bisect_right
from collections import Counter
from dataclasses import dataclass
from heapq import nlargest
import math
import re

from evaluation.lexical_span_probe import DATE, NUMBER, PROPER, WORD, YEAR, candidates, words
from training.span_qa import stem


SENTENCE_END = re.compile(r'(?<=[.!?])\s+|\n+')
MAX_CANDIDATES = 384
MAX_WORDS = 10
TRIM_TYPES = {'the', 'a', 'an', 'of', 'from', 'by', 'in', 'to', 'at', 'on', 'and', 'or', 'for', 'as', 'is', 'was', 'were'}
QUESTION_TYPES = ('date', 'number', 'person', 'place', 'reason', 'other')


@dataclass(frozen=True)
class Candidate:
    start: int
    end: int
    prior: float
    features: tuple

    def span(self, passage):
        return dict(text=passage[self.start:self.end], start=self.start, end=self.end)


def question_type(question):
    query = question.casefold()
    if re.search(r'\bwhen\b|\b(?:what|which) (?:year|date|month)\b', query):
        return 'date'
    if re.search(r'\bhow (?:many|much|long|old|far)\b|\bwhat (?:number|percent|percentage|amount)\b', query):
        return 'number'
    if re.search(r'^\s*who\b|\b(?:what|which) (?:person|author|leader)\b', query):
        return 'person'
    if re.search(r'^\s*where\b|\b(?:what|which) (?:city|country|place|location)\b', query):
        return 'place'
    return 'reason' if re.match(r'\s*why\b', query) else 'other'


def fit_idf(rows):
    if not rows or any(row['split'] != 'train' for row in rows):
        raise ValueError('Candidate vocabulary weights require training rows.')
    passages = {row['passage'] for row in rows}
    counts = Counter(term for passage in passages for term in set(words(passage)))
    return {term: math.log1p(len(passages) / count) for term, count in counts.items()}


def propose(question, passage, idf, limit=MAX_CANDIDATES):
    query = tuple(words(question))
    query_terms = set(query)
    counts = Counter(words(passage))
    weights = {term: min(idf.get(term, 3.) / 3, 2.5) / math.sqrt(max(1, counts[term])) for term in query_terms}
    query_bigrams = set(zip(query, query[1:]))
    kind = question_type(question)
    query_capitals = {term[0].casefold() for term in WORD.finditer(question) if term[0][0].isupper()}
    proposals = {}
    sentences = []
    start = 0
    sentence_ends = [(match.start(), match.end()) for match in SENTENCE_END.finditer(passage)]
    for end, following in [*sentence_ends, (len(passage), len(passage))]:
        line = passage[start:end]
        terms = list(WORD.finditer(line))
        if not terms:
            start = following
            continue
        forms = tuple(stem(term[0].casefold()) for term in terms)
        anchors = [i for i, term in enumerate(forms) if term in query_terms]
        overlap = sum(weights[term] for term in set(forms) & query_terms)
        joined = tuple(term for term in forms if term in query_terms)
        bigrams = len(set(zip(joined, joined[1:])) & query_bigrams)
        sentence = (start, terms, forms, anchors, overlap, bigrams)
        sentence_index = len(sentences)
        sentences.append(sentence)
        begin_offsets = [term.start() for term in terms]
        end_offsets = [term.end() for term in terms]

        def add(left, right, index, last, bonus):
            width = last - index + 1
            if not 0 < width <= MAX_WORDS:
                return
            at = bisect_left(anchors, index)
            distances = [abs(anchors[pos] - index) for pos in (at - 1, at) if 0 <= pos < len(anchors)]
            distance = min(distances, default=35)
            score = overlap + .25 * bigrams + bonus - .05 * distance - .035 * width
            if forms[index] in TRIM_TYPES:
                score -= .10
            if forms[last] in TRIM_TYPES:
                score -= .40
            if all(term in query_terms for term in forms[index:last + 1]):
                score -= .6
            key = start + left, start + right
            item = (score, bonus, sentence_index, index, last)
            if key not in proposals or item > proposals[key]:
                proposals[key] = item

        for i, term in enumerate(terms):
            for j in range(i, min(len(terms), i + MAX_WORDS)):
                add(term.start(), terms[j].end(), i, j, 0.)
        for left, right, bonus in candidates(line, question):
            index = bisect_right(end_offsets, left)
            last = bisect_left(begin_offsets, right) - 1
            add(left, right, index, last, bonus)
        start = following

    # Reserve space for typed proposals, then give each span length a chance to compete.
    def priority(key):
        return proposals[key][0], -key[0], -key[1]

    typed = [key for key, item in proposals.items() if item[1] > 0.]
    selected = dict.fromkeys(nlargest(limit // 3, typed, key=priority))
    by_length = [[] for _ in range(MAX_WORDS)]
    for key, (_, _, _, left, right) in proposals.items():
        if key not in selected:
            by_length[right - left].append(key)
    per_length = (limit - len(selected)) // MAX_WORDS
    for bucket in by_length:
        selected.update(dict.fromkeys(nlargest(per_length, bucket, key=priority)))
    selected.update(dict.fromkeys(nlargest(limit - len(selected), (key for key in proposals if key not in selected),
                                           key=priority)))
    result = []
    for left, right in sorted(selected, key=priority, reverse=True):
        score, bonus, index, first, last = proposals[left, right]
        origin, terms, forms, anchors, overlap, bigrams = sentences[index]
        answer = passage[left:right]
        inside = forms[first:last + 1]
        before, after = forms[max(0, first - 8):first], forms[last + 1:last + 9]
        answer_terms = set(inside)

        def hits(context):
            return sum(weights[term] for term in set(context) & query_terms)

        left_distance = min((first - at for at in anchors if at < first), default=36)
        right_distance = min((at - last for at in anchors if at > last), default=36)
        uppercase = sum(term[0][0].isupper() for term in terms[first:last + 1])
        date, year, number = bool(DATE.fullmatch(answer)), bool(YEAR.fullmatch(answer)), bool(NUMBER.fullmatch(answer))
        name = bool(PROPER.fullmatch(answer))
        types = (date, year, number, name, uppercase / len(inside), any(ch.isdigit() for ch in answer))
        type_match = (kind == 'date' and date, kind == 'number' and number,
                      kind in ('person', 'place') and name)
        relevant = len(query_terms & set(forms)) / max(1, len(query_terms))
        features = (score, bonus, overlap, bigrams, relevant, hits(inside), hits(before), hits(after),
                    1 / (1 + left_distance), 1 / (1 + right_distance), len(inside) / MAX_WORDS,
                    len(answer) / 80, len(answer_terms - query_terms) / len(answer_terms),
                    len(set(inside) & query_capitals), left / max(1, len(passage)), index / max(1, len(sentences) - 1),
                    len(query_terms) / 12, first / len(terms), last / len(terms),
                    forms[first] in TRIM_TYPES, forms[last] in TRIM_TYPES,
                    left == origin + terms[first].start(), right == origin + terms[last].end(),
                    bool(before and before[-1] in TRIM_TYPES), bool(after and after[0] in TRIM_TYPES),
                    *types, *type_match, *(kind == name for name in QUESTION_TYPES))
        result.append(Candidate(left, right, score, tuple(map(float, features))))
    return result
