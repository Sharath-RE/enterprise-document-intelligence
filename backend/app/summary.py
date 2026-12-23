import math
import re
from collections import Counter
from dataclasses import dataclass

from backend.app.review import QUESTION_WORDS, layout_citation, page_citation
from backend.app.records import record_key, recorded_rows
from backend.app.search.ranked_search import search_words
from backend.app.text import contextual_sentences, text_blocks


DOT_LEADER = re.compile(r"(?:\.\s*){4}")
ENDING = re.compile(r"[.!?](?:\d{1,2}|[\"”’])?$")
QUALIFICATION = re.compile(
    r"\b(?:unless|only if|up to|except(?:ion|ions)?|provided that|must|not applicable)\b",
    re.I,
)
INLINE_LABEL = re.compile(r"^([A-Z][\w ()/-]+\.)\s+(?=[A-Z])")
FIVE = 5
DETAIL_COUNT = 10
NUMBER_WORDS = dict(zip(
    "one two three four five six seven eight nine ten eleven twelve".split(), range(1, 13)
))
CONCISE_ASK = re.compile(
    r"summari[sz]e (?:this|the)(?: (?:pdf|document|report))?"
    r"(?: in (\d{1,2}|[a-z]+) (?:(?:simple|brief|key) )?points?)?[.!?]?", re.I,
)
DETAILED_ASK = re.compile(
    r"(?:(?:give me|provide|write) )?(?:a )?detailed summary"
    r"(?: of (?:this|the) (?:pdf|document|report))?[.!?]?", re.I,
)
TABLE_CAPTION = re.compile(r"^Table\s+[A-Z]?-?\d+(?:[.-]\d+)*[A-Z]?\.(?:\s|$)", re.I)
NON_PROSE_HEADING = re.compile(
    r"(?:table of )?contents|acknowledg(?:e)?ments|references(?: cited)?|bibliography", re.I,
)
ABSTRACT = re.compile(r"abstract|executive summary", re.I)
REFERENCES = re.compile(r"references(?: cited)?|bibliography", re.I)
APPENDIX = re.compile(r"appendix\b", re.I)
AFTER_ABSTRACT = re.compile(r"introduction|background|methods(?: and materials)?", re.I)
HIGHLIGHTS = re.compile(r"abstract|executive summary|highlights|summary(?: and conclusions?)?|conclusions?", re.I)
ENCODED_GLYPH = re.compile(r"/[a-z]+\.(?:tab|oldstyle)\b", re.I)
MEASUREMENT = re.compile(
    r"[$£€]\s*\d[\d,.]*|\b\d[\d,.]*\s*(?:percent|%|mgal/d|million|billion|thousand|"
    r"liters|gallons|metric tons|kilograms|megawatts)\b", re.I,
)
RESULT_VERB = re.compile(
    r"\b(?:was|were|estimated|total(?:ed|led)|accounted for|increased|decreased|"
    r"fell|rose|reached|reported|declined)\b", re.I,
)
SPLIT_CONNECTOR = re.compile(r"\b(?:with|and|or|if|unless|the|of|to|by|for|from|at|under)\s*$", re.I)
RULE = re.compile(r"\b(?:must|shall|required|prohibited|due|no later than)\b", re.I)
DEADLINE = re.compile(r"\b(?:within|before|no later than|by)\b.{0,30}\b(?:\d+|days?|weeks?|months?|years?)\b", re.I)
DOCUMENT_SCOPE = re.compile(r"^(?:all|every|each|throughout this|for all|in all)\b", re.I)
FOLLOW_ON_EXCEPTION = re.compile(
    r"^(?:Exceptions?\s*:|Unless\b|Only if\b|"
    r"(?:This|That) (?:rule|deadline|requirement)\b[^.!?]{0,65}\b(?:unless|only if|except)\b)",
    re.I,
)
CRITICAL_TERMS = re.compile(r"\b(?:\d+(?:[.,]\d+)*|not|without|unless|except|only)\b", re.I)
LIMITING_TERMS = re.compile(r"\b(?:only|most|likely|roughly|nearly|limited to|does not|did not|"
                            r"cannot|could not|may|remains?|excluded?)\b", re.I)
CELL_NUMBER = re.compile(r"(?<!\S)[-−+]?\d[\d,.]*%?(?!\S)")
HEADING_WORD = re.compile(r"[A-Z][\w-]*|of|and|for|in|to|the|on|by|with")


def page_sentences(text):
    for block in text_blocks(text):
        yield from contextual_sentences(block)


def summary_sentences(text):
    lines = ["" if HIGHLIGHTS.fullmatch(line.strip()) or ABSTRACT.fullmatch(line.strip())
             else line for line in text.splitlines()]
    text = "\n".join(lines)
    labels = []
    for index, line in enumerate(lines):
        match = INLINE_LABEL.match(line.strip())
        previous = lines[index - 1].strip() if index else ""
        starts_at_boundary = not previous or previous.endswith(":") or ENDING.search(previous)
        if match and starts_at_boundary and 2 <= len(match[1].split()) <= 7:
            labels.append((index, match[1]))
    if len(labels) < 2:
        yield from ((sentence, 0.0) for sentence in page_sentences(text))
        return

    starts = dict(labels)
    fragments = []
    for index, line in enumerate(lines):
        if index in starts:
            fragments.append("")
        fragments.append(line)
    label_weights = {key: 2.0 + (rank + 1) / len(labels)
                     for rank, (_, key) in enumerate(labels)}
    for block in text_blocks("\n".join(fragments)):
        parts = list(contextual_sentences(block))
        if len(parts) > 1 and parts[0] in label_weights:
            yield parts[0] + " " + parts[1], label_weights[parts[0]]
            parts = parts[2:]
        yield from ((sentence, 0.0) for sentence in parts)


def prose_sentence(sentence, max_words=85):
    words = sentence.split()
    tokens = re.findall(r"\d[\d,.]*|[^\W\d_]+", sentence)
    meaningful = sum(token.isalpha() and len(token) >= 3 for token in tokens)
    numbers = sum(token[0].isdigit() for token in tokens)
    initial_word = next((token for token in tokens if token.isalpha()), "")
    return (4 <= len(words) <= max_words and ENDING.search(sentence)
            and not DOT_LEADER.search(sentence)
            and not ENCODED_GLYPH.search(sentence)
            and initial_word[:1].isupper()
            and meaningful >= 4 and numbers * 3 <= len(tokens))


def edge_key(line):
    if not line or ENDING.search(line) or len(line) > 120:
        return None
    key = re.sub(r"^\d+\s+|\s+\d+$", "", line).casefold()
    return key if len(key.split()) >= 3 else None


def pagination(line):
    return bool(re.fullmatch(r"(?:page\s+)?\d{1,3}(?:\s+of\s+\d{1,3})?", line, re.I))


def page_bodies(pages):
    lines_by_page = [[line.strip() for line in page.text.splitlines()] for page in pages]
    edge_counts = Counter(
        key for lines in lines_by_page
        for key in {edge_key(line) for line in (lines[:2] + lines[-2:])} if key
    )
    for page, lines in zip(pages, lines_by_page):
        first, last = 0, len(lines)
        while first < last and (edge_counts[edge_key(lines[first])] >= 3 or pagination(lines[first])):
            first += 1
        while first < last and (edge_counts[edge_key(lines[last - 1])] >= 3 or pagination(lines[last - 1])):
            last -= 1
        yield page.number, "\n".join(lines[first:last])


def layout_fragments(lines):
    if len(lines) < 20:
        return False
    short_lines = sum(len(line.split()) <= 2 for line in lines)
    dotted_rows = sum(bool(DOT_LEADER.search(line)) for line in lines)
    return short_lines * 3 >= len(lines) * 2 or dotted_rows * 5 >= len(lines)


def requested_summary(query):
    if DETAILED_ASK.fullmatch(query):
        return "detailed", DETAIL_COUNT
    match = CONCISE_ASK.fullmatch(query)
    if match:
        count = match[1]
        if not count:
            return "concise", FIVE
        if count.isascii() and count.isdecimal():
            return "concise", int(count)
        if count.casefold() in NUMBER_WORDS:
            return "concise", NUMBER_WORDS[count.casefold()]
    return None


@dataclass(frozen=True)
class SummaryCandidate:
    excerpts: tuple[tuple[int, str], ...]
    text: str
    words: set[str]
    critical: tuple[str, ...]
    priority: float

    @property
    def page(self):
        return self.excerpts[0][0]


def summary_text(excerpts):
    return " ".join(" ".join(excerpt.split()) for _, excerpt in excerpts)


def prose_after_table(text):
    lines = text.splitlines()
    nonempty_lines = [(index, line) for index, line in enumerate(lines) if line]
    for (_, previous), (index, line) in zip(nonempty_lines, nonempty_lines[1:]):
        heading = line.split()
        if not (2 <= len(heading) <= 8 and heading[0][0].isupper()
                and all(HEADING_WORD.fullmatch(word) for word in heading)):
            continue
        cells = len(CELL_NUMBER.findall(previous))
        if cells < 3 or cells * 2 <= len(previous.split()):
            continue
        sentences = list(summary_sentences("\n".join(lines[index + 1:])))
        complete = [sentence for sentence, _ in sentences[:4] if prose_sentence(sentence)]
        if len(complete) >= 2:
            return sentences
    return []


def candidate_pages(document, recover_mixed=False):
    bodies = list(page_bodies(document.pages))
    abstract_page = next((
        number for number, text in bodies
        if number <= max(1, len(bodies) // 2) and any(ABSTRACT.fullmatch(line) for line in text.splitlines())
    ), None)
    prose = []
    in_references = False
    for number, text in bodies:
        lines = [line for line in text.splitlines() if line]
        if any(REFERENCES.fullmatch(line) for line in lines[:4]):
            in_references = True
        elif any(APPENDIX.match(line) for line in lines[:4]):
            in_references = False
        if (not lines or in_references or (abstract_page is not None and number < abstract_page)
                or any(NON_PROSE_HEADING.fullmatch(line) for line in lines[:4])):
            prose.append((number, "barrier", [], False))
        elif layout_fragments(lines) or any(TABLE_CAPTION.match(line) for line in lines[:3]):
            sentences = prose_after_table(text) if recover_mixed and any(
                TABLE_CAPTION.match(line) for line in lines[:3]
            ) else []
            prose.append((number, "prose" if sentences else "table", sentences, False))
        else:
            highlighted = any(HIGHLIGHTS.fullmatch(line) for line in lines)
            sentences = list(summary_sentences(text))
            if number == abstract_page:
                abstract_start = next(i for i, line in enumerate(lines) if ABSTRACT.fullmatch(line))
                abstract_end = next((i for i in range(abstract_start + 1, len(lines))
                                     if AFTER_ABSTRACT.fullmatch(lines[i])), len(lines))
                lead = " ".join(" ".join(lines[abstract_start + 1:abstract_end]).split())
                rank = 0
                for i, (sentence, weight) in enumerate(sentences):
                    if sentence in lead and prose_sentence(sentence):
                        if MEASUREMENT.search(sentence) and RESULT_VERB.search(sentence):
                            sentences[i] = sentence, weight + max(0, 5 - rank)
                        rank += 1
            prose.append((number, "prose", sentences, highlighted))
    return prose


def attached_points(pages):
    paired = {}
    consumed = set()
    previous = None
    for page, kind, sentences, _ in pages:
        if kind == "table":
            continue
        if not sentences:
            previous = None
            continue
        if previous:
            prior_page, prior = previous
            last = len(prior) - 1
            tail, head = prior[last][0], sentences[0][0]
            continuation = (not ENDING.search(tail) and SPLIT_CONNECTOR.search(tail)
                            and head[:1].islower() and ENDING.search(head))
            exception = (page == prior_page + 1 and ENDING.search(tail)
                         and RULE.search(tail) and FOLLOW_ON_EXCEPTION.search(head)
                         and ENDING.search(head))
            if (continuation or exception) and (prior_page, last) not in consumed:
                paired[prior_page, last] = (page, head)
                consumed.add((page, 0))
        previous = page, sentences
    return paired, consumed


def scored_candidates(document, pages):
    attached, consumed = attached_points(pages)
    candidates = []
    word_pages = Counter()
    repeated = Counter()
    for page, _, sentences, highlighted in pages:
        words_on_page = set()
        for index, (sentence, label_weight) in enumerate(sentences):
            location = page, index
            if location in consumed:
                continue
            excerpts = ((page, sentence),)
            if location in attached:
                excerpts += (attached[location],)
            text = summary_text(excerpts)
            if not prose_sentence(text, max_words=150 if len(excerpts) > 1 else 85):
                continue
            words = search_words(text) - QUESTION_WORDS
            if not words:
                continue
            words_on_page.update(words)
            repeated[text.casefold()] += 1
            priority = label_weight
            if highlighted:
                priority += 1
            if MEASUREMENT.search(text) and RESULT_VERB.search(text):
                priority += 4 if highlighted else 1.8
            if RULE.search(text) and DEADLINE.search(text):
                priority += 2
            if len(excerpts) > 1:
                priority += 2.5
            if len(text.split()) <= 38:
                priority += 0.15
            critical = tuple(CRITICAL_TERMS.findall(text.casefold()))
            candidates.append(SummaryCandidate(excerpts, text, words, critical, priority))
        word_pages.update(words_on_page)

    scores = []
    for point in candidates:
        weight = math.fsum(math.log1p(len(document.pages) / word_pages[word])
                           for word in point.words) / len(point.words)
        weight += point.priority - math.log(repeated[point.text.casefold()])
        if QUALIFICATION.search(point.text):
            weight += 2
            if DOCUMENT_SCOPE.match(point.text):
                weight += 2
        if re.search(r"\b(?:findings?|conclusions?|results?|highlights?)\b", point.text, re.I):
            weight += 0.5
        scores.append(weight)
    return candidates, scores


def overlap(left, right):
    return len(left.words & right.words)


def duplicates(left, right):
    return (left.critical == right.critical
            and overlap(left, right) >= 0.8 * len(left.words | right.words))


def detailed_additions(candidates, scores, initial, pool, slots):
    selected = list(initial)
    remaining = [index for index in pool if index not in selected]
    # Sentence-level features are fixed across the successive novelty comparisons.
    salience = {}
    for index in remaining:
        point = candidates[index]
        has_result = MEASUREMENT.search(point.text) and RESULT_VERB.search(point.text)
        size = len(point.text.split())
        qualified = LIMITING_TERMS.search(point.text) and (has_result or size >= 15)
        fragment_risk = size < 7 and not (has_result or RULE.search(point.text))
        salience[index] = (min(scores[index], 6.0) + 1.2 * bool(has_result)
                           + bool(qualified) + 1.5 * (len(point.excerpts) > 1) - 2 * fragment_risk)

    def marginal_score(index):
        point = candidates[index]
        similarity = max((overlap(point, candidates[chosen]) /
                          min(len(point.words), len(candidates[chosen].words))
                          for chosen in selected), default=0)
        # Bounded salience gives a distinct, supported finding a chance after the lead points.
        return salience[index] - 4.0 * similarity

    while remaining and slots:
        remaining = [index for index in remaining if not any(
            duplicates(candidates[index], candidates[chosen]) for chosen in selected)]
        if not remaining:
            break
        best = max(remaining, key=marginal_score)
        selected.append(best)
        remaining.remove(best)
        slots -= 1
    return selected


def recorded_summary(document, count):
    unique = {}
    for row in recorded_rows(document):
        unique.setdefault((record_key(row.label), row.value, row.unit), row)
    by_page = {}
    for row in unique.values():
        by_page.setdefault(row.page, []).append(row)
    if not by_page:
        return []

    # Start with a result per part of the report before adding further rows from a page.
    pages = list(by_page)
    if len(pages) > FIVE:
        leads = [pages[index * (len(pages) - 1) // (FIVE - 1)] for index in range(FIVE)]
        pages = leads + [page for page in pages if page not in leads]
    ordered = []
    for offset in range(max(map(len, by_page.values()))):
        ordered.extend(by_page[page][offset] for page in pages if offset < len(by_page[page]))
        if len(ordered) >= count:
            break
    return [{"text": row.finding, "citations": [layout_citation(document, row.page, row.excerpt)]}
            for row in sorted(ordered[:count], key=lambda row: row.page)]


def summary_result(document, items, count, mode):
    return {
        "status": "found" if items else "insufficient_evidence",
        "summary_mode": mode,
        "summary_items": items,
        "points": [item["citations"][0] for item in items],
        "requested_points": count,
        "unavailable_pages": document.unavailable_pages,
    }


def summarize_document(document, count, mode="concise"):
    if type(count) is not int or not 1 <= count <= 50:
        raise ValueError("Enter a summary point count from 1 to 50.")
    if mode not in ("concise", "detailed"):
        raise ValueError("Choose concise or detailed summary mode.")

    if items := recorded_summary(document, count):
        return summary_result(document, items, count, mode)

    pages = candidate_pages(document)
    candidates, scores = scored_candidates(document, pages)
    selected = []

    def add_best(group):
        for index in sorted(group, key=lambda entry: (-scores[entry], entry)):
            point = candidates[index]
            if any(index == chosen or duplicates(point, candidates[chosen]) for chosen in selected):
                continue
            selected.append(index)
            return True
        return False

    def fill(target):
        group_count = min(target, len(document.pages), len(candidates))
        if not group_count:
            return
        groups = [[] for _ in range(group_count)]
        for index, point in enumerate(candidates):
            group = (point.page - 1) * group_count // len(document.pages)
            groups[group].append(index)
        occupied = {(candidates[index].page - 1) * group_count // len(document.pages)
                    for index in selected}
        for group, indices in enumerate(groups):
            if group not in occupied and len(selected) < target:
                add_best(indices)
        while len(selected) < target and add_best(range(len(candidates))):
            pass

    fill(min(FIVE, count) if mode == "detailed" else count)
    if mode == "detailed" and count > FIVE:
        recovered_pages = candidate_pages(document, recover_mixed=True)
        if recovered_pages != pages:
            recovered, recovered_scores = scored_candidates(document, recovered_pages)
            existing = {point.excerpts for point in candidates}
            # Use the recovered pair as a unit if its fragment had qualified by itself.
            fragments = {point.excerpts[:1] for point in recovered if len(point.excerpts) > 1}
            eligible = set(selected)
            eligible.update(index for index, point in enumerate(candidates)
                            if point.excerpts not in fragments)
            for point, score in zip(recovered, recovered_scores):
                if point.excerpts not in existing:
                    eligible.add(len(candidates))
                    candidates.append(point)
                    scores.append(score)
            pool = sorted(eligible)
        else:
            pool = range(len(candidates))
        selected = detailed_additions(candidates, scores, selected, pool, count - len(selected))

    items = []
    for index in sorted(selected, key=lambda i: (candidates[i].page, i)):
        point = candidates[index]
        citations = [page_citation(document, page, excerpt) for page, excerpt in point.excerpts]
        items.append({"text": point.text, "citations": citations})
    return summary_result(document, items, count, mode)
