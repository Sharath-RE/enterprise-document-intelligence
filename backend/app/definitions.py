"""Extract explicit or clearly labeled definitions with their original wording."""
import re
from dataclasses import dataclass

from backend.app.text import text_blocks, sentences


QUESTIONS = (
    re.compile(r"what does (.+?) mean(?: here| in (?:this|the) (?:pdf|document|report))?\??", re.I),
    re.compile(r"how is (.+?) defined(?: here| in (?:this|the) (?:pdf|document|report))?\??", re.I),
    re.compile(r"what is the definition of (.+?)(?: here| in (?:this|the) (?:pdf|document|report))?\??", re.I),
)
CONTEXT = re.compile(r"^(?:For|In|Under|As used in) [^.!?;]{1,100},\s+", re.I)
QUALIFIER = re.compile(
    r"^(?:This|That|These|It|They)\b[^.!?]{0,85}\b"
    r"(?:may|must|cannot|only if|unless|except|provided that|does not|do not)\b",
    re.I,
)
SECTION = re.compile(r"^[\w][\w /()&–-]{1,70}:$|^[A-Z][A-Z /&–-]{3,70}$")
CLASSIFIES = re.compile(
    r"^([\w -]{2,64}?) (?:is (?:an?|the)|are (?:the|a)|consists? of|"
    r"combines?|refers? to|denotes?)\s+\S",
    re.I,
)
CLASS_WORDING = re.compile(
    r"^(?:is|are) (?:an?|the) (?:type|kind|form|class|category|composition|combination|method|process|"
    r"system|arrangement|interval|period|measure|limit)\b"
    r"|^(?:consists? of|combines?|refers? to|denotes?)\b", re.I,
)
FUNCTION_WORDS = {"a", "an", "the", "of", "for", "in", "on", "and", "or", "to"}


@dataclass(frozen=True)
class Definition:
    page: int
    excerpt: str
    context: str | None


def normalize_term(text):
    return text.strip(" \t'\"“”‘’")


def requested_term(query):
    for pattern in QUESTIONS:
        matched = pattern.fullmatch(query)
        if matched:
            return normalize_term(matched[1])
    return None


def word_pattern(term):
    return r"(?<!\w)" + r"\s+".join(re.escape(part) for part in term.split()) + r"(?!\w)"


def source_sentences(block):
    previous = None
    for sentence in sentences(block):
        if previous is not None and QUALIFIER.search(sentence):
            previous += " " + sentence
        else:
            if previous is not None:
                yield previous
            previous = sentence
    if previous is not None:
        yield previous


def complete_statement(text):
    return bool(text and len(text.split()) >= 4 and text.endswith((".", ".”", ".’", '."'))
                and "?" not in text)


def labeled_definition(term, body, delimiter):
    if not complete_statement(body):
        return False
    if delimiter == ":" and re.match(r"^(?:an?|the)\s+\w+", body, re.I):
        return True
    match = CLASSIFIES.search(body)
    if not match:
        return False
    subject = set(re.findall(r"\w+", match[1].casefold())) - FUNCTION_WORDS
    terms = set(re.findall(r"\w+", term.casefold())) - FUNCTION_WORDS
    if re.search(word_pattern(term), match[1], re.I):
        return True
    predicate = body[match.end(1):].lstrip()
    return bool((subject & terms or subject in ({"it"}, {"they"})) and CLASS_WORDING.search(predicate))


def headings_and_text(text):
    headings, lines = [], []
    position = 0
    for line in text.splitlines():
        line = " ".join(line.split())
        if not line:
            continue
        if SECTION.fullmatch(line):
            headings.append((position, line.rstrip(":")))
        lines.append(line)
        position += len(line) + 1
    return headings, " ".join(lines)


def definition_blocks(text):
    # Standalone section headings start new prose blocks without changing quotations.
    return text_blocks("\n".join("" if SECTION.fullmatch(line.strip()) else line
                                 for line in text.splitlines()))


def find_definitions(pages, term):
    target = word_pattern(term)
    explicit = re.compile(
        rf'^(?:an?\s+|the\s+(?:term\s+)?)?[“"\']?{target}[”"\']?'
        r'(?:\s+\([^()?!]{1,80}\))?\s+'
        r'(?:means|may mean|refers to|can refer to|is defined as)\s+\S',
        re.I,
    )
    label = re.compile(
        rf"^[ \t]*{target}[ \t]*(?:(?P<separator>[.:])(?=\s|$)|(?=\r?$))",
        re.I | re.M,
    )
    seen = set()
    for page in pages:
        if not page.text:
            continue
        hits = []
        for block in definition_blocks(page.text):
            for statement in source_sentences(block):
                scope = CONTEXT.match(statement)
                clause = statement[scope.end():] if scope else statement
                if explicit.search(clause) and complete_statement(statement):
                    hits.append(statement)
        for match in label.finditer(page.text):
            body = next(text_blocks(page.text[match.end():]), "")
            statement = next(source_sentences(body), "")
            if labeled_definition(term, statement, match["separator"]):
                hits.append(" ".join(match.group().split()) + " " + statement)
        if not hits:
            continue
        headings, flat = headings_and_text(page.text)
        for excerpt in sorted(set(hits), key=lambda text: (flat.find(text), text)):
            offset = flat.find(excerpt)
            if offset < 0:
                continue
            context = next((name for start, name in reversed(headings) if start < offset), None)
            scope = CONTEXT.match(excerpt)
            if scope:
                context = scope.group().strip(" ,")
            signature = excerpt.casefold(), context
            if signature not in seen:
                seen.add(signature)
                yield Definition(page.number, excerpt, context)

