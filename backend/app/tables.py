"""Recover numeric table cells from aligned embedded PDF text."""
import re
from dataclasses import dataclass
from io import BytesIO
from statistics import median

from pypdf import PdfReader
from pypdf.errors import PdfReadError


SPAN = re.compile(r"\S+(?: \S+)*")
TABLE = re.compile(r"^\s*Table\s+([a-z]?-?\d+(?:[.-]\d+)*[a-z]?)\b", re.I)
TABLE_IN_QUESTION = re.compile(r"\btable\s+([a-z]?-?\d+(?:[.-]\d+)*[a-z]?)\b", re.I)
SELECTORS = re.compile(r'\brow\s+(.+?)\s+(?:and\s+)?(?:the\s+)?column\s+(.+?)\s*\??$', re.I)
PERCENTILE = re.compile(r"\b(\d{1,3}(?:st|nd|rd|th))\s+percentile\b", re.I)
YEAR = re.compile(r"(?<![\d-])((?:19|20)\d{2})(?![\d-])")
YEAR_HEADING = re.compile(r"((?:19|20)\d{2})([a-z*†‡])?")
VALUE = re.compile(r"([a-z*†‡])?([-−+]?[$€£]?\d[\d,]*(?:\.\d+)?%?)([a-z*†‡])?")
MISSING = re.compile(r"[—–-]|N/?A|N|W|X|\(\d+\)", re.I)
DOTS = re.compile(r"(?:\s*\.){2,}\s*$")
UNIT_NAME = (
    r"(?:(?:thousands?|millions?|billions?) (?:of )?)?"
    r"(?:\d{4} dollars|dollars|euros|metric tons|tons|kilograms|grams|liters|gallons|"
    r"kilometers|miles|hours|minutes|seconds|cents per pound|percent|people|households|"
    r"items|units|applications|shipments)"
)
UNITS = re.compile(rf"\b(?:units:\s*|(?:income|data|values|amounts|figures|reported) in\s+)({UNIT_NAME})\b", re.I)
LABEL_UNIT = re.compile(rf"\s*\(({UNIT_NAME}|%)\)\s*$|,\s*({UNIT_NAME})\s*:?\s*$", re.I)
NOTE = re.compile(r"^\s*(\d{1,2}|[*†‡])(?:[.)])?\s+([A-Z][a-z].*)$")
LETTER_NOTE = re.compile(r"^\s*([a-z])([A-Z][a-z].*?[.!?])(?:\s|$)")


@dataclass(frozen=True)
class TableQuery:
    table: str | None
    row: str | None
    column: str | None


@dataclass(frozen=True)
class Footnote:
    marker: str
    text: str
    page: int
    excerpt: str


@dataclass(frozen=True)
class Cell:
    value: str
    row_label: str
    column_heading: str
    unit: str | None
    page: int
    footnotes: tuple[Footnote, ...]
    excerpt: str


def key(text):
    return " ".join(text.strip(" \t'\"“”‘’:.?").casefold().split())


def label_unit(text):
    found = LABEL_UNIT.search(text)
    if not found:
        return text, None
    unit = found[1] or found[2]
    return text[:found.start()].strip(), "percent" if unit == "%" else unit


def parse_table_question(question):
    table = TABLE_IN_QUESTION.search(question)
    table_id = table[1].casefold() if table else None
    selectors = SELECTORS.search(question)
    if selectors:
        return TableQuery(table_id, key(selectors[1]), key(selectors[2]))
    percentiles = list(PERCENTILE.finditer(question))
    years = YEAR.findall(question)
    if percentiles:
        return TableQuery(table_id, years[0] if len(years) == 1 else None,
                          key(percentiles[0].group()) if len(percentiles) == 1 else None)
    if table and re.search(r"\b(?:row|column|cell)\b", question, re.I):
        return TableQuery(table_id, None, None)
    return None


def layout_text(reader, page):
    source = reader.pages[page - 1]
    if source.rotation:
        return ""
    try:
        return source.extract_text(extraction_mode="layout", layout_mode_space_vertically=False)
    except (PdfReadError, ValueError, TypeError, KeyError, IndexError, NotImplementedError):
        return ""


def source_notes(lines, page):
    notes = {}
    active = None
    for line in lines:
        number = NOTE.match(line)
        letter = LETTER_NOTE.match(line)
        if number:
            active, text = number.groups()
            notes.setdefault(active, []).append([text, line.strip()])
        elif letter:
            mark, text = letter.groups()
            excerpt = line.strip()[:letter.end(2) - letter.start(1)]
            notes.setdefault(mark, []).append([text, excerpt])
            active = None
        elif line.lstrip().startswith(("Note:", "Source:", "U.S. Census Bureau")):
            active = None
        elif active and line.strip():
            note = notes[active][-1]
            note[0] += " " + line.strip()
            note[1] += "\n" + line.strip()
    return {mark: Footnote(mark, " ".join(entries[0][0].split()), page, entries[0][1])
            for mark, entries in notes.items() if len(entries) == 1}


def unmark(label, notes):
    year = re.fullmatch(r"((?:19|20)\d{2})(\d{1,2}|[a-z*†‡])", label)
    if year:
        return year[1], (year[2],)
    mark = re.search(r"(?<=[A-Za-z)])(\d{1,2}|[*†‡])$", label)
    if mark and (mark[1] in notes or mark[1] in "*†‡"):
        return label[:mark.start()].strip(), (mark[1],)
    return label, ()


def aligned(left, right):
    return len(left) == len(right) and all(
        abs(a.end() - b.end()) <= 3 or abs(a.start() - b.start()) <= 2
        for a, b in zip(left[1:], right[1:])
    )


def row_groups(lines):
    groups = []
    for index, line in enumerate(lines):
        spans = list(SPAN.finditer(line))
        fields = [span.group() for span in spans[1:]]
        if not fields or not any(VALUE.fullmatch(field) for field in fields):
            continue
        if (not all(VALUE.fullmatch(field) or MISSING.fullmatch(field) for field in fields)
                or all(YEAR_HEADING.fullmatch(field) for field in fields)):
            continue
        if groups:
            last_index, last = groups[-1][-1]
            between = lines[last_index + 1:index]
            if (len(between) <= 2 and all(not item.strip() or item.rstrip().endswith(":") for item in between)
                    and aligned(last, spans)):
                groups[-1].append((index, spans))
                continue
        groups.append([(index, spans)])
    return groups


def midpoint(span):
    return (span.start() + span.end()) / 2


def headers(lines, rows):
    anchors = [median(midpoint(span) for span in column)
               for column in zip(*(spans[1:] for _, spans in rows))]
    parts = [[] for _ in anchors]
    start = rows[0][0]
    for line in reversed(lines[max(0, start - 8):start]):
        found = {}
        collided = set()
        for span in SPAN.finditer(line):
            center = midpoint(span)
            index = min(range(len(anchors)), key=lambda i: abs(center - anchors[i]))
            gaps = [abs(anchors[index] - other) for other in anchors if other != anchors[index]]
            limit = max(5, min(gaps) * 0.48) if gaps else 14
            if abs(center - anchors[index]) > limit:
                continue
            if sum(span.start() < other < span.end() for other in anchors) > 1:
                continue
            if index in found:
                collided.add(index)
            found[index] = span.group()
        for index in collided:
            found.pop(index)
        is_continuation = bool(found and all(re.fullmatch(r"\d+(?:st|nd|rd|th)", v, re.I)
                                             for v in found.values()))
        if len(found) < min(len(anchors), 2) and not is_continuation:
            if any(parts):
                break
            continue
        for index, value in found.items():
            parts[index].insert(0, value)
    return [re.sub(r"(?<=\w)-\s+(?=[a-z])", "", " ".join(words)) for words in parts]


def regions(lines, selected):
    starts = [(i, match[1].casefold()) for i, line in enumerate(lines)
              if (match := TABLE.match(line))]
    if not selected and (not starts or starts[0][0]):
        yield lines[:starts[0][0]] if starts else lines
    for offset, (start, name) in enumerate(starts):
        if selected is None or name == selected:
            end = starts[offset + 1][0] if offset + 1 < len(starts) else len(lines)
            yield lines[start:end]


def cells_in_region(lines, requested, page, continuation):
    for rows in row_groups(lines):
        if len(rows) == 1 and len(rows[0][1]) == 2 and not TABLE.match(lines[0]):
            continue
        headings = headers(lines, rows)
        if not all(headings):
            continue
        before = lines[:rows[0][0]]
        notes = source_notes(lines[rows[-1][0] + 1:], page)
        notes = {**continuation, **notes}
        table_units = UNITS.findall(" ".join(before[-36:]))
        unit = table_units[-1] if table_units else None
        group_marks = ()
        for line in before[-8:]:
            spans = list(SPAN.finditer(line))
            if len(spans) == 1 and len(spans[0].group().split()) >= 4:
                span = spans[0]
                bounds = rows[0][1][1], rows[0][1][-1]
                center = (midpoint(bounds[0]) + midpoint(bounds[1])) / 2
                if span.start() < center < span.end():
                    _, marks = unmark(span.group(), notes)
                    group_marks += marks
        section_unit = None
        previous = rows[0][0] - 1
        for index, spans in rows:
            for line in lines[previous + 1:index]:
                if line.rstrip().endswith(":"):
                    _, section_unit = label_unit(line.strip())
            previous = index
            original_label = DOTS.sub("", spans[0].group()).strip()
            row, row_marks = unmark(original_label, notes)
            row, row_unit = label_unit(row)
            if requested and key(row) != requested.row:
                continue
            for heading, span in zip(headings, spans[1:]):
                column, column_marks = unmark(heading, notes)
                column, column_unit = label_unit(column)
                if requested and key(column) != requested.column:
                    continue
                value = VALUE.fullmatch(span.group())
                # A matched missing/unresolved cell still counts toward ambiguity.
                marks = (*group_marks, *row_marks, *column_marks)
                if value:
                    marks += tuple(mark for mark in (value[1], value[3]) if mark)
                actual_unit = column_unit or row_unit or section_unit or unit
                if column_unit is None and value and value[2].endswith("%"):
                    actual_unit = "percent"
                if re.fullmatch(r"\d+(?:st|nd|rd|th)/\d+(?:st|nd|rd|th)", column, re.I):
                    actual_unit = "ratio"
                if not value or (requested and not actual_unit) or any(mark not in notes for mark in marks):
                    yield None
                    continue
                yield Cell(value[2], row, column, actual_unit, page,
                           tuple(notes[mark] for mark in dict.fromkeys(marks)),
                           lines[index].strip())


def table_regions(document, table=None, row=None):
    reader = PdfReader(BytesIO(document.original))
    cache = {}

    def layout(page):
        if page not in cache:
            cache[page] = (layout_text(reader, page) or "").splitlines()
        return cache[page]

    for page in document.pages:
        if page.status != "readable":
            continue
        page_text = key(page.text)
        if table and not re.search(rf"\btable\s+{re.escape(table)}\b", page_text):
            continue
        if row and row not in page_text:
            continue
        lines = layout(page.number)
        continued = {}
        # Short chapter titles repeated on the next physical page can carry lettered notes.
        if lines and page.number < len(reader.pages):
            title = lines[0].strip()
            if title.isupper() and len(title.split()) <= 4:
                next_page = layout(page.number + 1)
                if next_page and next_page[0].strip() == title:
                    continued = {mark: note for mark, note in source_notes(next_page, page.number + 1).items()
                                 if mark.isalpha()}
        for region in regions(lines, table):
            yield region, page.number, continued


def extract_table_cells(document):
    for region, page, continued in table_regions(document):
        yield from (cell for cell in cells_in_region(region, None, page, continued) if cell is not None)


def find_table_cell(document, requested):
    if not requested.row or not requested.column:
        return None, "Specify one row label and one column heading to verify a table value."
    matches = []
    for region, page, continued in table_regions(document, requested.table, requested.row):
        try:
            matches.extend(cells_in_region(region, requested, page, continued))
        except (ValueError, TypeError, KeyError, IndexError, NotImplementedError):
            continue
    if len(matches) > 1:
        return None, "Table value could not be verified because more than one cell matches."
    if len(matches) == 1 and matches[0] is not None:
        return matches[0], "Table value verified from aligned PDF text."
    return None, "Table value could not be verified for the requested row and column."

