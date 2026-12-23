"""Read explicit fields and recorded measurements from aligned PDF text."""
import re
from dataclasses import dataclass, replace
from io import BytesIO

from pypdf import PdfReader

from backend.app.tables import SPAN, layout_text


LABEL = re.compile(r"(?:^| {2,})([^\W\d_][\w .()/&-]{0,42}?)\s*:\s*")
FIELD_QUESTION = re.compile(r"(?:what (?:is|was|are|were)|what['’]s|give me|show me) (?:the )?(.+?)[?.!]*$", re.I)
FIELD_SUFFIX = re.compile(r" (?:listed |shown |recorded )?(?:in|from) (?:this|the) (?:pdf|report|document)$", re.I)
FIELD_TYPE = re.compile(r"(?:^| )(?:name|date|status|number|identifier|id|reference)$", re.I)
EMPTY_VALUES = {"-", "—", "n/a", "na", "none", "unknown", "not available", "not supplied", "not reported"}
FIELD_ALIASES = {
    "patient name": (("patient name", "name of patient"), ("name",)),
    "name of the patient": (("patient name", "name of patient"), ("name",)),
    "report date": (("report date", "date reported", "reported on", "reported date", "reporting date", "date of report"), ("date",)),
    "date of the report": (("report date", "date reported", "reported on", "reported date", "reporting date", "date of report"), ("date",)),
    "report status": (("report status", "reporting status", "status of report"), ("status",)),
}
REPORT_CONTEXT = {"patient name", "report date", "report status", "report number", "report id",
                  "reported on", "test asked", "test requested"}
REPORT_DATE = re.compile(r"(?:\d{1,2}[ /.-]+[A-Za-z]{3,9}[ /,.-]+\d{2,4}|[A-Za-z]{3,9} +\d{1,2},? +\d{4}|\d{1,4}[-/.]\d{1,2}[-/.]\d{1,4})\b")
DEMOGRAPHIC_SUFFIX = re.compile(r"\s*\(\s*\d{1,3}\s*(?:y|yrs?|years?)\s*/\s*(?:m|f|male|female|x)\s*\)$", re.I)
RESULT_HEAD = re.compile(r"\b(?:tests?(?: (?:name|description))?|measurement|analyte|parameter|metric|inspection item)\b", re.I)
VALUE_HEAD = re.compile(r"\b(?:observed value|measured value|result|value)s?\b", re.I)
REFERENCE_VALUE = re.compile(r"\b(?:reference|expected|target|nominal|threshold|limit)\s+(?:value|result)s?\b", re.I)
UNIT_HEAD = re.compile(r"\bunits?\b|\bunits(?=technology|method)", re.I)
METHOD_HEAD = re.compile(r"\b(?:technique|technology|method(?:ology)?)\b|\bunits(?=technology|method)", re.I)
REFERENCE_HEAD = re.compile(r"(?:(?:bio(?:logical)?\.?\s*)?ref(?:erence)?\.?\s*|normal\s+)(?:interval|range)s?\.?", re.I)
REFERENCE_COLUMN = re.compile(r"^\s*(?:ref(?:erence)?\.?|range)s?\s*$", re.I)
FLAG_HEAD = re.compile(r"^\s*(?:flags?|indicator|interpretation)\s*$", re.I)
NUMBER = r"[+-]?\d+(?:[.,]\d+)*"
OBSERVED = re.compile(rf"(?:[<>≤≥]\s*)?{NUMBER}")
QUALITATIVE = re.compile(r"(?:non[ -]?)?reactive|positive|negative|(?:not )?detected|normal|indeterminate", re.I)
REFERENCE = re.compile(rf"(?:[<>≤≥]\s*{NUMBER}|{NUMBER}\s*(?:[-–−]|to)\s*{NUMBER})", re.I)
UNIT = re.compile(r"(?: (?=[^\n]*[A-Za-z%°µμ]) [%°µμ\w][%°µμ\w^./ −-]{0,25} | -)", re.X)


@dataclass(frozen=True)
class Field:
    label: str
    value: str
    page: int
    excerpt: str


@dataclass(frozen=True)
class ResultRow:
    label: str
    value: str
    unit: str
    references: tuple[str, ...]
    page: int
    excerpt: str

    @property
    def answer(self):
        return f"{self.value} {self.unit}" if self.unit and self.unit != "-" else self.value

    @property
    def finding(self):
        return f"{self.label}: {self.answer}"


def record_key(text):
    return " ".join(re.findall(r"[^\W_]+", text.casefold()))


def requested_label(query):
    if re.fullmatch(r"who (?:is|was) the patient\??", query, re.I):
        return "patient name"
    if re.fullmatch(r"when was (?:the )?report (?:issued|reported|released)\??", query, re.I):
        return "report date"
    match = FIELD_QUESTION.fullmatch(query)
    if not match and not FIELD_TYPE.search(query.rstrip("?.!")):
        return None
    label = FIELD_SUFFIX.sub("", match[1] if match else query.rstrip("?.!")).strip(" \"'“”‘’")
    label = re.sub(r"(?<=\w)['’]s\b|\s+(?:listed|shown|recorded)$", "", label, flags=re.I)
    if len(label.split()) <= 12:
        return label
    return None


def requested_result(label):
    label = re.sub(r"^(?:observed |measured |test )?(?:value|result|reading) (?:of|for) (?:the )?", "", label, flags=re.I)
    return re.sub(r" (?:value|result|reading)$", "", label, flags=re.I)


def fields_in_line(line, page):
    labels = list(LABEL.finditer(line))
    for index, label in enumerate(labels):
        end = labels[index + 1].start() if index + 1 < len(labels) else len(line)
        words = SPAN.search(line[label.end():end])
        value = words.group() if words else ""
        if value and value.casefold().strip(" .") not in EMPTY_VALUES:
            excerpt = line[label.start(1):label.end() + words.end()].strip()
            yield Field(label[1].strip(), value, page, excerpt)


def labeled_fields(document):
    reader = PdfReader(BytesIO(document.original))
    for page in document.pages:
        if page.status == "readable":
            for line in (layout_text(reader, page.number) or "").splitlines():
                yield from fields_in_line(line, page.number)


def find_field(document, label):
    name = record_key(label)
    priorities = FIELD_ALIASES.get(name, ((name,),))
    label_keys = {f" {field} " for group in priorities for field in group}
    generic_fallbacks = priorities[-1] if len(priorities) > 1 else ()
    reader = None
    fields = []
    for page in document.pages:
        text = f" {record_key(page.text)} "
        if not any(key in text for key in label_keys):
            continue
        reader = reader or PdfReader(BytesIO(document.original))
        aligned = (layout_text(reader, page.number) or "").splitlines()
        page_fields = [(record_key(field.label), field) for line in aligned for field in fields_in_line(line, page.number)]
        context = {key for key, _ in page_fields}
        fields.extend(field for key, field in page_fields if f" {key} " in label_keys
                      and (key not in generic_fallbacks or context & REPORT_CONTEXT))
    for group in priorities:
        matches = [field for field in fields if record_key(field.label) in group]
        if name in {"report date", "date of the report"}:
            matches = [replace(field, value=value) for field in matches if (value := date_value(field.value))]
        elif name in {"name", "patient name", "name of the patient"}:
            matches = [replace(field, value=DEMOGRAPHIC_SUFFIX.sub("", field.value)) for field in matches]
        if matches:
            if len({record_key(field.value) for field in matches}) == 1:
                return matches[0], False
            return None, True
    return None, False


def date_value(value):
    match = REPORT_DATE.match(value)
    if match and re.fullmatch(r"(?:\s+\d{1,2}:\d{2}(?::\d{2})?(?:\s*[AP]M)?)?", value[match.end():], re.I):
        return re.sub(r"\s*,\s*", " ", match.group())
    return None


def range_line(line):
    text = line.strip()
    label, separator, value = text.partition(":")
    candidate = value.strip() if separator else text
    if separator and (not label.strip() or len(label.split()) > 5):
        return False
    return bool(REFERENCE.match(candidate) or QUALITATIVE.fullmatch(candidate))


def result_columns(line):
    slots = {}
    for span in SPAN.finditer(line):
        title = span.group()
        roles = [name for name, pattern in (("label", RESULT_HEAD), ("value", VALUE_HEAD),
                 ("unit", UNIT_HEAD), ("reference", REFERENCE_HEAD), ("method", METHOD_HEAD), ("flag", FLAG_HEAD))
                 if pattern.search(REFERENCE_VALUE.sub("", title) if name == "value" else title)]
        if not roles and REFERENCE_COLUMN.fullmatch(title):
            roles.append("reference")
        if len(roles) == 1:
            if roles[0] in slots:
                return None
            slots[roles[0]] = span.start()
    return slots if {"label", "value"} <= slots.keys() else None


def aligned_result(spans, columns):
    cells = {}
    for span in spans:
        text = span.group()
        compatible = [role for role, position in columns.items() if abs(span.start() - position) <= 12
                      and (role != "value" or OBSERVED.fullmatch(text) or QUALITATIVE.fullmatch(text))
                      and (role != "unit" or UNIT.fullmatch(text))
                      and (role != "reference" or range_line(text))
                      and (role != "flag" or re.fullmatch(r"[HL*]|high|low|normal|abnormal|critical", text, re.I))]
        if not compatible:
            return None
        role = min(compatible, key=lambda key: abs(span.start() - columns[key]))
        if role in cells:
            return None
        cells[role] = text
    if not {"label", "value"} <= cells.keys() or ("unit" in columns and "unit" not in cells
                                                  and not QUALITATIVE.fullmatch(cells["value"])):
        return None
    return cells["label"], cells["value"], cells.get("unit", ""), ([cells["reference"]] if "reference" in cells else [])


def rows_in_layout(lines, page):
    for head, line in enumerate(lines):
        observed_head = REFERENCE_VALUE.sub("", line)
        if not (RESULT_HEAD.search(line) and VALUE_HEAD.search(observed_head)
                and (UNIT_HEAD.search(line) or REFERENCE_HEAD.search(line))):
            continue
        # These formats have a row label, optionally a method, then a value and unit.
        # Accept only an exact slot count and keep ambiguous merged cells out of evidence.
        value_slot = 2 if METHOD_HEAD.search(line) else 1
        columns = result_columns(line)
        # A fused heading or an unrecognized extra column requires the original bounded slot parser.
        if columns and len(columns) != len(list(SPAN.finditer(line))):
            columns = None
        anchors = None
        for index in range(head + 1, len(lines)):
            raw = lines[index].strip()
            if RESULT_HEAD.search(raw) and VALUE_HEAD.search(raw):
                break
            spans = list(SPAN.finditer(lines[index]))
            cells = [span.group() for span in spans]
            if columns:
                aligned = aligned_result(spans, columns)
                if aligned:
                    label, value, unit, reference = aligned
                else:
                    continue
            else:
                if not UNIT_HEAD.search(line) or len(cells) not in (value_slot + 2, value_slot + 3):
                    continue
                label = cells[0]
                value, unit, *reference = cells[value_slot:]
            if not reference and REFERENCE_HEAD.search(line) and (fused := REFERENCE.match(unit)):
                reference = [unit]
                unit = unit[fused.end():].strip()
            if (not re.match(r"[A-Za-z]", label) or len(label.split()) > 12 or ":" in label
                    or not (OBSERVED.fullmatch(value) or QUALITATIVE.fullmatch(value))
                    or (unit and not UNIT.fullmatch(unit))):
                continue
            if reference and (not (columns and "reference" in columns or REFERENCE_HEAD.search(line))
                              or not range_line(reference[0])):
                continue
            positions = () if columns else tuple(spans[slot].start() for slot in (value_slot, value_slot + 1))
            if anchors is None:
                # A labeled header should be followed by a result row near the header.
                if index - head > 5:
                    break
                anchors = positions
            elif any(abs(position - anchor) > 14 for position, anchor in zip(positions, anchors)):
                continue
            end = index + 1
            if end < len(lines) and (marker := REFERENCE_HEAD.match(lines[end].strip())):
                suffix = lines[end].strip()[marker.end():].lstrip(" :-")
                start = end
                end += 1
                if range_line(suffix):
                    reference.append(suffix)
                while end < min(len(lines), start + 7) and range_line(lines[end]):
                    reference.append(lines[end].strip())
                    end += 1
                if end == start + 1 and not reference:
                    end = start
            yield ResultRow(label, value, unit, tuple(reference), page,
                            "\n".join(item.strip() for item in lines[index:end]))


def recorded_rows(document, target=None):
    reader = None
    for page in document.pages:
        if (not RESULT_HEAD.search(page.text) or not VALUE_HEAD.search(page.text)
                or not (UNIT_HEAD.search(page.text) or REFERENCE_HEAD.search(page.text))):
            continue
        if target and record_key(target) not in record_key(page.text):
            continue
        reader = reader or PdfReader(BytesIO(document.original))
        yield from rows_in_layout((layout_text(reader, page.number) or "").splitlines(), page.number)


def find_result(document, label):
    target = requested_result(label)
    name = record_key(target)
    if not name:
        return None, False
    matches = []
    for row in recorded_rows(document, target):
        aliases = re.findall(r"\(([^()]+)\)", row.label)
        primary = re.sub(r"\s*\([^()]+\)\s*$", "", row.label)
        if name in {record_key(value) for value in (row.label, primary, *aliases)}:
            matches.append(row)
    if len({(row.value, row.unit, row.references) for row in matches}) > 1:
        return None, True
    return (matches[0] if matches else None), False
