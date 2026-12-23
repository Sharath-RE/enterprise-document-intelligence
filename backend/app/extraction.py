from itertools import islice
import re

from backend.app.records import REPORT_DATE, labeled_fields, recorded_rows
from backend.app.review import layout_citation, normalize, page_citation
from backend.app.summary import page_sentences, prose_sentence
from backend.app.tables import extract_table_cells


FINDING = re.compile(
    r"^(?:key\s+)?(?:findings?|results?|conclusions?)\s*:"
    r"|\b(?:we|the (?:study|report|analysis|survey|trial))\s+"
    r"(?:found|observed|reported|concluded|identified|showed)\b",
    re.IGNORECASE,
)
FINDINGS_HEADING = re.compile(r"(?:key )?(?:findings|results|conclusions|highlights):?", re.IGNORECASE)
EMAIL = re.compile(r"(?<![\w.+-])[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
PHONE = re.compile(r"(?<![\w-])(?:\+\d{1,3}[\s.-]?)?(?:\(\d{2,4}\)|\d{2,5})[\s.-]?\d{3,5}[\s.-]?\d{4}(?![\w-])")
NAME = re.compile(r"^[A-Z][a-z]+(?:[-'][A-Z][a-z]+)?(?: [A-Z][a-z]+(?:[-'][A-Z][a-z]+)?){1,3}$")
SECTION = re.compile(
    r"^(?P<heading>technical skills|skills|work experience|professional experience|experience|"
    r"employment history|education|summary|profile|projects|certifications|interests|references|"
    r"awards|publications|languages)(?:\s*:\s*(?P<value>.*))?$",
    re.IGNORECASE,
)
EXTRACTION_TYPES = {"auto", "resume", "blood", "general"}
RESUME_SECTIONS = {"name", "email", "phone", "skills", "education", "experience"}
SUMMARY_OF_SECTIONS = {"fields", "dates", "amounts", "tables", "findings"}
BLOOD_REPORT = re.compile(r"\b(?:blood (?:test|report|panel|count)|haematology|hematology|lipid panel|"
                          r"(?:pathology|lab(?:oratory)?) (?:test |result )?report)\b", re.I)
AMOUNT = re.compile(r"(?<!\w)(?:[$€£₹]|(?:USD|EUR|GBP|INR|CAD|AUD)\s+)\s*[-+]?\d+(?:[.,]\d+)*"
                    r"|(?<!\w)[-+]?\d+(?:[.,]\d+)*\s+(?:USD|EUR|GBP|INR|CAD|AUD|dollars|euros|rupees)\b")
MAX_EXTRACTED_ROWS = 200


def findings_sections(text):
    in_section = False
    lines = []
    for raw_line in text.splitlines():
        line = normalize(raw_line)
        starts = bool(FINDINGS_HEADING.fullmatch(line))
        stops = SECTION.fullmatch(line) or (line.isupper() and len(line.split()) <= 8)
        if starts or stops:
            if lines:
                yield in_section, "\n".join(lines)
                lines = []
            in_section = starts
        else:
            lines.append(raw_line)
    if lines:
        yield in_section, "\n".join(lines)


def extract_findings(document):
    findings = []
    seen = set()
    for page in document.pages:
        for in_section, text in findings_sections(page.text):
            for sentence in page_sentences(text):
                if not prose_sentence(sentence) or not (in_section or FINDING.search(sentence)):
                    continue
                if sentence.casefold() not in seen:
                    findings.append(page_citation(document, page.number, sentence))
                    seen.add(sentence.casefold())
    return {
        "status": "found" if findings else "insufficient_evidence",
        "findings": findings,
        "unavailable_pages": document.unavailable_pages,
    }


def extract_resume(document):
    fields = {key: [] for key in ("name", "email", "phone", "skills", "education", "experience")}

    def record(key, value, page, line):
        if value and all(item["value"].casefold() != value.casefold() for item in fields[key]):
            fields[key].append({"value": value, "citation": page_citation(document, page, line)})

    fallback_name = None
    for page in document.pages:
        section = None
        lines = [normalize(line) for line in page.text.splitlines() if line.strip()]
        if page.number == 1 and lines and NAME.fullmatch(lines[0]) and not SECTION.fullmatch(lines[0]):
            if lines[0].casefold() not in {"curriculum vitae", "resume header"}:
                fallback_name = lines[0]
        for line in lines:
            name = re.fullmatch(r"(?:full )?name:\s*(.+)", line, re.IGNORECASE)
            if name:
                record("name", name[1], page.number, line)
            for found in EMAIL.finditer(line):
                record("email", found.group(), page.number, line)
            for found in PHONE.finditer(line):
                if 10 <= len(re.sub(r"\D", "", found.group())) <= 15:
                    record("phone", found.group(), page.number, line)

            heading = SECTION.fullmatch(line)
            value = line
            if heading:
                label = heading["heading"].casefold()
                section = None
                if label.endswith("skills"):
                    section = "skills"
                elif label.endswith("experience") or label == "employment history":
                    section = "experience"
                elif label == "education":
                    section = "education"
                value = heading["value"] or ""
            if not value or name or EMAIL.search(value) or PHONE.search(value):
                continue
            if section == "skills":
                for skill in re.split(r"[,;|]", value.strip("-• ")):
                    record("skills", skill.strip(), page.number, line)
            elif section in {"education", "experience"}:
                record(section, value.strip("-• "), page.number, line)

    if not fields["name"] and fallback_name:
        record("name", fallback_name, 1, fallback_name)
    suggestions = []
    if fields["experience"]:
        suggestions.append({
            "message": "Consider adding a measured outcome to this experience entry if you can verify one.",
            "citation": fields["experience"][0]["citation"],
        })
    return {
        "fields": {
            key: {"status": "found" if values else "missing", "values": values}
            for key, values in fields.items()
        },
        "suggestions": suggestions,
        "unavailable_pages": document.unavailable_pages,
    }


def document_type(document):
    text = "\n".join(page.text for page in document.pages)
    if BLOOD_REPORT.search(text) or (re.search(r"\bpatient(?: name| id| number)\b", text, re.I)
                                    and re.search(r"\b(?:test result|reference (?:range|interval))\b", text, re.I)):
        return "blood"
    resume_headings = {match["heading"].casefold() for line in text.splitlines()
                       if (match := SECTION.fullmatch(normalize(line)))}
    if (re.search(r"\b(?:r[eé]sum[eé]|curriculum vitae)\b", text, re.I) or
            ("education" in resume_headings and (EMAIL.search(text) or resume_headings & {
                "experience", "work experience", "professional experience", "employment history", "skills", "technical skills"
            }))):
        return "resume"
    return "general"


def reported_values(document, pattern):
    for page in document.pages:
        for line in page.text.splitlines():
            if not line.strip():
                continue
            excerpt = normalize(line)
            for match in pattern.finditer(excerpt):
                yield {"value": match.group(), "citation": page_citation(document, page.number, excerpt)}


def unique_rows(records):
    seen = set()
    for record in records:
        key = (record.get("label", ""), record["value"], record["citation"].page)
        if key not in seen:
            seen.add(key)
            yield record


def extract_data(document, kind="auto", section=None):
    if not isinstance(kind, str) or kind not in EXTRACTION_TYPES:
        raise ValueError("Choose Automatic, Résumé, Blood report, or General document.")
    kind = document_type(document) if kind == "auto" else kind
    if kind == "resume":
        result = extract_resume(document)
        if section in RESUME_SECTIONS:
            result["fields"] = {section: result["fields"][section]}
            if section != "experience":
                result["suggestions"] = []
        elif section == "identity":
            result["fields"] = {key: result["fields"][key] for key in ("name", "email", "phone")}
            result["suggestions"] = []
        return {"extraction_type": kind, **result}

    def table_entries():
        for cell in extract_table_cells(document):
            yield {"label": f"{cell.row_label} / {cell.column_heading}", "value": cell.value, "unit": cell.unit,
                   "citation": layout_citation(document, cell.page, cell.excerpt),
                   "notes": [{"text": note.text, "citation": layout_citation(document, note.page, note.excerpt)}
                             for note in cell.footnotes]}

    sections = []
    truncated = False

    def add(title, entries):
        nonlocal truncated
        rows = list(islice(entries, MAX_EXTRACTED_ROWS + 1))
        truncated |= len(rows) > MAX_EXTRACTED_ROWS
        if rows:
            sections.append({"title": title, "entries": rows[:MAX_EXTRACTED_ROWS]})

    if kind == "blood":
        add("Recorded test results", ({"label": row.label, "value": row.value, "unit": row.unit,
                                      "reference_ranges": row.references,
                                      "citation": layout_citation(document, row.page, row.excerpt)}
                                     for row in recorded_rows(document)))
    else:
        if section in {None, "fields"}:
            add("Labeled fields", unique_rows({"label": field.label, "value": field.value,
                                              "citation": layout_citation(document, field.page, field.excerpt)}
                                             for field in labeled_fields(document)))
        if section in {None, "dates"}:
            add("Printed dates", unique_rows(reported_values(document, REPORT_DATE)))
        if section in {None, "amounts"}:
            add("Printed amounts", unique_rows(reported_values(document, AMOUNT)))
        if section in {None, "tables"}:
            add("Table cells", table_entries())
        if section in {None, "findings"}:
            add("Findings", ({"value": cite.excerpt, "citation": cite} for cite in extract_findings(document)["findings"]))
    return {"extraction_type": kind, "sections": sections, "truncated": truncated,
            "message": ("Showing recorded results and printed reference ranges." if sections and kind == "blood"
                        else "No matching data could be verified in the readable text." if not sections else ""),
            "status": "found" if sections else "insufficient_evidence", "unavailable_pages": document.unavailable_pages}

