import re

from backend.app.review import normalize, page_citation
from backend.app.summary import page_sentences, prose_sentence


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
    fields = {key: [] for key in ("name", "email", "phone", "skills", "experience")}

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
                value = heading["value"] or ""
            if not value or name or EMAIL.search(value) or PHONE.search(value):
                continue
            if section == "skills":
                for skill in re.split(r"[,;|]", value.strip("-• ")):
                    record("skills", skill.strip(), page.number, line)
            elif section == "experience":
                record("experience", value.strip("-• "), page.number, line)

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

