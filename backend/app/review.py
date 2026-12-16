import re
from dataclasses import asdict, dataclass
from io import BytesIO

from pypdf import PdfReader

from backend.app.definitions import find_definitions, normalize_term, requested_term
from backend.app.explain import explain_sentence
from backend.app.facts import HOW_MANY, cited_fact
from backend.app.ingestion.document import Document
from backend.app.search.bm25 import rank_passages
from backend.app.search.ranked_search import search_words
from backend.app.search.semantic import hybrid_matches
from backend.app.tables import find_table_cell, layout_text, parse_table_question


@dataclass(frozen=True)
class Citation:
    document_id: str
    page: int
    passage_id: str
    excerpt: str


def normalize(text):
    return " ".join(text.split())


def page_citation(document, page, excerpt):
    excerpt = normalize(excerpt)
    for passage in document.passages:
        if passage.page == page and excerpt in passage.text:
            return Citation(document.id, page, passage.id, excerpt)
    return Citation(document.id, page, f"{document.id}:{page}:source", excerpt)


def resolve_citation(document, passage_id):
    for passage in document.passages:
        if passage.id == passage_id:
            return Citation(document.id, passage.page, passage.id, passage.text)
    for page in document.pages:
        if not page.text:
            continue
        if passage_id == f"{document.id}:{page.number}:source":
            return Citation(document.id, page.number, passage_id, normalize(page.text))
        if passage_id == f"{document.id}:{page.number}:table":
            layout = layout_text(PdfReader(BytesIO(document.original)), page.number)
            if layout:
                return Citation(document.id, page.number, passage_id, layout)
    return None


def literal_pattern(query):
    left = r"(?<!\w)" if re.match(r"\w", query) else ""
    right = r"(?!\w)" if re.search(r"\w\Z", query) else ""
    return re.compile(left + re.escape(query) + right, re.IGNORECASE)


def literal_lookup(document, query):
    pattern = literal_pattern(query)
    evidence = []
    for page in document.pages:
        text = normalize(page.text)
        for match in pattern.finditer(text):
            start = max(0, match.start() - 45)
            end = min(len(text), match.end() + 45)
            evidence.append(page_citation(document, page.number, text[start:end]))
    return evidence


def definition_result(document, term, question):
    readable = [page.number for page in document.pages if page.status == "readable"]
    definitions = [
        {"context": match.context, "citation": page_citation(document, match.page, match.excerpt)}
        for match in find_definitions(document.pages, term)
    ]
    status = "insufficient_evidence"
    result = {"term": term, "searched_pages": readable, "definitions": definitions}
    if definitions:
        result["definition_status"] = "defined"
        result["citations"] = [item["citation"] for item in definitions]
        result["answer_method"] = "definition_extract"
        result["answer"] = "\n".join(item["citation"].excerpt for item in definitions)
        status = "supported_answer" if question else "found"
        message = f'Definition wording for “{term}” found in the PDF.'
    else:
        by_page = {}
        for citation in literal_lookup(document, term):
            by_page.setdefault(citation.page, citation)
        pattern = literal_pattern(term)
        for page in document.pages:
            if page.number not in by_page:
                continue
            line = next((line for line in page.text.splitlines()
                         if pattern.search(normalize(line))), None)
            if line:
                by_page[page.number] = page_citation(document, page.number, line)
        result["citations"] = list(by_page.values())
        if by_page:
            result["definition_status"] = "mentioned"
            message = f'The PDF mentions “{term}” but supplies no definition in the readable text.'
        elif readable:
            result["definition_status"] = "absent"
            count = len(readable)
            label = "page" if count == 1 else "pages"
            message = f'Searched {count} readable {label} for “{term}”. No mention was found.'
        else:
            result["definition_status"] = "unreadable"
            message = f'No readable pages were available to search for “{term}”.'
    return {
        **result, "status": status, "message": message, "retrieval": None,
        "explanations": [], "unavailable_pages": document.unavailable_pages,
    }


QUESTION_WORDS = set("""
a an and are as at be been by can could did do does for from had has have
how i in is it its me my of on or should that the their this to was were
what when where which who why will with would you your
""".split())


def related_passages(document, question):
    terms = search_words(question) - QUESTION_WORDS
    if not terms:
        return [], []
    by_source = {}
    for passage in document.passages:
        by_source.setdefault((passage.page, passage.text), passage)
    full, partial = [], []
    for _, page, text in rank_passages(" ".join(sorted(terms)), list(by_source)):
        passage = by_source[page, text]
        evidence = Citation(document.id, page, passage.id, text)
        target = full if terms <= search_words(text) else partial
        if len(target) < 3:
            target.append(evidence)
    return full, partial


def review_document(document: Document, task: str, query: str, semantic_model=None):
    explanations = []
    fact = {}
    retrieval = None
    query = normalize(query)
    if not query:
        raise ValueError("Enter a word, phrase, sentence, or question.")

    if task == "definition":
        term = requested_term(query) or normalize_term(query)
        if not term:
            raise ValueError("Enter a term to define.")
        return definition_result(document, term, question=False)
    if task == "question" and (term := requested_term(query)):
        return definition_result(document, term, question=True)
    if task in {"literal", "sentence"}:
        evidence = literal_lookup(document, query)
        if task == "sentence" and evidence:
            evidence = [
                page_citation(document, page.number, match.group())
                for page in document.pages
                for match in literal_pattern(query).finditer(normalize(page.text))
            ]
            for citation in evidence:
                restatement = explain_sentence(citation.excerpt)
                if restatement:
                    explanations.append({"method": "template", "text": restatement, "citation": citation})
            status = "source_found"
            message = ("Source sentence and template explanation found." if explanations
                       else "Source sentence found. No plain-language template matches it.")
        elif evidence:
            status, message = "found", f"Found {len(evidence)} occurrence(s) in extractable text."
        else:
            status, message = "insufficient_evidence", "No literal match in extractable text."
    elif task == "question" and (table_question := parse_table_question(query)):
        retrieval = "bm25"
        candidates, partial = related_passages(document, query)
        evidence = candidates or partial[:1]
        cell, message = find_table_cell(document, table_question)
        status = "insufficient_evidence"
        if cell:
            value = asdict(cell)
            excerpt = value.pop("excerpt")
            citation = Citation(document.id, cell.page, f"{document.id}:{cell.page}:table", excerpt)
            for note in value["footnotes"]:
                note.pop("excerpt")
            answer = cell.value if cell.value.endswith("%") else f"{cell.value} {cell.unit}"
            fact = {"answer": answer, "answer_method": "table",
                    "table_cell": value, "related_passages": evidence}
            note_citations = [
                Citation(document.id, note.page, f"{document.id}:{note.page}:table", note.excerpt)
                for note in cell.footnotes if note.page != cell.page
            ]
            evidence = [citation, *note_citations]
            status = "supported_answer"
    elif task == "question" and semantic_model is not None and not HOW_MANY.match(query):
        retrieval = "experimental_hybrid"
        chunks = [(passage.page, passage.text) for passage in document.passages]
        matches = hybrid_matches(semantic_model, query, chunks)
        evidence = [page_citation(document, page, text) for _, page, text in matches[:3]]
        if evidence:
            status = "candidate_evidence"
            message = "Experimental hybrid retrieval found candidate passages. Verify the answer in the source."
        else:
            status = "insufficient_evidence"
            message = "Experimental hybrid retrieval found insufficient matching evidence."
    elif task == "question":
        retrieval = "bm25"
        candidates, partial = related_passages(document, query)
        if candidates:
            evidence = candidates
            status = "candidate_evidence"
            message = "Matching passages found. The requested fact was not verified."
        else:
            evidence = partial[:1]
            status = "insufficient_evidence"
            message = "Could not verify the requested fact in readable text. Any excerpt is a partial match."
        extracted = cited_fact(document.pages, query)
        if extracted:
            page, excerpt = extracted
            support = page_citation(document, page, excerpt)
            fact = {"answer": support.excerpt, "answer_method": "extractive", "related_passages": evidence}
            evidence = [support]
            status, message = "supported_answer", "Answer extracted from the PDF."
        elif HOW_MANY.match(query):
            evidence = []
            status = "insufficient_evidence"
            message = "Could not find a verified count for the requested detail in the readable text."
    else:
        raise ValueError("Unknown review task.")

    return {
        "status": status,
        "message": message,
        "citations": evidence,
        "explanations": explanations,
        "retrieval": retrieval,
        "unavailable_pages": document.unavailable_pages,
        **fact,
    }

