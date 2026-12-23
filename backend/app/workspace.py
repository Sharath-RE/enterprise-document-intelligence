"""Route the primary question task to the existing evidence operations."""
import re

from backend.app.definitions import normalize_term
from backend.app.extraction import RESUME_SECTIONS, SUMMARY_OF_SECTIONS, extract_data
from backend.app.facts import PROJECTION, UNASSERTED, page_statements, regular_past
from backend.app.questions import requested_page
from backend.app.review import definition_result, normalize, page_citation, review_document, scope_page
from backend.app.summary import FIVE, requested_summary, summarize_document


SEARCH = (
    re.compile(r"(?:find|locate|search for|look for)(?: the (?:word|phrase))? (.+)", re.I),
    re.compile(r"(?:list|show)(?: me)? (?:all )?(?:occurrences of|pages (?:containing|that mention)) (.+)", re.I),
    re.compile(r"(?:what|which) pages? (?:mention|contain) (.+)", re.I),
    re.compile(r"how many times (?:does|do) (.+?) (?:appear|occur)", re.I),
    re.compile(r"where (?:is|are) (.+?) (?:mentioned|listed)", re.I),
)
IN_PDF = re.compile(r"\s+(?:in|from|across) (?:this|the) (?:pdf|document|report|r[eé]sum[eé])$", re.I)
EXTRACT = re.compile(r"(?:extract|pull out|list|show(?: me)?) (?:(?:the|all) )?(.+)", re.I)
DEFINE = re.compile(r"(?:define|find (?:a|the) definition (?:of|for)) (.+)", re.I)
TERM = re.compile(r"(?:what (?:is|are) (?:an? |the )?|explain |tell me about )(.+)", re.I)
QUOTED_EXPLANATION = re.compile(r'explain (?:this sentence: )?[\"“]([^\"”]+)[\"”]', re.I)
BRIEF_SUMMARY = re.compile(r"(?:(?:give me|provide|write) )?(?:a )?(?:brief |short |concise )?summary"
                           r"(?: of (?:this|the) (?:pdf|document|report))?", re.I)
BLOOD_REQUEST = re.compile(r"(?:(?:blood|lab(?:oratory)?)(?: test)?|test) results?|"
                           r"(?:blood|lab(?:oratory)?) (?:tests?|panel|report|measurements)", re.I)
WHY = re.compile(r"(?:explain )?why (did|does|do|is|are|was|were) (.+)", re.I)
CAUSE = re.compile(r"\s+(?:because|due to)\s+", re.I)
BE = re.compile(r"\b(?:is|are|was|were)\b", re.I)
PROFILE_ASK = re.compile(r"what (?P<field>skills|education|experience) (?:(?:is|are) (?:listed|shown|recorded)|"
                         r"does (?:this|the) (?:cv|r[eé]sum[eé]) (?:list|show|include))", re.I)
COPULAR = re.compile(r"what (is|are|was|were) (?:the )?(.+)", re.I)
RESUME_TOPIC = re.compile(r"\b(?:r[eé]sum[eé]|cv|curriculum vitae)\b", re.I)


def without_scope(text):
    return normalize_term(IN_PDF.sub("", text.rstrip("?.!")))


def requested_extraction(text):
    query = text.casefold()
    if query in {"résumé", "resume", "cv", "curriculum vitae", "resume fields", "résumé fields"}:
        return "resume", None
    if BLOOD_REQUEST.fullmatch(query):
        return "blood", None
    if re.search(r"\btest names\b", query) and re.search(r"\b(?:results?|values?|units?|ranges?)\b", query):
        return "blood", None
    if query in RESUME_SECTIONS:
        return "resume", query
    if query in {"identity", "contact details", "contact information"}:
        return "resume", "identity"
    if query in SUMMARY_OF_SECTIONS:
        return "general", query
    if query in {"results", "key findings", "main findings"}:
        return "general", "findings"
    if query in {"data", "structured data", "key data", "all data", "important fields", "key fields"}:
        return "auto", None
    if query in {"dates and amounts", "fields, dates and amounts", "document data", "general data"}:
        return "general", None
    if re.fullmatch(r"(?:r[eé]sum[eé]|cv) (?:identity|skills|education|experience|contact details)", query):
        section = query.split(" ", 1)[1]
        return "resume", "identity" if section == "contact details" else section
    if RESUME_TOPIC.search(query) and re.search(r"\b(?:identity|skills|education|experience|contact)\b", query):
        return "resume", None
    return None


def stated_explanation(document, query):
    match = WHY.fullmatch(query)
    if not match:
        return None
    verb, target = match[1].casefold(), match[2].casefold()
    variants = {target}
    if verb == "did":
        head, _, action = target.rpartition(" ")
        if head and action.isalpha():
            variants.add(f"{head} {regular_past(action)}")
    matches = {}
    for page in document.pages:
        for sentence in page_statements(page):
            parts = CAUSE.split(sentence.lstrip("• "), maxsplit=1)
            if len(parts) != 2 or sentence.endswith("?") or not re.search(r"\w", parts[1]):
                continue
            claim = parts[0].casefold().rstrip(" ,")
            if verb in {"is", "are", "was", "were"}:
                if not re.search(rf"\b{verb}\b", claim):
                    continue
                claim = normalize(BE.sub("", claim))
            if claim in variants:
                matches.setdefault(sentence.casefold(), page_citation(document, page.number, sentence))
    if len(matches) == 1:
        citation, = matches.values()
        return {"status": "supported_answer", "answer": citation.excerpt, "answer_method": "explicit_explanation",
                "message": "The PDF states this reason.", "citations": [citation],
                "unavailable_pages": document.unavailable_pages}
    return None


def stated_fact(document, query):
    match = COPULAR.fullmatch(query)
    if not match:
        return None
    subject = without_scope(match[2])
    if not subject or len(subject.split()) > 8:
        return None
    predicate = re.compile(rf"^(?:the )?{re.escape(subject)} {match[1]} (?!not\b)(.+)", re.I)
    answers = {}
    for page in document.pages:
        for statement in page_statements(page):
            sentence = statement.lstrip("• ")
            claim = predicate.fullmatch(sentence)
            if (claim and not sentence.endswith("?") and not PROJECTION.search(sentence) and not UNASSERTED.search(sentence)
                    and claim[1].rstrip(".").casefold() not in {"unknown", "unavailable", "undetermined", "n/a"}):
                answers.setdefault(claim[1].rstrip(".").casefold(), page_citation(document, page.number, sentence))
    if len(answers) == 1:
        citation, = answers.values()
        return {"status": "supported_answer", "answer": citation.excerpt, "answer_method": "explicit_statement",
                "message": "Answer stated in the PDF.", "citations": [citation],
                "unavailable_pages": document.unavailable_pages}
    return None


def review_question(document, query, semantic_model=None, trained_retriever=None):
    query = normalize(query)
    if not query:
        raise ValueError("Enter a question or request about the PDF.")
    unscoped, page = requested_page(query)
    plain = unscoped.rstrip("?.!")
    selection = scope_page(document, page) if page is not None else document
    if page is not None and not selection.passages:
        return review_document(document, "question", query, semantic_model, trained_retriever)

    if summary := requested_summary(unscoped):
        mode, count = summary
        return summarize_document(selection, count, mode)
    if BRIEF_SUMMARY.fullmatch(plain):
        return summarize_document(selection, FIVE)
    if match := PROFILE_ASK.fullmatch(plain):
        return extract_data(selection, "resume", match["field"].casefold())
    if match := EXTRACT.fullmatch(plain):
        target = without_scope(match[1])
        if extraction := requested_extraction(target):
            return extract_data(selection, *extraction)
        if re.match(r"(?:extract|pull out)\b", plain, re.I):
            # A named value still passes through ordinary evidence and ambiguity checks.
            return review_document(selection, "question", "What is " + target, semantic_model, trained_retriever)
    if match := DEFINE.fullmatch(plain):
        term = without_scope(match[1])
        if not term:
            raise ValueError("Enter a term to define.")
        return definition_result(selection, term, question=True)
    for pattern in SEARCH:
        if match := pattern.fullmatch(IN_PDF.sub("", plain)):
            phrase = re.sub(r"^the (?:word|phrase) ", "", match[1], flags=re.I)
            return review_document(selection, "literal", without_scope(phrase))
    if match := QUOTED_EXPLANATION.fullmatch(plain):
        return review_document(selection, "sentence", match[1])
    if explanation := stated_explanation(selection, plain):
        return explanation

    result = review_document(document, "question", query, semantic_model, trained_retriever)
    if (result["status"] not in {"supported_answer", "source_found"} and "definition_status" not in result
            and not result.get("record_not_verified")
            and (match := TERM.fullmatch(plain))):
        term = without_scope(match[1])
        if term and len(term.split()) <= 8:
            definition = definition_result(selection, term, question=True)
            if definition["definition_status"] == "defined":
                return definition
        if fact := stated_fact(selection, plain):
            return fact
    return result
