"""Short-lived references to server-produced evidence in the local reviewer."""
import re
from collections import OrderedDict
from dataclasses import dataclass
from secrets import token_urlsafe
from threading import Lock
from time import monotonic

from backend.app.review import Citation, normalize, resolve_citation


POINT = re.compile(r"(?:(?:explain|show|cite|expand on|tell me about) )?(?:summary )?point (\d{1,2})[?.]?", re.I)
PRIOR = re.compile(
    r"(?:where (?:does it|did it|does the (?:pdf|document|report)) say (?:that|this)|"
    r"(?:what is|what's) the source(?: for (?:that|this))?|"
    r"show (?:me )?the (?:source|evidence)(?: for (?:that|this))?|"
    r"(?:cite|explain) (?:that|this))[?.]?", re.I,
)


@dataclass(frozen=True)
class Turn:
    owner: int
    document_id: str
    expires: float
    kind: str
    claims: tuple[tuple[Citation, ...], ...]


class ConversationTurns:
    def __init__(self, limit=512, ttl=1800):
        self.limit = limit
        self.ttl = ttl
        self.turns = OrderedDict()
        self.lock = Lock()

    def remember(self, owner, document_id, result):
        if "summary_items" in result:
            kind = "summary"
            claims = tuple(tuple(point["citations"]) for point in result["summary_items"])
        elif result.get("status") == "supported_answer":
            kind = "answer"
            definitions = result.get("definitions")
            claims = (tuple((item["citation"],) for item in definitions) if definitions else
                      (tuple(result.get("citations", [])),))
        elif "extraction_type" in result:
            claims = tuple((entry["citation"], *(note["citation"] for note in entry.get("notes", [])))
                           for section in result.get("sections", []) for entry in section["entries"])
            claims += tuple((entry["citation"],) for field in result.get("fields", {}).values()
                            for entry in field["values"])
            kind = "answer" if claims else "abstention"
        elif result.get("status") in {"insufficient_evidence", "candidate_evidence"} and not result.get("followup"):
            kind, claims = "abstention", ()
        else:
            return
        key = token_urlsafe(24)
        with self.lock:
            self.turns[key] = Turn(owner, document_id, monotonic() + self.ttl, kind, claims)
            if len(self.turns) > self.limit:
                self.turns.popitem(last=False)
        result["turn_id"] = key

    def get(self, key, owner, document_id):
        if not isinstance(key, str) or len(key) != 32:
            return None
        with self.lock:
            turn = self.turns.get(key)
        if turn and turn.owner == owner and turn.document_id == document_id and turn.expires > monotonic():
            return turn
        return None

    def followup(self, owner, document, query, data):
        query = normalize(query)
        number = POINT.fullmatch(query)
        if not number and not PRIOR.fullmatch(query):
            return None
        previous = self.get(data.get("previous_turn"), owner, document.id)
        if number:
            summary = self.get(data.get("summary_turn"), owner, document.id) or previous
            if not summary or summary.kind != "summary":
                return response(document, "no_context", "Ask for a summary of this PDF first.")
            index = int(number[1])
            if not 1 <= index <= len(summary.claims):
                return response(document, "clarification",
                                f"The summary has {len(summary.claims)} points. Which point do you mean?")
            return source_response(document, summary.claims[index - 1], "point",
                                   f"Source text for summary point {index}.")
        if not previous:
            return response(document, "no_context", "Ask about this PDF first, or name the claim you want to verify.")
        if previous.kind == "abstention" or not previous.claims:
            return response(document, "previous_abstention", "The previous reply did not verify an answer in this PDF.")
        if len(previous.claims) > 1:
            prompt = ("Which summary point do you mean?" if previous.kind == "summary"
                      else "Which claim do you mean?")
            return response(document, "clarification", prompt)
        return source_response(document, previous.claims[0], "source", "Source text for the previous reply.")


def response(document, followup, message, citations=()):
    status = "supported_answer" if citations else (
        "clarification_required" if followup == "clarification" else "insufficient_evidence")
    result = {"status": status, "followup": followup, "message": message,
              "unavailable_pages": document.unavailable_pages, "citations": list(citations)}
    if citations:
        result["answer"] = " ".join(cite.excerpt for cite in citations)
        result["answer_method"] = "extractive"
    return result


def source_response(document, citations, followup, message):
    for citation in citations:
        source = resolve_citation(document, citation.passage_id)
        if (not source or source.document_id != document.id or source.page != citation.page
                or normalize(citation.excerpt) not in normalize(source.excerpt)):
            return response(document, "previous_abstention", "The previous source could not be verified in this PDF.")
    if not citations:
        return response(document, "previous_abstention", "The previous reply has no verified PDF citation.")
    return response(document, followup, message, citations)
