"""Interpret supported question forms independently of document evidence."""
import re
from dataclasses import dataclass, field

from backend.app.definitions import normalize_term, requested_term
from backend.app.tables import TableQuery, parse_table_question


PAST_ACTION = r"[a-z]+(?:ed|en)|built|found|held|left|lost|met|ran|rose|fell|sat|sent|sold|went"
WHERE_RETURN = re.compile(
    r"where (?:should|do|can|must) (?:i|we) (?:take|return|bring|drop off) "
    r"(?:the |my |our )?([a-z][a-z -]*?)"
    r"(?: when (?:i(?: am|['’]m)|we(?: are|['’]re)) done with it)?\??", re.I,
)

HOW_MANY = re.compile(r"how many\b", re.I)
LIST_COUNT = re.compile(r"how many ([\w -]+?) are (?:listed|defined|described|there)[?.]?", re.I)

PASSIVE_COUNT = re.compile(
    rf"how many (.+?) ((?:were|was|are|have been|had been) (?:{PAST_ACTION}))(?: (.+?))?[?.]?", re.I)
AGENT_COUNT = re.compile(rf"how many (.+?) ((?:has|have|had) .+?) ({PAST_ACTION})[?.]?", re.I)
DID_AGENT_COUNT = re.compile(r"how many (.+?) did (.+?) ([a-z]+)[?.]?", re.I)
SUBJECT_COUNT = re.compile(rf"how many (.+?) ({PAST_ACTION})(?: (.+?))?[?.]?", re.I)

OUTCOME_QUESTION = re.compile(r"what happened to (.+?)[?.]?", re.I)
DID_OUTCOME = re.compile(
    r"did (.+?) (return|recover|decline|increase|decrease|expand|shift|drop|rise|fall)"
    r"(?: (.+?))?[?.]?", re.I,
)

DATED_MEASUREMENT = re.compile(
    r"what (?:is|was) (.+?) (?:in|for(?: (?:calendar )?year)?) (\d{4})"
    r"(?: according to (?:the )?(?:report )?([\w -]+?))?[?.]?", re.I,
)
DIMENSION_QUESTION = re.compile(r"what (?:is|was) the (diameter|width|height|depth|length) of (.+?)[?.]?", re.I)
DISTANCE_QUESTION = re.compile(
    r"how far from (?P<reference>.+?) (?:is|was|are|were) (?P<subject>.+?)"
    r"(?: (?P<plan>expected|planned) to (?P<action>[a-z]+))?[?.]?", re.I,
)
PLANNED_DURATION = re.compile(
    r"how long (?:is|was|are|were) (.+?) (?:expected|planned) to (?:take|spend (.+?))[?.]?", re.I)
ACTUAL_DURATION = re.compile(r"how long did (.+?) (?:actually )?take[?.]?", re.I)

CONDITIONS = re.compile(r"(?:under what conditions|when|in what circumstances) (can|may|must|should|is|are|does|do) (.+?)[?.]?", re.I)
PERMISSION = re.compile(r"(can|may|is|are) (.+?)[?.]?", re.I)
ACTION = re.compile(r"\b(use|access|reuse|share|return|submit|enter|download|copy|apply|operate|publish|be|allowed|permitted)\b", re.I)
LANGUAGE_EXPLANATION = re.compile(r"explain (?:the|this) sentence:\s*(.+)", re.I)
EXPLANATION = re.compile(r"(?:why (?:does|did|is|was|are|were)|explain) (.+?)[?.]?", re.I)
LOCATION = re.compile(r"where (?:is|was|are|were) (.+?)[?.]?", re.I)
PAGE_PREFIX = re.compile(r"^(?:on|from|in) (?:physical )?page (\d+)\s*[,;:]\s*", re.I)
PAGE_SUFFIX = re.compile(r"\s+(?:on|from|in) (?:physical )?page (\d+)(?: of (?:the|this) (?:pdf|document|report))?[?.!]*$", re.I)


@dataclass(frozen=True)
class Question:
    intent: str
    subject: str | None = None
    attribute: str | None = None
    qualifiers: dict[str, str] = field(default_factory=dict)
    table: TableQuery | None = None


def actor_action(text):
    action = ACTION.search(text)
    if action:
        return text[:action.start()].strip(), text[action.start():]
    return text, None


def requested_page(query):
    if match := PAGE_PREFIX.match(query):
        return query[match.end():], int(match[1])
    if match := PAGE_SUFFIX.search(query):
        return query[:match.start()], int(match[1])
    return query, None


def interpret_question(query, task="question"):
    query = " ".join(query.split())
    if task == "sentence":
        return Question("explanation", query, "source_sentence")
    term = requested_term(query)
    if task == "definition" or term:
        return Question("definition", term or normalize_term(query), "meaning")
    if table := parse_table_question(query):
        return Question("table", table.column, "cell",
                        {key: value for key, value in (("table", table.table), ("row", table.row)) if value},
                        table)
    if found := WHERE_RETURN.fullmatch(query):
        return Question("location", found[1], "return_destination")
    if HOW_MANY.match(query):
        return interpret_count(query)
    for pattern, intent in ((DISTANCE_QUESTION, "distance"), (PLANNED_DURATION, "duration"),
                            (ACTUAL_DURATION, "duration"), (DATED_MEASUREMENT, "measurement"),
                            (DIMENSION_QUESTION, "measurement")):
        if found := pattern.fullmatch(query):
            if intent == "distance":
                fields = {key: found[key] for key in ("reference", "action", "plan") if found[key]}
                return Question(intent, found["subject"], "distance", fields)
            if intent == "duration":
                activity = found[2] if pattern is PLANNED_DURATION else None
                fields = {"time_basis": "planned" if pattern is PLANNED_DURATION else "actual"}
                if activity:
                    fields["activity"] = activity
                return Question(intent, found[1], "elapsed_time", fields)
            if pattern is DATED_MEASUREMENT:
                fields = {"year": found[2]}
                if found[3]:
                    fields["section"] = found[3]
                return Question(intent, found[1], "stated_value", fields)
            return Question(intent, found[2], found[1].casefold())
    if found := OUTCOME_QUESTION.fullmatch(query):
        return Question("outcome", found[1], "change")
    if found := DID_OUTCOME.fullmatch(query):
        fields = {"action": found[2]}
        if found[3]:
            fields["scope"] = found[3]
        return Question("outcome", found[1], "change", fields)
    if found := CONDITIONS.fullmatch(query):
        actor, action = actor_action(found[2])
        fields = {"modal": found[1].casefold()}
        if action:
            fields["action"] = action
        return Question("condition", actor or found[2], "requirements", fields)
    if found := PERMISSION.fullmatch(query):
        actor, action = actor_action(found[2])
        if action and actor:
            return Question("permission", actor, "allowed", {"modal": found[1].casefold(), "action": action})
    if found := LANGUAGE_EXPLANATION.fullmatch(query):
        return Question("explanation", found[1], "source_sentence")
    if found := EXPLANATION.fullmatch(query):
        return Question("explanation", found[1], "reason")
    if found := LOCATION.fullmatch(query):
        return Question("location", found[1], "place")
    return Question("unknown")


def interpret_count(query):
    if found := LIST_COUNT.fullmatch(query):
        return Question("count", found[1], "listed")
    did, agent = DID_AGENT_COUNT.fullmatch(query), AGENT_COUNT.fullmatch(query)
    if found := did or agent:
        item, actor, action = found.groups()
        fields = {"action": action, "auxiliary": "did"}
        if not did:
            fields["auxiliary"], actor = actor.split(" ", 1)
        fields["actor"] = actor
        return Question("count", item, "actor_action", fields)
    if found := PASSIVE_COUNT.fullmatch(query) or SUBJECT_COUNT.fullmatch(query):
        item, action, scope = found.groups()
        fields = {"action": action}
        if scope:
            fields["scope"] = scope
        return Question("count", item, "subject_action", fields)
    return Question("count", query[8:].strip(" ?."), "quantity")
