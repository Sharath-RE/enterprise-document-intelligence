"""Narrow fact extraction for questions understood by the local reviewer."""
import re

from backend.app.questions import PAST_ACTION, interpret_question
from backend.app.text import contextual_sentences, text_blocks
from backend.app.search.ranked_search import search_words


RETURN = re.compile(r"Return (?:the )?([\w -]+?) to (?:the )?([\w -]+)\.", re.I)
PACK = re.compile(r"\bPack (?:the )?([\w -]+?) (?:in|into) (?:the )?([\w -]+)\.$", re.I)
CONDITION = re.compile(r"\b(?:if|unless|until|except|provided|before|after|only|without|then)\b", re.I)

COUNT = r"\d+(?:,\d{3})*|zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve"
ENUMERATION = re.compile(r"\b(?:is composed of|consists of|contains|includes|there are)\b", re.I)
CLAUSE_WORDS = r"(?:(?!\b(?:and|but|whereas|while)\b)[^,.;!?])*?"
OUTCOME_BOUNDARY = re.compile(
    rf"[,.;!?]|\b(?:but|whereas|while|and(?: [\w-]+){{0,6}} "
    rf"(?:{PAST_ACTION}|is|are|was|were|has|have|had))\b", re.I)
COUNTED_AMOUNT = (rf"(?<![\w.,-])(?P<amount>(?:(?:about|approximately|at least|up to|more than|"
                  rf"fewer than) )?(?:{COUNT})(?: (?:hundred|thousand|million|billion))?)")
COUNT_MODIFIER = r"(?:(?!(?:of|per|in|each|and|or|to|through|more|fewer)\b)[A-Za-z-]+ )?"
SUBJECT_LOCATION = (
    r"(?: (?:on|in|at|along|near|within|outside|across)"
    rf"(?: (?!(?:{PAST_ACTION}|was|were|is|are|has|have|had|and|or|but|that|which|who|where)\b)"
    r"[\w-]+){1,12})?"
)
CHANGE = re.compile(
    r"\b(?:do(?:es)? not change|did not change|remained|stayed|stabilized|"
    r"had (?:returned|recovered|declined|increased|decreased)|"
    r"(?:(?:has|have) )?(?:returned|recovered|declined|increased|decreased|expanded|"
    r"shifted|dropped|rose|fell)|(?:is|are|was|were) (?:returning|recovering|declining|"
    r"increasing|decreasing|expanding|shifting|dropping|rising|falling))\b", re.I,
)
PROJECTION = re.compile(
    r"\b(?:if|unless|would|may|might|could|should|will|expected|projected|"
    r"forecast|predicted|anticipated|likely|planned)\b", re.I,
)
TOPIC_FILLER = set("a an and from it its of s that the them these they this those to".split())
UNASSERTED = re.compile(
    r"\b(?:no (?:evidence|records?|proof)|(?:not|never) (?:report(?:ed)?|show(?:n)?|"
    r"establish(?:ed)?|confirm(?:ed)?|verif(?:y|ied)))\b", re.I,
)
NUMBER = r"(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"
LENGTH_UNIT = r"(?:inches|inch|feet|foot|yards?|millimet(?:er|re)s?|centimet(?:er|re)s?|met(?:er|re)s?|in|ft|mm|cm|m)"
DISTANCE_UNIT = rf"(?:miles?|kilomet(?:er|re)s?|km|{LENGTH_UNIT})"
DISTANCE_VALUE = rf"(?:(?:about|approximately|roughly|nearly|at least|up to) )?(?:{NUMBER}|{COUNT})(?: (?:thousand|million|billion))? {DISTANCE_UNIT}"
TIME_AMOUNT = rf"(?:{NUMBER}|{COUNT})"
TIME_UNIT = r"(?:seconds?|minutes?|hours?|days?|weeks?|months?|years?)"
TIME_VALUE = (
    rf"(?:(?:about|approximately|roughly|nearly|at least|up to) )?"
    rf"(?:between {TIME_AMOUNT}(?: {TIME_UNIT})? and |"
    rf"(?:from )?{TIME_AMOUNT}(?: {TIME_UNIT})?(?: to |\s*[–-]\s*))?"
    rf"{TIME_AMOUNT} {TIME_UNIT}\b"
)
PLANNED_PREDICATE = r"(?P<plan>(?:is|was|are|were) (?:expected|planned) to|will)"
STATED_VALUE = rf"(?:[$£€]{NUMBER}|{NUMBER}\s*(?:percent|%|lit(?:er|re)s?|gallons?|{LENGTH_UNIT}))"
SECTION_HEADING = re.compile(r"[A-Z][\w-]*(?: (?:[A-Z][\w-]*|and|of|the)){0,6}:?")



def return_location(lines, requested):
    for index, source in enumerate(lines):
        matched = RETURN.fullmatch(source)
        if not matched or CONDITION.search(source):
            continue
        returned, destination = matched.groups()
        if returned.casefold() == requested:
            yield destination, source
            continue
        if not index or not returned.casefold().startswith("packed "):
            continue
        packing = PACK.search(lines[index - 1])
        if not packing or CONDITION.search(lines[index - 1]):
            continue
        objects, container = packing.groups()
        # An adjacent packing instruction must bind the requested item to this case.
        contents = re.split(r"\s+and\s+(?:its |the )?", objects.casefold())
        if (requested in contents and container.casefold().split()[-1] == returned.casefold()[7:]):
            yield destination, packing.group() + " " + source


def page_statements(page, section=None):
    text = page.text
    if section:
        lines = text.splitlines()
        start = next((i for i, line in enumerate(lines)
                      if line.strip().rstrip(":").casefold() == section.casefold()), None)
        if start is None:
            return
        end = next((i for i in range(start + 1, len(lines))
                    if SECTION_HEADING.fullmatch(lines[i].strip())), len(lines))
        text = "\n".join(lines[start + 1:end])
    for block in text_blocks(text):
        yield from contextual_sentences(block)


def event_forms(verb):
    irregular = {"drop": ("dropped", "dropping"), "rise": ("rose", "risen", "rising"),
                 "fall": ("fell", "fallen", "falling")}
    stem = verb.removesuffix("e")
    return irregular.get(verb, (stem + "ed", stem + "ing"))


def observed_outcome(pages, question):
    topic = search_words(question.subject) - TOPIC_FILLER
    if not topic:
        return None
    event = CHANGE
    scope = None
    verb = question.qualifiers.get("action")
    if verb:
        forms = "|".join(event_forms(verb.casefold()))
        subject = re.sub(r"^(?:the|an?) ", "", question.subject, flags=re.I)
        event = re.compile(
            rf"\b{re.escape(subject)} (?:(?:has|have|had|is|are|was|were) (?:not )?)?"
            rf"(?:{forms}|did not {re.escape(verb)})\b", re.I)
        if qualifier := question.qualifiers.get("scope"):
            scope = re.compile(rf"\b{re.escape(qualifier)}\b", re.I)
    matches = {}
    for page in pages:
        for sentence in page_statements(page):
            change = event.search(sentence)
            if not change or PROJECTION.search(sentence) or UNASSERTED.search(sentence) or sentence.endswith("?"):
                continue
            # The subject must contribute to the topic. A coincidental mention
            # elsewhere in a long sentence is not enough.
            if verb:
                tail = OUTCOME_BOUNDARY.split(sentence[change.end():], maxsplit=1)[0]
                matched = not scope or scope.search(tail)
            else:
                subject = search_words(sentence[:change.start()])
                matched = len(topic & subject) * 2 >= len(topic) and topic <= search_words(sentence)
            if matched:
                matches.setdefault(sentence.casefold(), (page.number, sentence.lstrip("• ")))
    if len(matches) == 1:
        return next(iter(matches.values()))
    return None


def regular_past(verb):
    verb = verb.casefold()
    if verb.endswith("e"):
        return verb + "d"
    if re.search(r"[^aeiou]y$", verb):
        return verb[:-1] + "ied"
    if re.fullmatch(r"[^aeiou]*[aeiou][^aeiouwxy]", verb):
        verb += verb[-1]
    return verb + "ed"


def count_pattern(question):
    item = re.escape(question.subject)
    fields = question.qualifiers
    if question.attribute == "listed":
        return re.compile(rf"{COUNTED_AMOUNT} {item}\b", re.I), True
    if question.attribute == "actor_action":
        auxiliary, verb = fields["auxiliary"], fields["action"]
        if auxiliary == "did":
            action = rf"(?:(?:has|have|had) )?{regular_past(verb)}"
        else:
            action = f"{auxiliary} {re.escape(verb)}"
        return re.compile(
            rf"\b{re.escape(fields['actor'])} {action} "
            rf"{COUNTED_AMOUNT} {COUNT_MODIFIER}{item}\b", re.I), False
    if question.attribute == "subject_action":
        scope = fields.get("scope")
        tail = rf"{CLAUSE_WORDS}\b{re.escape(scope)}\b" if scope else ""
        return re.compile(
            rf"{COUNTED_AMOUNT} {COUNT_MODIFIER}{item}{SUBJECT_LOCATION} "
            rf"{re.escape(fields['action'])}\b{tail}", re.I), False
    return None, False


def count_fact(pages, question):
    pattern, listed = count_pattern(question)
    if not pattern:
        return None
    facts = {}
    for page in pages:
        for sentence in page_statements(page):
            if UNASSERTED.search(sentence) or sentence.endswith("?"):
                continue
            # Keep stated limits in a listed count. A hypothetical event cannot supply an observed count.
            if not listed and PROJECTION.search(sentence):
                continue
            for clause in sentence.split(";"):
                for match in pattern.finditer(clause):
                    if listed and not ENUMERATION.search(clause[:match.start()]):
                        continue
                    # Reject a range endpoint or comparison that would appear to be a standalone count.
                    if re.search(r"\b(?:between|from)\b.{0,45}\b(?:and|to)\s*$", clause[:match.start()], re.I):
                        continue
                    amount = match["amount"].casefold()
                    facts.setdefault(amount, (page.number, sentence.lstrip("• ")))
    if len(facts) == 1:
        return next(iter(facts.values()))
    return None


def subject_measurement(pages, subject, wording, *, observatory_context=False):
    subject = re.escape(re.sub(r"^the ", "", subject, flags=re.I))
    intro = r"(?:After [^,;.!?]{1,80}, )?"
    direct = re.compile(rf"{intro}(?:the )?{subject} {wording}", re.I)
    role_measurement = re.compile(rf"{intro}the observatory {wording}", re.I)
    named_topic = re.compile(rf"^(?:the )?{subject}(?:['’]s)?\b", re.I)
    identity = re.compile(rf"\b{subject} (?:is|was) [^.;!?]{{1,100}}\b(?:observatory|telescope)\b", re.I)

    matches = {}
    for page in pages:
        statements = [statement.lstrip("• ") for statement in page_statements(page)]
        for index, statement in enumerate(statements):
            match = direct.match(statement)
            excerpt = statement
            # A nearby named classification and continuation can establish the definite referent.
            if observatory_context and not match and index >= 2 and named_topic.match(statements[index - 1]):
                antecedent = identity.search(statements[index - 2])
                if antecedent and (match := role_measurement.match(statement)):
                    excerpt = " ".join((statements[index - 2][antecedent.start():], statements[index - 1], statement))
            if not match or statement.endswith("?") or UNASSERTED.search(statement):
                continue
            remainder = statement
            if match.groupdict().get("plan"):
                left, right = match.span("plan")
                remainder = statement[:left] + statement[right:]
            if not PROJECTION.search(remainder):
                matches.setdefault(match["value"].casefold(), (page.number, excerpt))
    if len(matches) == 1:
        return next(iter(matches.values()))
    return None


def distance_fact(pages, question):
    reference = re.escape(re.sub(r"^the ", "", question.qualifiers["reference"], flags=re.I))
    action = question.qualifiers.get("action")
    if action:
        verb = r"(?:orbit|travel to an orbit)" if action.casefold() == "orbit" else re.escape(action)
        predicate = rf"{PLANNED_PREDICATE} {verb} "
    else:
        predicate = r"(?:is|was|are|were) "
    wording = rf"{predicate}(?P<value>{DISTANCE_VALUE})(?: away)? from (?:the )?{reference}(?=$|[,.;!?)]| and )"
    return subject_measurement(pages, question.subject, wording, observatory_context=True)


def duration_fact(pages, question):
    subject = question.subject
    planned = question.qualifiers["time_basis"] == "planned"
    if not search_words(subject) - TOPIC_FILLER:
        return None
    activity = question.qualifiers.get("activity")
    if activity:
        # The duration must be attached to the requested activity after the shared planning verb.
        wording = (rf"{PLANNED_PREDICATE} (?:spend|(?:[^,.;!?]{{1,100}} and )?undergo) "
                   rf"(?P<value>{TIME_VALUE}) (?:of |on )?{re.escape(activity)}")
    else:
        predicate = rf"{PLANNED_PREDICATE} take" if planned else r"(?:actually )?took"
        wording = rf"{predicate} (?P<value>{TIME_VALUE})"
    return subject_measurement(pages, subject, wording + r"(?=$|[,.;!?—)]| and )",
                               observatory_context=bool(activity))


def measurement_fact(pages, question):
    if question.intent == "distance":
        return distance_fact(pages, question)
    if question.intent == "duration":
        return duration_fact(pages, question)
    subject = re.sub(r"^the ", "", question.subject, flags=re.I).replace("’", "'")
    if not search_words(subject) - TOPIC_FILLER:
        return None
    subject = re.escape(subject)
    section = question.qualifiers.get("section")
    if year := question.qualifiers.get("year"):
        wording = rf"(?:real |nominal )?{subject} (?:is|was) (?P<value>{STATED_VALUE}) in {year}\b"
    else:
        label = question.attribute
        wording = (
            rf"{subject} (?:is|was|measures?|measured) "
            rf"(?:[^,.;!?]{{1,65}}, but at )?(?P<value>{NUMBER} {LENGTH_UNIT})"
            rf"(?: \({NUMBER} {LENGTH_UNIT}\))? in {label}\b"
        )
    pattern = re.compile(r"(?:the )?" + wording, re.I)
    matches = {}
    for page in pages:
        for statement in page_statements(page, section):
            excerpt = statement.lstrip("• ")
            match = pattern.match(excerpt.replace("’", "'"))
            if match and not excerpt.endswith("?") and not PROJECTION.search(excerpt) and not UNASSERTED.search(excerpt):
                matches.setdefault(match["value"].casefold(), (page.number, excerpt))
    if len(matches) == 1:
        return next(iter(matches.values()))
    return None


def cited_fact(pages, question):
    if isinstance(question, str):
        question = interpret_question(question)
    if question.intent == "count":
        return count_fact(pages, question)
    if question.intent == "outcome":
        return observed_outcome(pages, question)
    if question.intent in {"measurement", "distance", "duration"}:
        return measurement_fact(pages, question)
    if question.attribute != "return_destination":
        return None
    facts = {}
    for page in pages:
        for key, excerpt in return_location(list(page_statements(page)), question.subject.casefold()):
            facts.setdefault(key.casefold(), (page.number, excerpt))

    if len(facts) == 1:
        return next(iter(facts.values()))
    return None

