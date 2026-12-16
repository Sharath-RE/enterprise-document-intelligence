"""Narrow fact extraction for questions understood by the local reviewer."""
import re

from backend.app.text import contextual_sentences, text_blocks
from backend.app.search.ranked_search import search_words


WHERE_RETURN = re.compile(
    r"where (?:should|do|can|must) (?:i|we) (?:take|return|bring|drop off) "
    r"(?:the |my |our )?([a-z][a-z -]*?)"
    r"(?: when (?:i(?: am|['’]m)|we(?: are|['’]re)) done with it)?\??", re.I,
)
RETURN = re.compile(r"Return (?:the )?([\w -]+?) to (?:the )?([\w -]+)\.", re.I)
PACK = re.compile(r"\bPack (?:the )?([\w -]+?) (?:in|into) (?:the )?([\w -]+)\.$", re.I)
CONDITION = re.compile(r"\b(?:if|unless|until|except|provided|before|after|only|without|then)\b", re.I)

HOW_MANY = re.compile(r"how many\b", re.I)
LIST_COUNT = re.compile(r"how many ([\w -]+?) are (?:listed|defined|described|there)[?.]?", re.I)
COUNT = r"\d+(?:,\d{3})*|zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve"
ENUMERATION = re.compile(r"\b(?:is composed of|consists of|contains|includes|there are)\b", re.I)
PAST_ACTION = r"[a-z]+(?:ed|en)|built|found|held|left|lost|met|ran|rose|fell|sat|sent|sold|went"
CLAUSE_WORDS = r"(?:(?!\b(?:and|but|whereas|while)\b)[^,.;!?])*?"
OUTCOME_BOUNDARY = re.compile(
    rf"[,.;!?]|\b(?:but|whereas|while|and(?: [\w-]+){{0,6}} "
    rf"(?:{PAST_ACTION}|is|are|was|were|has|have|had))\b", re.I)
PASSIVE_COUNT = re.compile(
    rf"how many (.+?) ((?:were|was|are|have been|had been) (?:{PAST_ACTION}))(?: (.+?))?[?.]?", re.I)
AGENT_COUNT = re.compile(rf"how many (.+?) ((?:has|have|had) .+?) ({PAST_ACTION})[?.]?", re.I)
SUBJECT_COUNT = re.compile(rf"how many (.+?) ({PAST_ACTION})(?: (.+?))?[?.]?", re.I)
COUNTED_AMOUNT = (rf"(?<![\w.,-])(?P<amount>(?:(?:about|approximately|at least|up to|more than|"
                  rf"fewer than) )?(?:{COUNT})(?: (?:hundred|thousand|million|billion))?)")
COUNT_MODIFIER = r"(?:(?!(?:of|per|in|each|and|or|to|through|more|fewer)\b)[A-Za-z-]+ )?"
SUBJECT_LOCATION = (
    r"(?: (?:on|in|at|along|near|within|outside|across)"
    rf"(?: (?!(?:{PAST_ACTION}|was|were|is|are|has|have|had|and|or|but|that|which|who|where)\b)"
    r"[\w-]+){1,12})?"
)
OUTCOME_QUESTION = re.compile(r"what happened to (.+?)[?.]?", re.I)
DID_OUTCOME = re.compile(
    r"did (.+?) (return|recover|decline|increase|decrease|expand|shift|drop|rise|fall)"
    r"(?: (.+?))?[?.]?", re.I,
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


def page_statements(page):
    for block in text_blocks(page.text):
        yield from contextual_sentences(block)


def event_forms(verb):
    irregular = {"drop": ("dropped", "dropping"), "rise": ("rose", "risen", "rising"),
                 "fall": ("fell", "fallen", "falling")}
    stem = verb.removesuffix("e")
    return irregular.get(verb, (stem + "ed", stem + "ing"))


def observed_outcome(pages, query):
    question = OUTCOME_QUESTION.fullmatch(query)
    did = DID_OUTCOME.fullmatch(query)
    if not (question or did):
        return None
    topic = search_words((question or did)[1]) - TOPIC_FILLER
    if not topic:
        return None
    event = CHANGE
    scope = None
    if did:
        forms = "|".join(event_forms(did[2].casefold()))
        subject = re.sub(r"^(?:the|an?) ", "", did[1], flags=re.I)
        event = re.compile(
            rf"\b{re.escape(subject)} (?:(?:has|have|had|is|are|was|were) (?:not )?)?"
            rf"(?:{forms}|did not {re.escape(did[2])})\b", re.I)
        if did[3]:
            scope = re.compile(rf"\b{re.escape(did[3])}\b", re.I)
    matches = {}
    for page in pages:
        for sentence in page_statements(page):
            change = event.search(sentence)
            if not change or PROJECTION.search(sentence) or UNASSERTED.search(sentence) or sentence.endswith("?"):
                continue
            # The subject must contribute to the topic. A coincidental mention
            # elsewhere in a long sentence is not enough.
            if did:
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


def count_pattern(query):
    listed = LIST_COUNT.fullmatch(query)
    if listed:
        return re.compile(rf"{COUNTED_AMOUNT} {re.escape(listed[1])}\b", re.I), True
    agent = AGENT_COUNT.fullmatch(query)
    if agent:
        # The question moves the auxiliary before the agent. Source prose uses agent, auxiliary, action.
        auxiliary, subject = agent[2].split(" ", 1)
        return re.compile(
            rf"\b{re.escape(subject)} {auxiliary} {re.escape(agent[3])} "
            rf"{COUNTED_AMOUNT} {COUNT_MODIFIER}{re.escape(agent[1])}\b", re.I), False
    subject = PASSIVE_COUNT.fullmatch(query) or SUBJECT_COUNT.fullmatch(query)
    if subject:
        item, action, scope = subject.groups()
        tail = rf"{CLAUSE_WORDS}\b{re.escape(scope)}\b" if scope else ""
        return re.compile(
            rf"{COUNTED_AMOUNT} {COUNT_MODIFIER}{re.escape(item)}{SUBJECT_LOCATION} "
            rf"{re.escape(action)}\b{tail}", re.I), False
    return None, False


def count_fact(pages, query):
    pattern, listed = count_pattern(query)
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


def cited_fact(pages, query):
    if HOW_MANY.match(query):
        return count_fact(pages, query)
    location = WHERE_RETURN.fullmatch(query)
    if not location:
        return observed_outcome(pages, query)
    facts = {}
    for page in pages:
        for key, excerpt in return_location(list(page_statements(page)), location[1].casefold()):
            facts.setdefault(key.casefold(), (page.number, excerpt))

    if len(facts) == 1:
        return next(iter(facts.values()))
    return None

