import re


BULLET = re.compile(r"^\s*(?:[-\u2022\u25aa\u25cf\ufffd]|\d+[)])\s+")
SENTENCE_BREAK = re.compile(
    r"(?<!\b[A-Z]\.[A-Z]\.)(?<!\b[A-Z]\.)(?<!\b[Ff]ig\.)(?<!\b[Mm][rs]\.)(?<=[.!?])\s+"
)


def text_blocks(text):
    """Keep wrapped lines together without crossing blank lines or bullets."""
    lines = []
    for line in text.splitlines():
        if (not line.strip() or BULLET.match(line)) and lines:
            yield " ".join(" ".join(lines).split())
            lines = []
        if line.strip():
            lines.append(line)
    if lines:
        yield " ".join(" ".join(lines).split())


def sentences(block):
    yield from (sentence for sentence in SENTENCE_BREAK.split(block) if sentence)


FOLLOWING_CONDITION = re.compile(
    r"^(?:This|That|These|It)\b[^.!?]{0,65}\b(?:only if|unless|except when|provided that)\b",
    re.I,
)


def contextual_sentences(block):
    """Keep an immediately following explicit qualification with its statement."""
    previous = None
    for sentence in sentences(block):
        if previous is not None and FOLLOWING_CONDITION.search(sentence):
            previous += " " + sentence
        else:
            if previous is not None:
                yield previous
            previous = sentence
    if previous is not None:
        yield previous

