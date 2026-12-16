"""Conservative sentence templates that preserve the details in the quoted text."""
import re


RULES = (
    (
        re.compile(r"The ([\w -]+) can accommodate up to (\d+) people at a time\."),
        r"At most \2 people can use the \1 at once.",
    ),
    (
        re.compile(r"Return the ([\w -]+) to the ([\w -]+)\."),
        r"Take the \1 back to the \2.",
    ),
    (
        re.compile(r"The ([\w -]+) begins at (\d{1,2}:\d{2} [ap]\.m\.)"),
        r"The \1 starts at \2",
    ),
)


def explain_sentence(sentence):
    if re.search(r"\b(?:if|unless|until|except|provided|when|after|before|only|without)\b", sentence, re.I):
        return None
    for pattern, replacement in RULES:
        match = pattern.fullmatch(sentence)
        if match:
            return match.expand(replacement)
    return None

