"""A deterministic question-overlap and typed-span baseline for the QA probe."""
import math
import re
from collections import Counter

from training.span_qa import COMMON, stem

WORD = re.compile(r'[^\W_]+')
STOP = COMMON | set('when who why was were how many where much what has have had this their than them also named '
                    'first did there be which called name s you your they its'.split())
SENTENCE = re.compile(r'[^.!?\n]+(?:[.!?]+(?=\s|$)|$)|[^.!?\n]+')
MONTH = r'(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sept?(?:ember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)'
DATE = re.compile(rf'\b(?:\d{{1,2}} {MONTH} \d{{4}}|{MONTH} \d{{1,2}},? \d{{4}}|(?:1[0-9]|20)\d{{2}})\b',re.I)
YEAR = re.compile(r'\b(?:1[0-9]|20)\d{2}\b')
NUMBER = re.compile(r'(?<!\w)[£$€]?\d+(?:[,.]\d+)*%?(?!\w)')
PROPER = re.compile(r"(?<!\w)[A-Z][^\W\d_]*(?:(?:[ -](?:of|the|and) )?[A-Z][^\W\d_]*| [A-Z][^\W\d_]*){0,3}")
PHRASE = re.compile(r"(?:\b(?:is|was|are|were|means|became|included|called|named|by|in|to|at)\s+)([^,;:.!?()]{2,75})",re.I)


def words(text):
    return [stem(item.group().casefold()) for item in WORD.finditer(text) if item.group().casefold() not in STOP]


def candidates(text, question):
    lower = question.casefold()
    if re.search(r'\b(?:which|what|in what) year\b', lower):
        primary = YEAR
    elif re.search(r'\bwhen\b|\bwhat date\b', lower):
        primary = DATE
    elif re.search(r'\bhow (?:many|much|long|far|old)\b|\bwhat percent', lower):
        primary = NUMBER
    elif re.search(r'^who\b|\bwhich (?:country|city|person|team|company)\b|^where\b', lower):
        primary = PROPER
    else:
        primary = None
    if primary:
        for match in primary.finditer(text):
            yield match.start(),match.end(),1.
    for match in PROPER.finditer(text):
        yield match.start(),match.end(),.15
    for match in PHRASE.finditer(text):
        sample=match[1]
        cut=re.search(r'\b(?:because|although|which|who|that|when|where|with)\b',sample,re.I)
        sample=(sample[:cut.start()] if cut else sample).rstrip()
        if 1<=len(sample.split())<=9:
            yield match.start(1),match.start(1)+len(sample),.2


def lexical(row):
    question,passage=row['question'],row['passage']
    meaningful=set(words(question))
    counts=Counter(words(passage))
    sentences=list(SENTENCE.finditer(passage))
    best=None
    for sentence in sentences:
        line=sentence[0]
        anchors=[(m.start(),stem(m[0].casefold())) for m in WORD.finditer(line) if stem(m[0].casefold()) in meaningful]
        shared={term for _,term in anchors}
        overlap=sum(1/math.sqrt(counts[term]) for term in shared)
        for start,end,bonus in candidates(line,question):
            answer=line[start:end].strip()
            if not answer:
                continue
            answer_terms=set(words(answer))
            novel=len(answer_terms-meaningful)/max(1,len(answer_terms))
            distance=min((abs(at-start) for at,_ in anchors),default=130)
            score=overlap+bonus+.5*novel-0.005*min(distance,130)-.025*len(answer.split())
            if not shared:
                score-=2.
            if not novel:
                score-=1.
            at=sentence.start()+start+len(line[start:end])-len(line[start:end].lstrip())
            option=(score,-at,answer)
            best=max(best,option) if best else option
    if best is None:
        first=next(WORD.finditer(passage),None)
        if first is None:
            return dict(score=-10.,span=dict(text=passage,start=0,end=len(passage)))
        return dict(score=-10.,span=dict(text=first[0],start=first.start(),end=first.end()))
    score,negative_at,answer=best
    at=-negative_at
    return dict(score=score,span=dict(text=answer,start=at,end=at+len(answer)))
