"""Small question/passage encoder with exact offsets into the original passage."""
from collections import Counter
from dataclasses import dataclass
from functools import cached_property, lru_cache
import unicodedata
from zlib import crc32

import torch
from torch import nn

from training.tokenizer import PUNCTUATION, TOKEN

PAD, UNK, CLS, SEP, NUM = range(5)
SPECIAL = ('<pad>', '<unk>', '<cls>', '<sep>', '<number>')
COMMON = set('a an the of did do is was were how for with in on to does by this and what which where as from'.split())


def stem(term):
    return term[:-1] if len(term) > 4 and term.endswith('s') else term


@lru_cache(maxsize=8192)
def subwords(term):
    return tuple(1 + crc32(part.encode('utf-8')) % 511 for part in ('^' + term[:3], term[-3:] + '$'))


def tokens(text):
    for match in TOKEN.finditer(text.translate(PUNCTUATION)):
        term = unicodedata.normalize('NFKC', match.group()).casefold()
        yield (term.replace(',', '') if term[0].isdecimal() else term, *match.span())


@dataclass(frozen=True)
class SpanVocabulary:
    terms: tuple

    def __post_init__(self):
        if self.terms[:len(SPECIAL)] != SPECIAL or len(set(self.terms)) != len(self.terms):
            raise ValueError('Invalid span vocabulary.')

    @cached_property
    def ids(self):
        return {value: index for index, value in enumerate(self.terms)}

    @classmethod
    def fit(cls, rows, limit=4096):
        counts = Counter(term for row in rows if row['split'] == 'train'
                         for field in ('question', 'passage') for term, _, _ in tokens(row[field]))
        if not counts:
            raise ValueError('Vocabulary requires training rows.')
        ordered = sorted(counts, key=lambda term: (-counts[term], term))
        return cls(SPECIAL + tuple(ordered[:limit - len(SPECIAL)]))

    def get(self, term):
        return self.ids.get(term, NUM if term[0].isdecimal() else UNK)


@dataclass(frozen=True)
class Config:
    width: int = 48
    heads: int = 4
    layers: int = 2
    feedforward: int = 96
    question_tokens: int = 48
    passage_tokens: int = 144
    stride: int = 96
    max_answer_tokens: int = 36
    evidence_features: bool = False

    @property
    def length(self):
        return self.question_tokens + self.passage_tokens + 2


@dataclass(frozen=True)
class Window:
    row: int
    ids: tuple
    prefix: int
    offsets: tuple
    target: tuple | None
    features: tuple = ()
    pieces: tuple = ()
    boundaries: tuple = ()


def windows(question, passage, vocabulary, config, row=0, gold=None):
    query = [t for t, _, _ in list(tokens(question))[:config.question_tokens]]
    prefix = (CLS, *(vocabulary.get(t) for t in query), SEP)
    terms = list(tokens(passage))
    meaningful = {t for t in query if t[0].isalnum() and t not in COMMON}
    stems = {stem(t) for t in meaningful}
    for start in range(0, len(terms), config.stride):
        selected = terms[start:start + config.passage_tokens]
        offsets = tuple((left, right) for _, left, right in selected)
        target = None
        if gold:
            starts = {left: i for i, (left, _) in enumerate(offsets)}
            ends = {right: i for i, (_, right) in enumerate(offsets)}
            left, right = starts.get(gold['start']), ends.get(gold['end'])
            if left is not None and right is not None and left <= right < left + config.max_answer_tokens:
                target = (left + len(prefix), right + len(prefix))
        features, pieces = (), ()
        if config.evidence_features:
            flags = []
            for i, (term, left, _) in enumerate(selected, start):
                gap = passage[terms[i - 1][2]:left] if i else ''
                flags.append((term in meaningful, stem(term) in stems, term[0].isdecimal(), '\n' in gap, len(gap) >= 2))
            features = ((0,) * 5,) * len(prefix) + tuple(flags)
            pieces = ((0, 0), *(subwords(term) for term in query), (0, 0),
                      *(subwords(term) for term, _, _ in selected))
        yield Window(row, prefix + tuple(vocabulary.get(t) for t, _, _ in selected), len(prefix), offsets,
                     target, features, pieces)
        if start + config.passage_tokens >= len(terms):
            break


def encode_rows(rows, vocabulary, config):
    encoded = []
    for index, row in enumerate(rows):
        group = list(windows(row['question'], row['passage'], vocabulary, config, index, row['answer_span']))
        if not group or row['answer_span'] and not any(window.target is not None for window in group):
            raise ValueError(f"Could not represent example {row['id']} with the span windows.")
        encoded.extend(group)
    return encoded


def batch(windows_, device):
    length = max(len(window.ids) for window in windows_)
    ids = torch.tensor([window.ids + (PAD,) * (length - len(window.ids)) for window in windows_], device=device)
    prefix = torch.tensor([window.prefix for window in windows_], device=device)
    positions = torch.arange(length, device=device)
    passage = (positions >= prefix[:, None]) & (ids != PAD)
    target = torch.tensor([window.target or (-100, -100) for window in windows_], device=device)
    return ids, passage, target


def evidence_batch(group, length, device):
    flags = [item.features + ((0,) * 5,) * (length - len(item.ids)) for item in group]
    pieces = [item.pieces + ((0, 0),) * (length - len(item.ids)) for item in group]
    return (torch.tensor(flags, dtype=torch.float32, device=device), torch.tensor(pieces, device=device))


class SpanEncoder(nn.Module):
    def __init__(self, vocab_size, config):
        super().__init__()
        self.config = config
        self.words = nn.Embedding(vocab_size, config.width, padding_idx=PAD)
        self.positions = nn.Embedding(config.length, config.width)
        self.segments = nn.Embedding(2, config.width)
        layer = nn.TransformerEncoderLayer(config.width, config.heads, config.feedforward, dropout=.1,
                                           activation='gelu', batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, config.layers, norm=nn.LayerNorm(config.width),
                                             enable_nested_tensor=False)
        self.span = nn.Linear(config.width, 2)
        self.answerable = nn.Linear(config.width, 1)
        if config.evidence_features:
            self.flags = nn.Linear(5, config.width, bias=False)
            self.pieces = nn.Embedding(512, config.width, padding_idx=0)
            self.verify = nn.Sequential(nn.Linear(config.width * 3, config.width), nn.GELU(), nn.Linear(config.width, 1))

    def encode(self, ids, passage, features=None):
        position = torch.arange(ids.shape[1], device=ids.device)
        if features is not None:
            origin = passage.long().argmax(1)[:, None]
            position = position - passage * origin
        x = self.words(ids) + self.positions(position)
        if features is not None:
            flags, pieces = features
            x = x + self.flags(flags) + .3 * self.pieces(pieces).sum(-2)
        return self.encoder(x + self.segments(passage.long()), src_key_padding_mask=ids == PAD)

    def forward(self, ids, passage, features=None, *, context=False):
        x = self.encode(ids, passage, features)
        start, end = self.span(x).unbind(-1)
        output = start.masked_fill(~passage, -1e4), end.masked_fill(~passage, -1e4), self.answerable(x[:, 0]).squeeze(-1)
        return (output, x) if context else output

    def verify_span(self, encoding, begins, finishes):
        index = torch.arange(encoding.shape[0], device=encoding.device)
        return self.verify(torch.cat((encoding[:, 0], encoding[index, begins], encoding[index, finishes]), -1)).squeeze(-1)


def objective(output, targets):
    start, end, answerable = output
    positives = (targets[:, 0] >= 0)
    classification = nn.functional.binary_cross_entropy_with_logits(answerable, positives.float())
    span = sum(nn.functional.cross_entropy(logits, targets[:, index], reduction='sum')
               for index, logits in enumerate((start, end)))
    return classification + span / (2 * positives.sum().clamp(min=1))


def span_choices(output, passage, max_tokens):
    start, end, logits = output
    positions = torch.arange(start.shape[1], device=start.device)
    ends = positions[:, None] + torch.arange(max_tokens, device=start.device)
    clipped = ends.clamp(max=start.shape[1] - 1)
    combined = start.log_softmax(-1)[:, :, None] + end.log_softmax(-1)[:, clipped]
    valid = passage[:, :, None] & passage[:, clipped] & (ends < start.shape[1])
    scores, indices = combined.masked_fill(~valid, float('-inf')).flatten(1).max(1)
    begins = indices // max_tokens
    finishes = begins + indices % max_tokens
    return logits + .25 * scores, begins, finishes


def select_spans(output, passage, max_tokens):
    return tuple(value.tolist() for value in span_choices(output, passage, max_tokens))


def conditioned_forward(model, ids, passage, group, targets=None, *, span_limit=None, distractors=None):
    features = evidence_batch(group, ids.shape[1], ids.device)
    output, encoding = model(ids, passage, features, context=True)
    if group[0].boundaries:
        length = ids.shape[1]
        boundary = torch.tensor([item.boundaries + ((False, False),) * (length - len(item.ids))
                                 for item in group], device=ids.device)
        output = (output[0].masked_fill(~boundary[:, :, 0], float('-inf')),
                  output[1].masked_fill(~boundary[:, :, 1], float('-inf')), output[2])
    score, begins, finishes = span_choices(output, passage, span_limit or model.config.max_answer_tokens)
    confidence = model.verify_span(encoding, begins, finishes)
    loss = None
    if targets is not None:
        correct = (begins == targets[:, 0]) & (finishes == targets[:, 1])
        selected_loss = nn.functional.binary_cross_entropy_with_logits(confidence, correct.float())
        gold_confidence = model.verify_span(encoding, *targets.clamp(min=0).unbind(1))
        valid = targets[:, 0] >= 0
        gold_loss = (nn.functional.softplus(-gold_confidence) * valid).sum() / valid.sum().clamp(min=1)
        loss = objective(output, targets) + .5 * (selected_loss + gold_loss)
        if distractors is not None:
            loss = loss + .5 * conditional_margin(output, targets, distractors)
    return (score + confidence, begins, finishes), loss


def conditional_margin(output, targets, distractors):
    """Prefer this question's span to a different annotated span in the same passage."""
    valid = (distractors[:, 0] >= 0) & (targets[:, 0] >= 0)
    rows = valid.nonzero(as_tuple=True)[0]
    if not rows.numel():
        return output[2].sum() * 0
    start, end = output[:2]
    gold = start[rows, targets[rows, 0]] + end[rows, targets[rows, 1]]
    other = start[rows, distractors[rows, 0]] + end[rows, distractors[rows, 1]]
    return nn.functional.softplus(1 + other - gold).mean()


def source_span(window, begin, finish, passage):
    left, right = begin - window.prefix, finish - window.prefix
    if not 0 <= left <= right < len(window.offsets):
        raise ValueError('Predicted span is outside the source passage.')
    start, end = window.offsets[left][0], window.offsets[right][1]
    return {'text': passage[start:end], 'start': start, 'end': end}
