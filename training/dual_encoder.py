"""Optional PyTorch retrieval components. The main reviewer does not import this module."""
from itertools import islice

import torch
from torch import nn
from torch.nn import functional as F

from training.tokenizer import PAD, UNK, Vocabulary


QUESTION_LENGTH = 64
PASSAGE_LENGTH = 192
DEFAULT_BATCH_SIZE = 4


class TextEncoder(nn.Module):
    def __init__(self, vocab_size, embedding_width, vector_width):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_width, padding_idx=PAD)
        self.projection = nn.Linear(embedding_width, vector_width, bias=False)

    def forward(self, ids):
        tokens = ids.ne(PAD).unsqueeze(-1)
        pooled = (self.embedding(ids) * tokens).sum(dim=1) / tokens.sum(dim=1).clamp_min(1)
        return F.normalize(self.projection(pooled), dim=-1)


class DualEncoder(nn.Module):
    def __init__(self, vocab_size, embedding_width=64, vector_width=32):
        super().__init__()
        self.embedding_width = embedding_width
        self.vector_width = vector_width
        self.question_encoder = TextEncoder(vocab_size, embedding_width, vector_width)
        self.passage_encoder = TextEncoder(vocab_size, embedding_width, vector_width)

    def forward(self, question_ids, positive_ids, negative_ids):
        query = self.question_encoder(question_ids)
        positive = self.passage_encoder(positive_ids)
        negative = self.passage_encoder(negative_ids)
        return torch.stack(((query * positive).sum(dim=-1), (query * negative).sum(dim=-1)), dim=-1)


def contrastive_loss(similarities, temperature=0.07):
    if temperature <= 0:
        raise ValueError("Temperature must be positive.")
    targets = torch.zeros(similarities.shape[0], dtype=torch.long, device=similarities.device)
    return F.cross_entropy(similarities / temperature, targets)


def pair_batches(pairs, vocabulary, batch_size=DEFAULT_BATCH_SIZE, device="cpu"):
    if batch_size < 1:
        raise ValueError("Batch size must be positive.")
    pending = []
    for pair in pairs:
        question = vocabulary.encode(pair.question, QUESTION_LENGTH)
        positive = vocabulary.encode(pair.positive.text, PASSAGE_LENGTH)
        negative = vocabulary.encode(pair.negative.text, PASSAGE_LENGTH)
        # Different passages can collapse to the same input after truncation or unknown-token replacement.
        if positive == negative:
            continue
        pending.append((question, positive, negative))
        if len(pending) == batch_size:
            yield tuple(torch.tensor(column, dtype=torch.long, device=device) for column in zip(*pending))
            pending.clear()
    if pending:
        yield tuple(torch.tensor(column, dtype=torch.long, device=device) for column in zip(*pending))


@torch.inference_mode()
def rank_passages(model, vocabulary, query, chunks, batch_size=DEFAULT_BATCH_SIZE):
    """Return the same scored (score, page, text) entries as the existing rankers."""
    if batch_size < 1:
        raise ValueError("Batch size must be positive.")
    device = next(model.parameters()).device
    query_ids = vocabulary.encode(query, QUESTION_LENGTH)
    if all(token in (PAD, UNK) for token in query_ids):
        return []
    vector = model.question_encoder(torch.tensor([query_ids], device=device))
    matches = []
    chunks = iter(chunks)
    while batch := list(islice(chunks, batch_size)):
        usable = []
        for page, text in batch:
            ids = vocabulary.encode(text, PASSAGE_LENGTH)
            if any(token not in (PAD, UNK) for token in ids):
                usable.append((page, text, ids))
        if usable:
            vectors = model.passage_encoder(torch.tensor([ids for _, _, ids in usable], device=device))
            scores = (vectors @ vector.T).flatten().tolist()
            matches.extend((score, page, text) for score, (page, text, _) in zip(scores, usable))
    return sorted(matches, key=lambda item: -item[0])


def save_checkpoint(path, model, vocabulary):
    with path.open("xb") as file:
        torch.save({
            "format": "dual_encoder_v1",
            "vocabulary": vocabulary.payload(),
            "embedding_width": model.embedding_width,
            "vector_width": model.vector_width,
            "state": {name: value.detach().cpu() for name, value in model.state_dict().items()},
        }, file)


def load_checkpoint(path, device="cpu"):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict) or payload.get("format") != "dual_encoder_v1":
        raise ValueError("Unsupported dual encoder checkpoint format.")
    vocabulary = Vocabulary.from_payload(payload["vocabulary"])
    model = DualEncoder(len(vocabulary.terms), payload["embedding_width"], payload["vector_width"])
    model.load_state_dict(payload["state"])
    return model.to(device).eval(), vocabulary
