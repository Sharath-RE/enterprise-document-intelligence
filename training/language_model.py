"""A small causal decoder and a training-fitted UTF-8 tokenizer."""
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F


PAD, BOS, EOS, UNKNOWN = range(4)
IGNORE = -100
ABSTAIN = "Insufficient evidence."


def prompt(passage, question):
    return f"Passage: {passage}\nQuestion: {question}\nAnswer: "


def answer_text(row):
    return row["answer"] if row["supported"] else ABSTAIN


@dataclass(frozen=True)
class ByteTokenizer:
    values: tuple[int, ...]

    def __post_init__(self):
        if not self.values or tuple(sorted(set(self.values))) != self.values or not all(
            type(value) is int and 0 <= value < 256 for value in self.values
        ):
            raise ValueError("Invalid byte vocabulary.")

    @classmethod
    def fit(cls, rows):
        values = set()
        for row in rows:
            if row["split"] == "train":
                values.update((prompt(row["passage"], row["question"]) + answer_text(row)).encode("utf-8"))
        return cls(tuple(sorted(values)))

    @property
    def size(self):
        return len(self.values) + 4

    def encode(self, text):
        ids = {value: index + 4 for index, value in enumerate(self.values)}
        return [ids.get(byte, UNKNOWN) for byte in text.encode("utf-8")]

    def decode(self, ids):
        return b"".join(b"?" if index == UNKNOWN else bytes((self.values[index - 4],))
                        for index in ids if index == UNKNOWN or index >= 4).decode("utf-8", errors="replace")


class CausalBlock(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        self.norm1 = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, width * 3, bias=False)
        self.attention_out = nn.Linear(width, width, bias=False)
        self.norm2 = nn.LayerNorm(width)
        self.feedforward = nn.Sequential(nn.Linear(width, width * 2), nn.GELU(), nn.Linear(width * 2, width))

    def forward(self, x):
        batch, length, width = x.shape
        q, k, v = (value.reshape(batch, length, self.heads, width // self.heads).transpose(1, 2)
                   for value in self.qkv(self.norm1(x)).chunk(3, dim=-1))
        attention = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.attention_out(attention.transpose(1, 2).reshape(batch, length, width))
        return x + self.feedforward(self.norm2(x))


class LanguageModel(nn.Module):
    def __init__(self, vocab_size, context=384, width=64, heads=4, layers=2):
        super().__init__()
        if width % heads:
            raise ValueError("The width must be divisible by the attention head count.")
        self.config = dict(vocab_size=vocab_size, context=context, width=width, heads=heads, layers=layers)
        self.tokens = nn.Embedding(vocab_size, width, padding_idx=PAD)
        self.positions = nn.Embedding(context, width)
        self.blocks = nn.Sequential(*(CausalBlock(width, heads) for _ in range(layers)))
        self.norm = nn.LayerNorm(width)
        nn.init.normal_(self.tokens.weight, std=0.02)
        nn.init.normal_(self.positions.weight, std=0.02)
        with torch.no_grad():
            self.tokens.weight[PAD].zero_()

    def forward(self, ids):
        length = ids.shape[1]
        if length > self.config["context"]:
            raise ValueError("Input exceeds the context length.")
        x = self.tokens(ids) + self.positions(torch.arange(length, device=ids.device))
        return F.linear(self.norm(self.blocks(x)), self.tokens.weight)


def supervised(row, tokenizer, context):
    prefix = [BOS, *tokenizer.encode(prompt(row["passage"], row["question"]))]
    target = [*tokenizer.encode(answer_text(row)), EOS]
    if len(prefix) + len(target) - 1 > context:
        raise ValueError(f"{row['id']}: prompt and target exceed the configured context.")
    return (prefix + target)[:-1], [IGNORE] * (len(prefix) - 1) + target


def batches(examples, size, device):
    for start in range(0, len(examples), size):
        selected = examples[start:start + size]
        length = max(len(ids) for ids, _ in selected)
        yield (
            torch.tensor([ids + [PAD] * (length - len(ids)) for ids, _ in selected], device=device),
            torch.tensor([labels + [IGNORE] * (length - len(labels)) for _, labels in selected], device=device),
        )


@torch.inference_mode()
def generate(model, tokenizer, passage, question, max_new=72):
    ids = [BOS, *tokenizer.encode(prompt(passage, question))]
    if len(ids) > model.config["context"]:
        raise ValueError("Passage and question exceed the configured context.")
    emitted = []
    device = next(model.parameters()).device
    for _ in range(min(max_new, model.config["context"] - len(ids) + 1)):
        scores = model(torch.tensor([ids], device=device))[0, -1].clone()
        scores[[PAD, BOS, UNKNOWN]] = -torch.inf
        next_id = scores.argmax().item()
        if next_id == EOS:
            break
        ids.append(next_id)
        emitted.append(next_id)
    return tokenizer.decode(emitted).strip()


def load_language_model(path, device="cpu"):
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    if checkpoint.get("format") != "language_decoder_v1":
        raise ValueError("Unsupported decoder checkpoint.")
    tokenizer = ByteTokenizer(tuple(checkpoint["vocabulary"]))
    model = LanguageModel(**checkpoint["config"]).to(device)
    if tokenizer.size != model.config["vocab_size"]:
        raise ValueError("Checkpoint vocabulary differs from the model width.")
    model.load_state_dict(checkpoint["model"])
    return model.eval(), tokenizer
