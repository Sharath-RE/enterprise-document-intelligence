"""Train a decoder to select a source excerpt or abstain. Standalone pilot."""
import argparse
from collections import Counter
import json
from pathlib import Path
import random
from time import perf_counter

import torch
from torch.nn import functional as F

from training.dataset import load_jsonl
from training.language_model import BOS, PAD, ByteTokenizer, LanguageModel
from training.prepare_language_corpus import validate_rows


def synthetic():
    entities = {"train": ("Assembly", "Inspection", "Painting", "Calibration", "Delivery", "Cleaning"),
                "validation": ("Packing", "Review")}
    for split, activities in entities.items():
        for activity in activities:
            for index in range(8):
                amount = index + 2
                text = f"{activity} took {amount} days."
                alternative = f"Installation took {amount} days. {activity} was scheduled for July."
                for variant, question in enumerate((f"How long did {activity.lower()} take?",
                                                     f"What was the duration of {activity.lower()}?")):
                    group = f"synthetic-{activity.lower()}"
                    base = dict(document_id=group, document_group=group, split=split, question=question)
                    for polarity, passage in ((True, text), (False, alternative)):
                        yield dict(base, id=f"{group}-{index}-{variant}-{int(polarity)}", passage=passage,
                                   supported=polarity, answer=f"{amount} days" if polarity else "")


def encode(tokenizer, question, passage, limit):
    ids = [BOS, *tokenizer.encode(f"Question: {question}\nEvidence: {passage}\nSupports answer: ")]
    return ids if len(ids) <= limit else None


def logits(model, encoded, label_ids):
    device = next(model.parameters()).device
    size = max(map(len, encoded))
    ids = torch.tensor([row + [PAD] * (size - len(row)) for row in encoded], device=device)
    positions = torch.tensor([len(row) - 1 for row in encoded], device=device)
    return model(ids)[torch.arange(len(ids), device=device), positions][:, label_ids]


@torch.inference_mode()
def score_passages(model, tokenizer, question, candidates):
    retained = []
    for candidate in candidates:
        ids = encode(tokenizer, question, candidate, model.config["context"])
        if ids:
            retained.append((candidate, ids))
    label_ids = tokenizer.encode("01")
    scored = []
    for offset in range(0, len(retained), 8):
        batch = retained[offset:offset + 8]
        probability = logits(model, [ids for _, ids in batch], label_ids).softmax(dim=-1)[:, 1].tolist()
        scored.extend((score, text) for score, (text, _) in zip(probability, batch, strict=True))
    return sorted(scored, key=lambda pair: -pair[0])


def load_selector(path):
    checkpoint = torch.load(path, weights_only=True, map_location="cpu")
    if checkpoint.get("format") != "grounded_selector_v1":
        raise ValueError("Unsupported selector checkpoint.")
    model = LanguageModel(**checkpoint["config"])
    model.load_state_dict(checkpoint["state"])
    return model.eval(), ByteTokenizer(tuple(checkpoint["vocabulary"])), checkpoint["threshold"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--epochs", type=int, default=6)
    args = parser.parse_args()
    if args.output.exists() or args.epochs < 1:
        parser.error("Choose a positive epoch count and new output.")
    original = load_jsonl(args.corpus)
    validate_rows(original)
    rows = [row for row in original if row["split"] in {"train", "validation"}] + list(synthetic())
    tokenizer = ByteTokenizer.fit(rows)
    torch.manual_seed(42)
    torch.set_num_threads(3)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = LanguageModel(tokenizer.size).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    encoded = {split: [(ids, int(row["supported"])) for row in rows if row["split"] == split
                       if (ids := encode(tokenizer, row["question"], row["passage"], model.config["context"]))]
               for split in ("train", "validation")}
    labels = tokenizer.encode("01")
    if any(label < 4 for label in labels):
        raise ValueError("Both selector labels must exist in the training vocabulary.")
    rng = random.Random(42)
    history, best = [], None
    start = perf_counter()
    for epoch in range(1, args.epochs + 1):
        model.train()
        rng.shuffle(encoded["train"])
        losses = []
        for offset in range(0, len(encoded["train"]), 8):
            batch = encoded["train"][offset:offset + 8]
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(logits(model, [ids for ids, _ in batch], labels),
                                   torch.tensor([label for _, label in batch], device=device))
            loss.backward()
            optimizer.step()
            losses.append(loss.item() * len(batch))
        model.eval()
        with torch.inference_mode():
            valid = encoded["validation"]
            probabilities = torch.cat([logits(model, [ids for ids, _ in valid[i:i + 8]], labels)
                                       for i in range(0, len(valid), 8)])
            targets = torch.tensor([label for _, label in valid], device=device)
            measured = F.cross_entropy(probabilities, targets).item()
            scores = probabilities.softmax(dim=1)[:, 1].tolist()
        history.append({"epoch": epoch, "train_loss": sum(losses) / len(encoded["train"]),
                        "validation_loss": measured})
        if best is None or measured < best[0]:
            best = measured, epoch, scores, {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        print(history[-1], flush=True)
    targets = [target for _, target in encoded["validation"]]
    thresholds = (0.5, 0.65, 0.75, 0.85, 0.95, 1.01)
    def counts(threshold):
        return Counter((target, score >= threshold) for target, score in zip(targets, best[2], strict=True))
    threshold = max(thresholds, key=lambda trial: (
        counts(trial)[1, True] - 2 * counts(trial)[0, True], -counts(trial)[0, True], trial))
    selected = counts(threshold)
    args.output.mkdir(parents=True)
    torch.save({"format": "grounded_selector_v1", "config": model.config, "vocabulary": tokenizer.values,
                "state": best[3], "threshold": threshold}, args.output / "best.pt")
    report = {"device": device, "seed": 42, "best_epoch": best[1], "threshold": threshold,
              "validation_true_positive": selected[1, True], "validation_false_positive": selected[0, True],
              "counts": {split: len(items) for split, items in encoded.items()},
              "synthetic_rows": sum(row["document_group"].startswith("synthetic-") for row in rows),
              "parameters": sum(parameter.numel() for parameter in model.parameters()),
              "training_seconds": perf_counter() - start, "history": history}
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
