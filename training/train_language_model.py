"""Train a small CPU/CUDA decoder on answers grounded in supplied passages."""
import argparse
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import random
from time import perf_counter

import torch
from torch.nn import functional as F

from training.dataset import load_jsonl
from training.language_model import IGNORE, ByteTokenizer, LanguageModel, batches, supervised
from training.prepare_language_corpus import validate_rows
from training.train_dual_encoder import peak_process_bytes


def loss_sum(model, ids, labels):
    return F.cross_entropy(model(ids).flatten(0, 1), labels.flatten(),
                           ignore_index=IGNORE, reduction="sum")


@torch.inference_mode()
def validation_loss(model, data, size, device):
    model.eval()
    total = tokens = 0
    for ids, target in batches(data, size, device):
        total += loss_sum(model, ids, target).item()
        tokens += target.ne(IGNORE).sum().item()
    return total / tokens


def train_epoch(model, optimizer, data, args, device):
    model.train()
    optimizer.zero_grad(set_to_none=True)
    total_loss = total_tokens = accumulated_tokens = steps = 0
    batch_count = math.ceil(len(data) / args.batch_size)
    for number, (ids, target) in enumerate(batches(data, args.batch_size, device), 1):
        loss = loss_sum(model, ids, target)
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite training loss.")
        loss.backward()
        tokens = target.ne(IGNORE).sum().item()
        accumulated_tokens += tokens
        total_tokens += tokens
        total_loss += loss.item()
        if number % args.accumulate == 0 or number == batch_count:
            for parameter in model.parameters():
                parameter.grad.div_(accumulated_tokens)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            accumulated_tokens = 0
            steps += 1
    return total_loss / total_tokens, steps, total_tokens


def save(path, payload):
    temporary = path.with_suffix(".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("dataset", type=Path)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--resume", type=Path)
    cli.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    cli.add_argument("--epochs", type=int, default=12)
    cli.add_argument("--patience", type=int, default=4)
    cli.add_argument("--batch-size", type=int, default=4)
    cli.add_argument("--accumulate", type=int, default=2)
    cli.add_argument("--learning-rate", type=float, default=0.002)
    cli.add_argument("--seed", type=int, default=42)
    args = cli.parse_args()
    if min(args.epochs, args.patience, args.batch_size, args.accumulate) < 1 or not 0 < args.learning_rate < 1:
        cli.error("Use positive epoch, patience, batch size, accumulation and learning rate values.")
    if args.output.exists():
        cli.error("Choose a new output directory, including when resuming.")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    if device == "cuda" and not torch.cuda.is_available():
        cli.error("CUDA is unavailable. Use --device auto or cpu.")
    torch.manual_seed(args.seed)
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(3)
    rows = load_jsonl(args.dataset)
    validate_rows(rows)
    splits = {split: [row for row in rows if row["split"] == split] for split in ("train", "validation", "test")}
    if not all(splits.values()):
        cli.error("Train, validation and test must have examples.")
    tokenizer = ByteTokenizer.fit(rows)
    model = LanguageModel(tokenizer.size).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    train, valid = ([supervised(row, tokenizer, model.config["context"]) for row in splits[split]]
                    for split in ("train", "validation"))
    settings = {key: getattr(args, key) for key in ("seed", "batch_size", "accumulate", "learning_rate", "patience")}
    dataset_digest = sha256(args.dataset.read_bytes()).hexdigest()
    header = {"format": "language_decoder_v1", "config": model.config, "vocabulary": list(tokenizer.values),
              "dataset_sha256": dataset_digest, "settings": settings}
    history, best_state, best_epoch, seconds = [], None, 0, 0.0
    if args.resume:
        previous = torch.load(args.resume, map_location="cpu", weights_only=True)
        if any(previous.get(key) != value for key, value in header.items()) or "optimizer" not in previous:
            cli.error("Resume requires a matching latest checkpoint, dataset and training settings.")
        history, best_state, best_epoch, seconds = (previous[key] for key in
                                                      ("history", "best_state", "best_epoch", "training_seconds"))
        model.load_state_dict(previous["model"])
        optimizer.load_state_dict(previous["optimizer"])
    if args.epochs <= len(history):
        cli.error("--epochs is the total epoch limit. Set it above the resumed epoch.")
    if history and len(history) - best_epoch >= args.patience:
        cli.error("The resumed run already reached early stopping.")
    args.output.mkdir(parents=True)
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    for epoch in range(len(history) + 1, args.epochs + 1):
        start = perf_counter()
        arranged = list(train)
        random.Random(args.seed + epoch).shuffle(arranged)
        loss, steps, tokens = train_epoch(model, optimizer, arranged, args, device)
        measured = validation_loss(model, valid, args.batch_size, device)
        seconds += perf_counter() - start
        history.append({"epoch": epoch, "train_loss": loss, "validation_loss": measured,
                        "validation_perplexity": math.exp(measured), "optimizer_steps": steps,
                        "train_target_tokens": tokens})
        if not best_epoch or measured < history[best_epoch - 1]["validation_loss"]:
            best_epoch = epoch
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        save(args.output / "latest.pt", {
            **header, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
            "history": history, "best_state": best_state, "best_epoch": best_epoch, "training_seconds": seconds,
        })
        print(f"epoch={epoch} train={loss:.4f} val={measured:.4f} best={best_epoch}", flush=True)
        if epoch - best_epoch >= args.patience:
            break
    save(args.output / "best.pt", {**header, "model": best_state, "epoch": best_epoch})
    memory = {"process_peak_working_set_bytes": peak_process_bytes()}
    if device == "cuda":
        memory["cuda_peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
        memory["cuda_peak_reserved_bytes"] = torch.cuda.max_memory_reserved()
    report = {**header, "device": device, "torch": torch.__version__, "history": history,
              "training_seconds": seconds, "best_epoch": best_epoch, "best": history[best_epoch - 1],
              "parameters": sum(parameter.numel() for parameter in model.parameters()), "memory": memory,
              "splits": {split: {"examples": len(group), "supported": sum(row["supported"] for row in group),
                                 "document_groups": len({row["document_group"] for row in group}),
                                 "documents": len({row["document_id"] for row in group})}
                         for split, group in splits.items()}}
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
