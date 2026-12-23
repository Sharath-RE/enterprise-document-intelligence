"""Train and evaluate the local retrieval pilot from random initialization."""
import argparse
import ctypes
from copy import deepcopy
from hashlib import sha256
from itertools import product
import json
import os
from pathlib import Path
import random
import sys
from time import perf_counter

import torch

from backend.app.search.trained import trained_fusion
from training.dataset import load_jsonl, validate
from training.dual_encoder import (
    DualEncoder, contrastive_loss, load_checkpoint, pair_batches, rank_passages, save_checkpoint,
)
from training.retrieval_eval import cases_for_split, score_rankings, validation_loss
from training.retrieval_pairs import contrastive_pairs
from training.tokenizer import Vocabulary


def peak_process_bytes():
    if sys.platform == "win32":
        from ctypes import wintypes

        class Counters(ctypes.Structure):
            _fields_ = [("size", wintypes.DWORD), ("faults", wintypes.DWORD),
                        ("peak_working_set", ctypes.c_size_t), ("other", ctypes.c_size_t * 7)]

        process = ctypes.windll.kernel32.GetCurrentProcess
        process.restype = wintypes.HANDLE
        counters = Counters()
        counters.size = ctypes.sizeof(counters)
        result = ctypes.windll.psapi.GetProcessMemoryInfo(
            wintypes.HANDLE(process()), ctypes.byref(counters), counters.size)
        if not result:
            raise ctypes.WinError()
        return counters.peak_working_set
    import resource
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak if sys.platform == "darwin" else peak * 1024


def rankings(model, vocabulary, cases):
    return [rank_passages(model, vocabulary, case["question"], case["chunks"]) for case in cases]


def hybrid_rankings(cases, ranked, policy):
    return [trained_fusion(case["lexical"], semantic, policy)
            for case, semantic in zip(cases, ranked, strict=True)]


def tune_fusion(cases, semantic):
    best = None
    for weight, lexical_floor, semantic_floor in product((0.5, 1.0, 2.0, 4.0), (0.0, 1.0, 2.5),
                                                         (-1.0, 0.15, 0.3, 0.45, 0.6)):
        policy = dict(lexical_weight=weight, lexical_floor=lexical_floor, semantic_floor=semantic_floor)
        measured = score_rankings(cases, hybrid_rankings(cases, semantic, policy))
        false_lead = measured["missing_with_candidate"] / max(1, measured["missing"])
        key = (measured["mrr"] - 0.2 * false_lead, measured["first_hits"], measured["top3_hits"])
        if best is None or key > best[0]:
            best = key, policy
    return best[1]


def fit(model, vocabulary, pairs, validation, args, device):
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    rng = random.Random(args.seed)
    best, history = None, []
    for epoch in range(1, args.epochs + 1):
        model.train()
        rng.shuffle(pairs)
        train_loss = samples = 0
        for batch in pair_batches(pairs, vocabulary, args.batch_size, device):
            optimizer.zero_grad(set_to_none=True)
            loss = contrastive_loss(model(*batch))
            if not torch.isfinite(loss):
                raise ValueError("Training produced nonfinite loss.")
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * batch[0].shape[0]
            samples += batch[0].shape[0]
        if not samples:
            raise ValueError("No usable training pairs.")
        model.eval()
        ranked = rankings(model, vocabulary, validation)
        measured = score_rankings(validation, ranked)
        loss, loss_cases = validation_loss(validation, ranked)
        history.append({
            "epoch": epoch, "train_loss": train_loss / samples, "train_pairs": samples,
            "validation_loss": loss, "validation_loss_cases": loss_cases,
            **{key: measured[key] for key in ("recall_at_1", "recall_at_3", "mrr")},
        })
        key = (measured["mrr"], measured["first_hits"], measured["top3_hits"], -loss)
        if best is None or key > best[0]:
            best = key, epoch, {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        if epoch - best[1] >= args.patience:
            break
    model.load_state_dict(best[2])
    return history, best[1]


def compare(cases, initial, trained, vocabulary, policy):
    initial_ranks = rankings(initial, vocabulary, cases)
    trained_ranks = rankings(trained, vocabulary, cases)
    return {
        "bm25": score_rankings(cases, [case["lexical"] for case in cases]),
        "untrained": score_rankings(cases, initial_ranks),
        "trained": score_rankings(cases, trained_ranks),
        "hybrid": score_rankings(cases, hybrid_rankings(cases, trained_ranks, policy)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("source_manifest", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=0.01)
    args = parser.parse_args()
    if min(args.epochs, args.patience, args.batch_size) < 1 or not 0 < args.learning_rate < 1:
        parser.error("Use positive epoch, patience, batch size and learning rate values.")
    if args.output.exists():
        parser.error("Choose a new output directory.")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    device = "cuda" if args.device == "auto" and torch.cuda.is_available() else args.device
    if device == "auto":
        device = "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable. Use --device auto or cpu.")
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(args.seed)
    rows = validate(load_jsonl(args.dataset))
    sources = {source["group"]: source for source in json.loads(args.source_manifest.read_text(encoding="utf-8"))}
    vocabulary = Vocabulary.fit(rows)
    pairs = contrastive_pairs(rows)
    validation = cases_for_split(rows, sources, "validation")
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    model = DualEncoder(len(vocabulary.terms)).to(device)
    initial = deepcopy(model).eval()
    start = perf_counter()
    history, best_epoch = fit(model, vocabulary, pairs, validation, args, device)
    seconds = perf_counter() - start
    memory = {"process_peak_working_set_bytes": peak_process_bytes()}
    if device == "cuda":
        memory["cuda_peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
        memory["cuda_peak_reserved_bytes"] = torch.cuda.max_memory_reserved()
    args.output.mkdir(parents=True, exist_ok=False)
    weights = args.output / "best_model.pt"
    save_checkpoint(weights, model, vocabulary)
    trained, saved_vocabulary = load_checkpoint(weights, device)
    assert saved_vocabulary == vocabulary
    policy = tune_fusion(validation, rankings(trained, vocabulary, validation))
    (args.output / "hybrid.json").write_text(json.dumps({
        "format": "trained_hybrid_v1", "checkpoint": weights.name, "fusion": policy,
    }, indent=2) + "\n", encoding="utf-8")
    test = cases_for_split(rows, sources, "test")
    report = {
        "dataset_sha256": sha256(args.dataset.read_bytes()).hexdigest(), "torch": torch.__version__,
        "device": device, "seed": args.seed, "batch_size": args.batch_size, "learning_rate": args.learning_rate,
        "epochs_requested": args.epochs, "patience": args.patience,
        "train_pairs": len(pairs), "vocabulary_size": len(vocabulary.terms),
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "best_epoch": best_epoch, "epochs_ran": len(history), "training_seconds": seconds,
        "memory": memory, "history": history, "fusion": policy,
        "validation": compare(validation, initial, trained, vocabulary, policy),
        "test": compare(test, initial, trained, vocabulary, policy),
    }
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(device, "epochs", len(history), "selected", best_epoch, "seconds", round(seconds, 3))
    for split in ("validation", "test"):
        for ranker, measured in report[split].items():
            print(split, ranker, {key: measured[key] for key in
                  ("recall_at_1", "recall_at_3", "mrr", "missing_with_candidate", "missing")})


if __name__ == "__main__":
    main()
