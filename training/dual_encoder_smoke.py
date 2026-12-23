"""Verify one randomly initialized batch and checkpoint without an optimizer."""
import argparse
import json
import math
from collections import Counter
from hashlib import sha256
from pathlib import Path

import torch

from training.dataset import load_jsonl, validate
from training.dual_encoder import (
    PASSAGE_LENGTH, QUESTION_LENGTH, DualEncoder, contrastive_loss,
    load_checkpoint, pair_batches, rank_passages, save_checkpoint,
)
from training.retrieval_pairs import contrastive_pairs
from training.tokenizer import Vocabulary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable in this PyTorch environment.")
    if args.output.exists():
        parser.error("Choose a new smoke output directory.")
    torch.set_num_threads(2)
    torch.manual_seed(42)
    rows = validate(load_jsonl(args.dataset))
    training = [row for row in rows if row["split"] == "train"]
    vocabulary = Vocabulary.fit(rows)
    assert vocabulary == Vocabulary.fit(training)
    pairs = contrastive_pairs(rows)
    assert pairs
    train_groups = {row["document_group"] for row in training}
    assert all(pair.split == "train" and pair.positive.group in train_groups
               and pair.negative.group in train_groups for pair in pairs)
    batches = iter(pair_batches(pairs, vocabulary, device=args.device))
    batch = next(batches)
    size = batch[0].shape[0]
    usable_pairs = size + sum(tensors[0].shape[0] for tensors in batches)
    assert [tuple(tensor.shape) for tensor in batch] == [
        (size, QUESTION_LENGTH), (size, PASSAGE_LENGTH), (size, PASSAGE_LENGTH)]

    if args.device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    model = DualEncoder(len(vocabulary.terms)).to(args.device)
    query = model.question_encoder(batch[0])
    passage = model.passage_encoder(batch[1])
    assert query.shape == passage.shape == (size, model.vector_width)
    torch.testing.assert_close(query.norm(dim=-1), torch.ones(size, device=args.device))
    torch.testing.assert_close(passage.norm(dim=-1), torch.ones(size, device=args.device))
    torch.testing.assert_close(model.question_encoder(torch.nn.functional.pad(batch[0], (0, 1))), query)
    empty = model.passage_encoder(torch.zeros_like(batch[1]))
    torch.testing.assert_close(empty, torch.zeros_like(passage))
    scores = model(*batch)
    assert scores.shape == (size, 2) and torch.isfinite(scores).all()
    loss = contrastive_loss(scores)
    assert torch.isfinite(loss) and loss.item() > 0
    tied = contrastive_loss(torch.zeros((1, 2), device=args.device))
    assert math.isclose(tied.item(), math.log(2), rel_tol=1e-6)
    loss.backward()
    assert all(parameter.grad is not None and torch.isfinite(parameter.grad).all()
               for parameter in model.parameters())

    args.output.mkdir(parents=True)
    vocab_file = args.output / "vocabulary.json"
    checkpoint = args.output / "initial_model.pt"
    vocabulary.save(vocab_file)
    assert Vocabulary.load(vocab_file) == vocabulary
    save_checkpoint(checkpoint, model, vocabulary)
    restored, embedded_vocab = load_checkpoint(checkpoint, "cpu")
    assert embedded_vocab == vocabulary
    with torch.inference_mode():
        torch.testing.assert_close(restored(*(tensor.cpu() for tensor in batch)), scores.detach().cpu())
    sample = pairs[0]
    ranked = rank_passages(restored, vocabulary, sample.question,
                           [(sample.positive.page, sample.positive.text), (sample.negative.page, sample.negative.text)])
    assert len(ranked) == 2 and ranked[0][0] >= ranked[1][0]
    report = {
        "device": args.device, "torch": torch.__version__, "seed": 42,
        "train_rows": len(training), "train_groups": len(train_groups),
        "dataset_sha256": sha256(args.dataset.read_bytes()).hexdigest(),
        "vocabulary_size": len(vocabulary.terms),
        "train_pairs": dict(Counter(pair.negative_kind for pair in pairs)),
        "usable_train_pairs": usable_pairs,
        "batch_shapes": [list(tensor.shape) for tensor in batch],
        "embedding_shape": list(query.shape), "score_shape": list(scores.shape),
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "loss": loss.item(), "optimizer_steps": 0,
        "cpu_checkpoint_roundtrip": True, "ranker_contract": True,
    }
    if args.device == "cuda":
        report["gpu"] = torch.cuda.get_device_name()
        report["cuda_peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
