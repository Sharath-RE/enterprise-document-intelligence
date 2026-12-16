import argparse
import hashlib
import itertools
import json
import random
from pathlib import Path

from backend.app.search.bm25 import rank_passages
from backend.app.search.semantic import embedding, hybrid_matches, load_model, semantic_matches, tokens


FIXTURE = Path(__file__).with_name("retrieval_pilot.json")
SEED = 42
EPOCHS = 140
LEARNING_RATE = 0.8


def validate_fixture(data):
    groups = set()
    texts = set()
    case_ids = set()

    def unique(seen, value):
        if value in seen:
            raise ValueError(f"Repeated group, case ID, or text: {value}")
        seen.add(value)

    def text_key(text):
        return " ".join(text.casefold().split())

    for group, _, examples in data["train"]:
        unique(groups, group)
        for example in examples:
            unique(texts, text_key(example))
    for split in ("validation", "test"):
        targets = set()
        for group, _, passage in data[split]["passages"]:
            unique(groups, group)
            unique(texts, text_key(passage))
            targets.add(group)
        for case_id, query, expected in data[split]["cases"]:
            unique(case_ids, case_id)
            unique(texts, text_key(query))
            if expected is not None and expected not in targets:
                raise ValueError(f"{case_id} points outside its split.")


def fit(train):
    labels = sorted({label for _, label, _ in train})
    examples = [(tokens(text), labels.index(label))
                for _, label, texts in train for text in texts]
    rng = random.Random(SEED)
    weights = {word: [rng.uniform(-0.05, 0.05) for _ in labels]
               for word in sorted({word for words, _ in examples for word in words})}

    for _ in range(EPOCHS):
        rng.shuffle(examples)
        for words, target in examples:
            predicted, _ = embedding(weights, words)
            rate = LEARNING_RATE / len(words)
            for word in words:
                for index, probability in enumerate(predicted):
                    weights[word][index] += rate * (int(index == target) - probability)
    return {"format": 1, "labels": labels, "weights": weights, "seed": SEED, "epochs": EPOCHS}


def evaluate(split, ranker):
    groups = [group for group, _, _ in split["passages"]]
    chunks = [(index, text) for index, (_, _, text) in enumerate(split["passages"])]
    ranks, missing_leads, details = [], [], []
    for case, query, expected in split["cases"]:
        results = [groups[index] for _, index, _ in ranker(query, chunks)]
        rank = results.index(expected) + 1 if expected in results else 0
        if expected is None:
            missing_leads.append(bool(results))
        else:
            ranks.append(rank)
        details.append({"case": case, "query": query, "expected": expected,
                        "first": results[0] if results else None, "rank": rank or None})
    return {
        "answerable": len(ranks), "first_hits": ranks.count(1),
        "top3_hits": sum(0 < rank <= 3 for rank in ranks),
        "mrr": round(sum(1 / rank for rank in ranks if rank) / len(ranks), 6),
        "missing": len(missing_leads), "missing_with_candidate": sum(missing_leads),
        "cases": details,
    }


def objective(result):
    false_lead_rate = result["missing_with_candidate"] / result["missing"]
    return (result["mrr"] - 0.35 * false_lead_rate, result["first_hits"], -false_lead_rate)


def tune(model, validation):
    floors = (0.23, 0.28, 0.33, 0.40)
    coverages = (0.25, 0.4, 0.6)
    best = None
    for floor, coverage in itertools.product(floors, coverages):
        policy = {"floor": floor, "coverage": coverage}
        result = evaluate(validation, lambda query, chunks: semantic_matches(model, query, chunks, **policy))
        value = objective(result)
        if best is None or value > best[0]:
            best = value, policy
    model["semantic"] = best[1]
    best = None
    for floor, coverage, lexical_floor, lexical_weight in itertools.product(
        floors, coverages, (1.25, 2.5, 4.0), (0.5, 1.0, 2.0)
    ):
        model["hybrid"] = dict(floor=floor, coverage=coverage,
                               lexical_floor=lexical_floor, lexical_weight=lexical_weight)
        value = objective(evaluate(validation, lambda query, chunks: hybrid_matches(model, query, chunks)))
        if best is None or value > best[0]:
            best = value, model["hybrid"]
    model["hybrid"] = best[1]


def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/semantic_pilot.json"))
    parser.add_argument("--report", type=Path, default=Path("checkpoints/retrieval_report.json"))
    parser.add_argument("--evaluate-only", action="store_true")
    args = parser.parse_args()

    raw = FIXTURE.read_bytes()
    data = json.loads(raw)
    validate_fixture(data)
    fingerprint = hashlib.sha256(raw).hexdigest()
    if args.evaluate_only:
        model = load_model(args.checkpoint)
        if model["benchmark_sha256"] != fingerprint:
            parser.error("Checkpoint was tuned on a different benchmark fixture.")
    else:
        model = fit(data["train"])
        model["benchmark_sha256"] = fingerprint
        tune(model, data["validation"])
        save_json(args.checkpoint, model)
    rankers = {
        "bm25": rank_passages,
        "semantic": lambda query, chunks: semantic_matches(model, query, chunks, **model["semantic"]),
        "hybrid": lambda query, chunks: hybrid_matches(model, query, chunks),
    }
    report = {"benchmark_sha256": fingerprint}
    for split in ("validation", "test"):
        report[split] = {name: evaluate(data[split], ranker) for name, ranker in rankers.items()}
    save_json(args.report, report)
    for split in ("validation", "test"):
        for name, scores in report[split].items():
            print(split, name, {key: value for key, value in scores.items() if key != "cases"})


if __name__ == "__main__":
    main()

