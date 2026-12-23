"""Generate locally or score frozen questions from unseen document passages."""
import argparse
import json
from pathlib import Path

import torch

from training.dataset import load_jsonl
from training.language_model import ABSTAIN, generate, load_language_model
from training.prepare_language_corpus import validate_rows


def normalized(text):
    return " ".join(text.casefold().split()).rstrip(".")


def assess(model, tokenizer, cases, max_new):
    rows = []
    for case in cases:
        reply = generate(model, tokenizer, case["passage"], case["question"], max_new)
        clean = normalized(reply)
        abstained = clean == normalized(ABSTAIN)
        expected = normalized(case["answer"])
        rows.append({
            **case, "generated": reply, "abstained": abstained,
            "exact_answer": case["supported"] and clean == expected,
            "verbatim_in_passage": bool(clean) and not abstained
            and clean in normalized(case["passage"]),
        })
    answered = [row for row in rows if not row["abstained"] and row["generated"]]
    return {
        "counts": {
            "cases": len(rows), "answerable": sum(row["supported"] for row in rows),
            "exact_answers": sum(row["exact_answer"] for row in rows),
            "answerable_abstentions": sum(row["supported"] and row["abstained"] for row in rows),
            "missing": sum(not row["supported"] for row in rows),
            "correct_abstentions": sum(not row["supported"] and row["abstained"] for row in rows),
            "nonabstaining_outputs": len(answered),
            "nonabstaining_verbatim_in_passage": sum(row["verbatim_in_passage"] for row in answered),
            "empty_outputs": sum(not row["generated"] for row in rows),
        },
        "cases": rows,
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("checkpoint", type=Path)
    cli.add_argument("--passage")
    cli.add_argument("--question")
    cli.add_argument("--cases", type=Path)
    cli.add_argument("--output", type=Path)
    cli.add_argument("--max-new", type=int, default=72)
    args = cli.parse_args()
    if args.max_new < 1:
        cli.error("--max-new must be positive.")
    if args.cases:
        if not args.output or args.passage or args.question or args.output.exists():
            cli.error("Use --cases with a new --output path.")
    elif not args.passage or not args.question or args.output:
        cli.error("Supply a passage and question, or use --cases.")
    torch.set_num_threads(3)
    model, tokenizer = load_language_model(args.checkpoint)
    if args.cases:
        cases = [row for row in load_jsonl(args.cases) if row["split"] == "test"]
        if not cases:
            cli.error("The evaluation needs at least one test case.")
        validate_rows(cases)
        report = assess(model, tokenizer, cases, args.max_new)
        with args.output.open("x", encoding="utf-8") as output:
            json.dump(report, output, indent=2, ensure_ascii=False)
            output.write("\n")
        print(report["counts"])
    else:
        print(generate(model, tokenizer, args.passage, args.question, args.max_new))


if __name__ == "__main__":
    main()
