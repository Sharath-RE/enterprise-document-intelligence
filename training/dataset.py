import argparse
import json
import re
from pathlib import Path
from urllib.parse import urlsplit


SPLITS = {"train", "validation", "test"}
TASKS = {"question", "definition", "sentence", "summary", "findings", "resume"}
STATUSES = {"supported", "insufficient_evidence"}
TEXT_FIELDS = (
    "id", "split", "document_group", "document_id", "source", "license",
    "task", "instruction", "status",
)


def normalized(text):
    return " ".join(text.casefold().split())


def load_jsonl(path):
    rows = []
    for number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as error:
            raise ValueError(f"Line {number}: invalid JSON") from error
        if not isinstance(row, dict):
            raise ValueError(f"Line {number}: expected an object")
        rows.append(row)
    return rows


def string(value):
    return isinstance(value, str) and bool(value.strip())


def citation_tuple(citation):
    if not isinstance(citation, dict):
        raise ValueError("Citation must be an object.")
    page, excerpt, document_id = (citation.get(key) for key in ("page", "excerpt", "document_id"))
    if type(page) is not int or page < 1 or not string(excerpt) or not string(document_id):
        raise ValueError("Citation needs a document ID, one-based page and excerpt.")
    return document_id, page, normalized(excerpt)


def validate_grounded(row, instruction_keys, paraphrases):
    label = row["id"]
    provenance, interpretation = row.get("provenance"), row.get("interpretation")
    if not isinstance(provenance, dict) or not isinstance(interpretation, dict):
        raise ValueError(f"{label}: provenance and interpretation are required together.")
    if (not all(string(provenance.get(key)) for key in ("sha256", "credit", "reuse_url"))
            or not re.fullmatch(r"[a-f0-9]{64}", provenance["sha256"])
            or provenance["sha256"] != row["document_id"]
            or not all(urlsplit(url).scheme == "https" and urlsplit(url).netloc
                       for url in (row["source"], provenance["reuse_url"]))):
        raise ValueError(f"{label}: invalid source provenance.")
    if (not all(string(interpretation.get(key)) for key in ("intent", "subject", "attribute"))
            or not isinstance(interpretation.get("qualifiers"), dict)
            or not all(string(k) and string(v) for k, v in interpretation["qualifiers"].items())):
        raise ValueError(f"{label}: invalid question interpretation.")
    key = row["document_id"], " ".join(re.findall(r"\w+", row["instruction"].casefold()))
    if key in instruction_keys:
        raise ValueError(f"{label}: duplicate question for the same document.")
    instruction_keys.add(key)
    group, answer, distractors = (row.get(key) for key in ("paraphrase_group", "answer", "distractors"))
    if not string(group) or not isinstance(answer, str) or not isinstance(distractors, list):
        raise ValueError(f"{label}: invalid generation or retrieval labels.")
    gold = {citation_tuple(cite) for cite in row["citations"]}
    negative = set()
    for cite in distractors:
        doc, page, excerpt = citation_tuple(cite)
        if (doc != row["document_id"] or page > len(row["pages"])
                or excerpt not in normalized(row["pages"][page - 1])
                or any(p == page and (excerpt in text or text in excerpt) for _, p, text in gold)):
            raise ValueError(f"{label}: distractor is invalid or overlaps the gold excerpt.")
        negative.add((doc, page, excerpt))
    if len(gold) != len(row["citations"]) or len(negative) != len(distractors):
        raise ValueError(f"{label}: duplicate evidence label.")
    if row["status"] == "supported":
        if not all(normalized(phrase) in normalized(answer)
                   and any(normalized(phrase) in text for _, _, text in gold)
                   for phrase in row["expected_phrases"]):
            raise ValueError(f"{label}: expected answer phrases need matching citation support.")
    elif answer or gold or row["expected_phrases"]:
        raise ValueError(f"{label}: abstention must have an empty answer and no gold citations.")
    target = (row["document_id"], row["split"], row["status"], answer, gold, interpretation)
    if paraphrases.setdefault(group, target) != target:
        raise ValueError(f"{label}: paraphrase labels disagree or leak across splits.")


def validate(rows):
    splits = {}
    sources_by_id = {}
    ids = set()
    instruction_keys = set()
    paraphrases = {}
    if not rows:
        raise ValueError("There are no records.")
    for row in rows:
        label = row.get("id", "(unknown)")
        if not all(string(row.get(field)) for field in TEXT_FIELDS):
            raise ValueError(f"{label}: required string field missing.")
        if label in ids:
            raise ValueError(f"{label}: duplicate ID.")
        ids.add(label)
        if row["split"] not in SPLITS or row["task"] not in TASKS or row["status"] not in STATUSES:
            raise ValueError(f"{label}: invalid split, task or status.")
        pages = row.get("pages")
        if not isinstance(pages, list) or not pages or not all(isinstance(page, str) for page in pages):
            raise ValueError(f"{label}: pages must be an ordered, nonempty list of strings.")
        provenance = (row["document_group"], row["source"], row["license"], tuple(pages), row.get("provenance"))
        if sources_by_id.setdefault(row["document_id"], provenance) != provenance:
            raise ValueError(f"{label}: document ID refers to inconsistent source records.")
        for key in (
            ("group", row["document_group"]), ("document", row["document_id"]),
            ("content", normalized(" ".join(pages))),
        ):
            if splits.setdefault(key, row["split"]) != row["split"]:
                raise ValueError(f"{label}: {key[0]} leaks across splits.")

        phrases, citations = row.get("expected_phrases"), row.get("citations")
        if not isinstance(phrases, list) or not all(string(phrase) for phrase in phrases):
            raise ValueError(f"{label}: expected_phrases must be a list of strings.")
        if not isinstance(citations, list):
            raise ValueError(f"{label}: citations must be a list.")
        if row["status"] == "supported" and not (phrases and citations):
            raise ValueError(f"{label}: supported answers require phrases and citations.")
        for citation in citations:
            document_id, number, excerpt = citation_tuple(citation)
            if document_id != row["document_id"] or number > len(pages):
                raise ValueError(f"{label}: citation points outside its document.")
            if excerpt not in normalized(pages[number - 1]):
                raise ValueError(f"{label}: citation excerpt not found on page.")
        if any(key in row for key in ("provenance", "interpretation", "distractors", "paraphrase_group")):
            validate_grounded(row, instruction_keys, paraphrases)
    return rows


def score(rows, predictions):
    held_out = {row["id"]: row for row in rows if row["split"] == "test"}
    if not held_out:
        raise ValueError("There are no test records.")
    by_id = {}
    for prediction in predictions:
        label = prediction.get("id")
        if not string(label) or label not in held_out or label in by_id:
            raise ValueError("Predictions need unique IDs from the test split.")
        answer, citations = prediction.get("answer"), prediction.get("citations")
        status = prediction.get("status")
        if (not isinstance(status, str) or status not in STATUSES
                or not isinstance(answer, str) or not isinstance(citations, list)):
            raise ValueError(f"{label}: invalid prediction.")
        by_id[label] = status, normalized(answer), {citation_tuple(citation) for citation in citations}

    status_hits = phrase_hits = evidence_hits = 0
    for label, row in held_out.items():
        if label not in by_id:
            continue
        status, answer, returned = by_id[label]
        status_hits += status == row["status"]
        phrase_hits += bool(row["expected_phrases"]) and all(
            normalized(phrase) in answer for phrase in row["expected_phrases"]
        )
        pages = row["pages"]
        expected = {citation_tuple(citation) for citation in row["citations"]}
        if "interpretation" in row and row["status"] == "insufficient_evidence":
            evidence_hits += not returned and not answer
            continue
        evidence_hits += expected <= returned and all(
            doc == row["document_id"] and page <= len(pages) and excerpt in normalized(pages[page - 1])
            for doc, page, excerpt in returned
        )
    return {
        "test_cases": len(held_out),
        "predicted": len(by_id),
        "status_hits": status_hits,
        "phrase_cases": sum(bool(row["expected_phrases"]) for row in held_out.values()),
        "phrase_hits": phrase_hits,
        "evidence_hits": evidence_hits,
    }


def main():
    parser = argparse.ArgumentParser(description="Validate review data or score held-out predictions.")
    subparsers = parser.add_subparsers(dest="action", required=True)
    for action in ("validate", "score"):
        command = subparsers.add_parser(action)
        command.add_argument("dataset", type=Path)
        if action == "score":
            command.add_argument("predictions", type=Path)
    args = parser.parse_args()
    try:
        rows = validate(load_jsonl(args.dataset))
        result = (
            score(rows, load_jsonl(args.predictions)) if args.action == "score"
            else {split: sum(row["split"] == split for row in rows) for split in sorted(SPLITS)}
        )
    except (ValueError, OSError) as error:
        parser.exit(1, f"{error}\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

