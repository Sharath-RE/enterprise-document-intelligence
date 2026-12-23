"""Collect attributed agency articles and derive passage-level QA supervision."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from html.parser import HTMLParser
import json
from pathlib import Path
import re
from urllib.error import URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

from backend.app.text import sentences


class Article(HTMLParser):
    def __init__(self):
        super().__init__()
        self.main = False
        self.line = None
        self.paragraphs = []

    def handle_starttag(self, tag, attrs):
        if tag == "main":
            self.main = True
        if self.main and tag == "p":
            self.line = []

    def handle_data(self, data):
        if self.line is not None:
            self.line.append(data)

    def handle_endtag(self, tag):
        if tag == "main":
            self.main = False
        if tag == "p" and self.line is not None:
            self.paragraphs.append(" ".join("".join(self.line).split()))
            self.line = None


NUMBER = re.compile(
    r"(?<![\w.,])(?:(?:about|approximately|over|more than|less than|up to|at least) )?"
    r"\d+(?:,\d{3})*(?:\.\d+)?(?: (?:million|billion|trillion))?"
    r"(?: ?%| (?:percent|meters?|kilometers?|miles?|feet|years?|months?|days?|hours?|"
    r"minutes?|seconds?|degrees?|centimeters?|times|mph|kph|pounds?))\b|(?<!\w)\d+(?:\.\d+)?%",
    re.I,
)
PREDICATE = re.compile(r"^(.{5,52}?) (is|are|was|were) (.{14,105}?)[.!?]$")
LEAD = re.compile(r"^(?:this|that|these|those|it|they|there|image|credit|source)\b", re.I)


def collect(task, directory):
    series, url, license_info = task
    key = sha256(url.encode()).hexdigest()[:16]
    file = directory / f"{key}.html"
    if not file.exists():
        try:
            with urlopen(Request(url, headers={"User-Agent": "Educational local document QA pilot"}), timeout=25) as reply:
                if urlsplit(reply.url).hostname != urlsplit(url).hostname:
                    raise ValueError("redirect outside the licensed host")
                content = reply.read()
            file.write_bytes(content)
        except (OSError, URLError, ValueError) as error:
            return None, {"url": url, "reason": str(error)}
    content = file.read_bytes()
    html = content.decode("utf-8", errors="replace")
    if series["agency"] == "noaa":
        # NOS articles may have no main element. Exclude the video transcript and the site footer.
        start = re.search(r"<h1\b", html, re.I)
        if start:
            body = re.split(r'id="(?:transcript|footer-main)"', html[start.start():], maxsplit=1)[0]
            html = f"<main>{body}</main>"
    parser = Article()
    parser.feed(html)
    clean = list(dict.fromkeys(p for p in parser.paragraphs
                               if 65 <= len(p) <= 1400 and re.search(r"[.!?]", p)
                               and not re.search(r"copyright|image credit|video transcript|sign up|download|subscribe|photo:", p, re.I)))
    if not clean:
        return None, {"url": url, "reason": "No usable article paragraphs."}
    credit, license_name, terms = license_info
    return {"id": key, "document_group": series["group"], "split": series["split"],
            "url": url, "source_sha256": sha256(content).hexdigest(),
            "credit": credit, "license": license_name, "terms": terms,
            "snapshot": file.name, "paragraphs": clean}, None


def examples(document):
    facts = [(i, sentence) for i, paragraph in enumerate(document["paragraphs"], 1)
             for sentence in sentences(paragraph) if 28 <= len(sentence) <= 225 and sentence.endswith(".")]
    accepted = {}
    for index, sentence in facts:
        candidates = [(m.start(), m.end()) for m in NUMBER.finditer(sentence)]
        definition = PREDICATE.fullmatch(sentence)
        if definition and not LEAD.match(definition[1]) and "," not in definition[1]:
            candidates.append(definition.span(3))
        for start, end in candidates[:2]:
            answer = sentence[start:end]
            prompt = "Complete the statement: " + sentence[:start] + "___" + sentence[end:]
            if len(prompt) + len(sentence) + len(answer) > 330:
                continue
            key = " ".join(prompt.casefold().split())
            if key in accepted or answer.casefold() in (sentence[:start] + sentence[end:]).casefold():
                continue
            accepted[key] = (prompt, index, sentence, answer)
    for number, (question, section, passage, answer) in enumerate(list(accepted.values())[:24]):
        base = {key: document[key] for key in ("id", "document_group", "split")}
        base.update(question=question, kind="derived")
        yield {**base, "id": f"{document['id']}-{number}-pos", "document_id": document["id"],
               "paragraph": section, "passage": passage, "answer": answer, "supported": True}
        if number % 2 == 0:
            wrong = next(((index, text) for index, text in facts if index != section
                          and answer.casefold() not in text.casefold() and len(question) + len(text) < 310), None)
            if wrong:
                yield {**base, "id": f"{document['id']}-{number}-neg", "document_id": document["id"],
                       "paragraph": wrong[0], "passage": wrong[1], "answer": "", "supported": False}


def validate_rows(rows):
    groups, passages, documents, pairs = {}, {}, {}, set()
    for row in rows:
        group, split = row["document_group"], row["split"]
        if groups.setdefault(group, split) != split or documents.setdefault(row["document_id"], split) != split:
            raise ValueError("Document group or ID leaks across splits.")
        text = passage_key(row["passage"])
        if passages.setdefault(text, split) != split:
            raise ValueError("Duplicate passage leaks across splits.")
        pair = row["question"].casefold(), text
        if pair in pairs:
            raise ValueError("Duplicate question and passage pair.")
        pairs.add(pair)
        if row["supported"] != bool(row["answer"]) or (row["supported"] and row["answer"] not in row["passage"]):
            raise ValueError("A target disagrees with its source passage.")


def passage_key(text):
    return " ".join(re.findall(r"\w+", text.casefold()))


def distinct_rows(rows):
    priority = {"test": 0, "validation": 1, "train": 2}
    assigned, pairs = {}, set()
    for row in sorted(rows, key=lambda row: priority[row["split"]]):
        text = passage_key(row["passage"])
        pair = row["question"].casefold(), text
        if assigned.setdefault(text, row["split"]) == row["split"] and pair not in pairs:
            pairs.add(pair)
            yield row


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    source = json.loads(Path(__file__).with_name("language_sources.json").read_text())
    directory = args.output / "snapshots"
    directory.mkdir(parents=True, exist_ok=True)
    tasks = [(series, series["base"] + path, source["licenses"][series["agency"]])
             for series in source["series"] for path in series["paths"]]
    with ThreadPoolExecutor(max_workers=8) as pool:
        outcomes = list(pool.map(lambda task: collect(task, directory), tasks))
    documents = [record for record, _ in outcomes if record]
    candidates = [row for document in documents for row in examples(document)]
    rows = list(distinct_rows(candidates))
    validate_rows(rows)
    report = {split: {"documents": len({row["document_id"] for row in rows if row["split"] == split}),
                      "examples": sum(row["split"] == split for row in rows),
                      "groups": len({row["document_group"] for row in rows if row["split"] == split})}
              for split in ("train", "validation", "test")}
    if any(not counts["examples"] for counts in report.values()):
        raise ValueError("Every split needs at least one example.")
    for name, value in (("sources.json", documents), ("collection.json", {
        "splits": report, "duplicate_rows_removed": len(candidates) - len(rows),
        "excluded": [error for _, error in outcomes if error],
    })):
        with (args.output / name).open("x", encoding="utf-8") as stream:
            json.dump(value, stream, indent=2, ensure_ascii=False)
    with (args.output / "examples.jsonl").open("x", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(report)


if __name__ == "__main__":
    main()
