"""Build grounded rows from locally reviewed labels and pinned public PDFs."""
import argparse
import json
from hashlib import sha256
from pathlib import Path

from backend.app.ingestion.pdf_reader import read_pdf_pages
from training.dataset import validate


def prepare(documents):
    rows = []
    for document in documents:
        pdf = Path(document["path"])
        provenance = document["provenance"]
        digest = sha256(pdf.read_bytes()).hexdigest()
        if digest != provenance["sha256"]:
            raise ValueError(f"Source revision differs for {document['group']}.")
        pages = [text for _, text in read_pdf_pages(pdf)]
        for label in document["labels"]:
            for index, question in enumerate(label["questions"], 1):
                group = f"{document['group']}-{label['id']}"
                rows.append({
                    "id": f"{group}-{index}", "paraphrase_group": group,
                    "document_group": document["group"], "document_id": digest,
                    "source": document["url"], "license": document["license"],
                    "provenance": provenance, "split": document["split"], "pages": pages,
                    "instruction": question, "task": "question",
                    "interpretation": label["interpretation"], "status": label["status"],
                    "answer": label["answer"], "expected_phrases": label["expected_phrases"],
                    "citations": [dict(item, document_id=digest) for item in label["citations"]],
                    "distractors": [dict(item, document_id=digest) for item in label["distractors"]],
                })
    return validate(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("labels", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    rows = prepare(json.loads(args.labels.read_text(encoding="utf-8")))
    with args.output.open("x", encoding="utf-8") as output:
        for row in rows:
            output.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"Validated and wrote {len(rows)} examples.")


if __name__ == "__main__":
    main()
