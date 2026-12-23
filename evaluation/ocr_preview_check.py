"""Verify signed-in OCR preview and physical page isolation on a mixed PDF."""
import argparse
from io import BytesIO
import json
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from urllib.error import HTTPError
from unittest.mock import patch

import pypdfium2 as pdfium
from pypdf import PdfWriter
import torch

from backend.app.server import configured_app
from backend.app.store import DocumentStore
from evaluation.representative import reviewer
from training.ocr_pilot import render


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--fonts", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output directory.")
    torch.set_num_threads(3)
    args.output.mkdir(parents=True)
    expected = "ROOM 14 WIDTH: 315."
    line = render(expected, args.fonts / "cour.ttf", Random(81))
    scanned = BytesIO()
    line.save(scanned, format="PDF", resolution=144)
    scanned.seek(0)
    writer = PdfWriter()
    writer.add_blank_page(width=180, height=100)
    writer.append(scanned)
    fixture = args.output / "mixed.pdf"
    writer.write(fixture)
    original = fixture.read_bytes()
    with pdfium.PdfDocument(original) as document:
        page = document[1]
        bitmap = page.render(scale=2)
        bitmap.to_pil().save(args.output / "physical-page-2.png")
        bitmap.close()
        page.close()

    with TemporaryDirectory() as temp:
        database = Path(temp) / "review.sqlite3"
        env = {"REVIEWER_OCR_CHECKPOINT": str(args.checkpoint),
               "REVIEWER_SEMANTIC_CHECKPOINT": "", "REVIEWER_TRAINED_RETRIEVER": ""}
        with patch.dict("os.environ", env):
            app = configured_app(database)
        with reviewer(database, app=app) as http:
            doc = http("/api/documents", original, "application/pdf", fixture.name)
            route = "/api/documents/" + doc["id"]
            expanded = http(route)
            page = http(route + "/pages/2")
            blank = http(route + "/pages/1")
            assert expanded["ocr_preview"] and page["number"] == 2 and page["text"] == ""
            assert page["ocr"]["status"] in {"unverified", "unreliable"} and page["ocr"]["text"]
            assert blank["ocr"]["status"] == "unreliable" and not blank["ocr"]["text"]
            reply = http(route + "/review", json.dumps({"task": "literal", "query": "ROOM"}).encode())
            assert reply["status"] == "insufficient_evidence" and not reply["citations"]
            other = DocumentStore(database).create_user("other")
            try:
                http(route + "/pages/2", token=other)
            except HTTPError as error:
                assert error.code == 404
            else:
                raise AssertionError("OCR preview crossed owners.")
    result = {"expected": expected, "physical_page": page["number"], "preview": page["ocr"],
              "blank_status": blank["ocr"]["status"], "indexed_as_evidence": False, "cross_owner_status": 404}
    (args.output / "report.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(result)


if __name__ == "__main__":
    main()
