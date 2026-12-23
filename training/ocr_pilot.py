"""Small uppercase-print OCR experiment trained from randomly initialized weights."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import random
import string
from time import perf_counter

from PIL import Image, ImageDraw, ImageFilter, ImageFont
import torch
from torch import nn
from torch.nn import functional as F


ALPHABET = string.ascii_uppercase + string.digits + ".,:-"
FONTS = {"train": ("arial.ttf", "calibri.ttf", "consola.ttf", "times.ttf", "verdana.ttf"),
         "validation": ("georgia.ttf",), "test": ("trebuc.ttf", "cour.ttf")}


def render(text, font_file, rng):
    font = ImageFont.truetype(str(font_file), rng.randint(18, 34))
    left, top, _, bottom = font.getbbox(text)
    advances = [max(1, round(font.getlength(char))) + rng.randint(0, 2) for char in text]
    image = Image.new("L", (sum(advances) + 12, bottom - top + 14), rng.randint(220, 255))
    draw = ImageDraw.Draw(image)
    x = 6
    for char, advance in zip(text, advances):
        draw.text((x - left, 7 - top), char, font=font, fill=rng.randint(0, 80))
        x += advance
    if rng.random() < 0.75:
        image = image.filter(ImageFilter.GaussianBlur(rng.uniform(0, 0.95)))
    if rng.random() < 0.45:
        pixels = bytes(min(255, max(0, value + rng.randint(-18, 18))) for value in image.tobytes())
        image = Image.frombytes("L", image.size, pixels)
    return image


def glyph(image):
    crop = image.point(lambda value: 255 if value < 170 else 0).getbbox()
    canvas = Image.new("L", (24, 24), 255)
    if crop:
        image = image.crop(crop)
        image.thumbnail((20, 20), Image.Resampling.LANCZOS)
        canvas.paste(image, ((24 - image.width) // 2, (24 - image.height) // 2))
    return 1 - torch.frombuffer(bytearray(canvas.tobytes()), dtype=torch.uint8).reshape(1, 24, 24).float() / 255


class GlyphReader(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 24, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Flatten(), nn.Linear(24 * 6 * 6, len(ALPHABET)),
        )

    def forward(self, images):
        return self.layers(images)


def runs(bits):
    start = None
    for index, bit in enumerate([*bits, False]):
        if bit and start is None:
            start = index
        elif not bit and start is not None:
            yield start, index
            start = None


@torch.inference_mode()
def recognize(model, image):
    image = image.convert("L")
    ink = image.point(lambda value: 255 if value < 170 else 0)
    # Find printed lines and vertical gaps between glyphs. Preserve spaces based on gap size.
    data = torch.frombuffer(bytearray(ink.tobytes()), dtype=torch.uint8).reshape(image.height, image.width)
    predictions, confidences = [], []
    device = next(model.parameters()).device
    for top, bottom in list(runs(data.any(dim=1).tolist()))[:32]:
        boxes = list(runs(data[top:bottom].any(dim=0).tolist()))[:150]
        if not boxes:
            continue
        tensors = torch.stack([glyph(image.crop((left, top, right, bottom))) for left, right in boxes])
        scores, ids = model(tensors.to(device)).softmax(dim=1).max(dim=1)
        previous = boxes[0][0]
        line = []
        for (left, right), index, confidence in zip(boxes, ids.tolist(), scores.tolist(), strict=True):
            if line and left - previous > max(3, (bottom - top) * 0.30):
                line.append(" ")
            line.append(ALPHABET[index])
            previous = right
            confidences.append(confidence)
        predictions.append("".join(line))
    return "\n".join(predictions), sum(confidences) / len(confidences) if confidences else 0.0


def distance(left, right):
    previous = list(range(len(right) + 1))
    for index, a in enumerate(left, 1):
        current = [index]
        for column, b in enumerate(right, 1):
            current.append(min(current[-1] + 1, previous[column] + 1, previous[column - 1] + (a != b)))
        previous = current
    return previous[-1]


def samples(font_dir, split, count):
    rng = random.Random({"validation": 2701, "test": 9817}[split])
    for _ in range(count):
        section = rng.choice(("ROOM", "FLOOR", "BAY", "ZONE", "PAGE", "LEVEL"))
        measurement = rng.choice(("WIDTH", "HEIGHT", "TOTAL", "DEPTH", "COUNT"))
        text = f"{section} {rng.randint(1, 99)} {measurement}: {rng.randint(100, 999)}."
        font = font_dir / rng.choice(FONTS[split])
        yield text, render(text, font, rng)


def measure(model, items):
    chars = words = char_errors = word_errors = 0
    cases = []
    for expected, image in items:
        decoded, confidence = recognize(model, image)
        chars += len(expected)
        words += len(expected.split())
        char_errors += distance(expected, decoded)
        word_errors += distance(expected.split(), decoded.split())
        cases.append({"expected": expected, "decoded": decoded, "confidence": confidence})
    return {"samples": len(cases), "characters": chars, "words": words,
            "character_errors": char_errors, "word_errors": word_errors,
            "cer": char_errors / chars, "wer": word_errors / words, "cases": cases}


def load_ocr(checkpoint):
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if state.get("format") != "glyph_ocr_v1" or state.get("alphabet") != ALPHABET:
        raise ValueError("Unsupported OCR checkpoint.")
    model = GlyphReader()
    model.load_state_dict(state["model"])
    return model.eval()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fonts", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--epochs", type=int, default=8)
    args = parser.parse_args()
    if args.output.exists() or args.epochs < 1:
        parser.error("Choose a new output and positive epoch count.")
    torch.manual_seed(42)
    torch.set_num_threads(3)
    rng = random.Random(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = GlyphReader().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002)
    fonts = {name: sha256((args.fonts / name).read_bytes()).hexdigest()
             for split in FONTS.values() for name in split}
    images, targets = [], []
    for label, character in enumerate(ALPHABET):
        for _ in range(140):
            images.append(glyph(render(character, args.fonts / rng.choice(FONTS["train"]), rng)))
            targets.append(label)
    images, targets = torch.stack(images), torch.tensor(targets)
    validation = list(samples(args.fonts, "validation", 60))
    start = perf_counter()
    history, best = [], None
    for epoch in range(1, args.epochs + 1):
        loss_total = 0
        model.train()
        for batch in torch.randperm(len(images)).split(64):
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(images[batch].to(device)), targets[batch].to(device))
            loss.backward()
            optimizer.step()
            loss_total += loss.item() * len(batch)
        result = measure(model.eval(), validation)
        history.append({"epoch": epoch, "loss": loss_total / len(images), "validation_cer": result["cer"]})
        if best is None or result["cer"] < best[0]:
            best = result["cer"], epoch, {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
        print(history[-1], flush=True)
    seconds = perf_counter() - start
    args.output.mkdir(parents=True)
    checkpoint = args.output / "best.pt"
    torch.save({"format": "glyph_ocr_v1", "alphabet": ALPHABET, "model": best[2]}, checkpoint)
    test = measure(load_ocr(checkpoint), samples(args.fonts, "test", 120))
    report = {"device": device, "seed": 42, "parameters": sum(p.numel() for p in model.parameters()),
              "train_glyphs": len(images), "font_splits": FONTS, "font_sha256": fonts,
              "history": history, "best_epoch": best[1], "training_seconds": seconds, "test": test}
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print({key: test[key] for key in ("samples", "cer", "wer")})


if __name__ == "__main__":
    main()
