"""Optional raster OCR previews for pages without embedded readable text."""
from threading import Lock

import pypdfium2 as pdfium

from training.ocr_pilot import load_ocr, recognize


PDFIUM_LOCK = Lock()


class ScanPreview:
    def __init__(self, checkpoint):
        self.model = load_ocr(checkpoint)

    def read(self, original, physical_page):
        try:
            # PDFium requires callers to serialize native calls.
            with PDFIUM_LOCK, pdfium.PdfDocument(original) as document:
                page = document[physical_page - 1]
                try:
                    longest = max(page.get_size())
                    if longest <= 0:
                        raise ValueError("Invalid page dimensions.")
                    bitmap = page.render(scale=min(2.0, 1600 / longest))
                    try:
                        rendered = bitmap.to_pil().convert("L")
                    finally:
                        bitmap.close()
                finally:
                    page.close()
        except (pdfium.PdfiumError, ValueError, OSError):
            return {"status": "render_failed", "text": "", "confidence": None}
        text, confidence = recognize(self.model, rendered)
        return {"status": "unreliable" if not text or confidence < 0.8 else "unverified",
                "text": text, "confidence": round(confidence, 3)}
