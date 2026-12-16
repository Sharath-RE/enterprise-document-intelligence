from io import BytesIO

from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject


def make_pdf(*pages, password=None):
    writer = PdfWriter()
    for text in pages:
        page = writer.add_blank_page(width=612, height=792)
        if text is None:
            continue
        font = DictionaryObject({
            NameObject("/Type"): NameObject("/Font"),
            NameObject("/Subtype"): NameObject("/Type1"),
            NameObject("/BaseFont"): NameObject("/Helvetica"),
        })
        page[NameObject("/Resources")] = DictionaryObject({
            NameObject("/Font"): DictionaryObject({NameObject("/F1"): font}),
        })
        stream = DecodedStreamObject()
        commands = ["BT /F1 12 Tf 48 740 Td 14 TL"]
        for line in text.splitlines():
            escaped = line.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
            commands.append(f"({escaped}) Tj T*")
        stream.set_data((" ".join(commands) + " ET").encode("ascii"))
        page[NameObject("/Contents")] = stream
    if password is not None:
        writer.encrypt(password)
    buffer = BytesIO()
    writer.write(buffer)
    return buffer.getvalue()



def make_image_pdf():
    from pypdf.generic import NumberObject

    writer = PdfWriter()
    page = writer.add_blank_page(612, 792)
    image = DecodedStreamObject()
    image.set_data(b"\x00")
    image.update({
        NameObject("/Type"): NameObject("/XObject"),
        NameObject("/Subtype"): NameObject("/Image"),
        NameObject("/Width"): NumberObject(1),
        NameObject("/Height"): NumberObject(1),
        NameObject("/ColorSpace"): NameObject("/DeviceGray"),
        NameObject("/BitsPerComponent"): NumberObject(8),
    })
    page[NameObject("/Resources")] = DictionaryObject({
        NameObject("/XObject"): DictionaryObject({NameObject("/Im1"): image}),
    })
    stream = DecodedStreamObject()
    stream.set_data(b"q 100 0 0 100 40 40 cm /Im1 Do Q")
    page[NameObject("/Contents")] = stream
    buffer = BytesIO()
    writer.write(buffer)
    return buffer.getvalue()


def make_positioned_pdf(lines):
    """Build a second page from explicitly positioned cell text."""
    from pypdf import PdfReader

    writer = PdfWriter()
    writer.append(PdfReader(BytesIO(make_pdf(None, "Font template."))))
    page = writer.pages[1]
    stream = DecodedStreamObject()
    commands = ["BT /F1 11 Tf"]
    for index, row in enumerate(lines):
        y = 748 - 17 * index
        for x, text in row:
            escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
            commands.append(f"1 0 0 1 {x} {y} Tm ({escaped}) Tj")
    stream.set_data((" ".join(commands) + " ET").encode("ascii"))
    page[NameObject("/Contents")] = stream
    buffer = BytesIO()
    writer.write(buffer)
    return buffer.getvalue()

