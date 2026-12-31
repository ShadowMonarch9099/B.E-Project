import io
from pathlib import Path

import pymupdf
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.ingest.normalize import to_ascii_digits
from app.main import app
from app.ocr import engine_status, run_ocr

# Bundled (OFL licence) so the test pages render the same on Windows, macOS and Linux.
FONT_DIR = str(Path(__file__).parent / "fixtures" / "fonts")
FONT_FILE = "Lohit-Devanagari.ttf"

pytestmark = pytest.mark.skipif(not engine_status()["available"],
                                reason="Tesseract with eng/hin/mar is not installed")

HTML = """<div style='font-family: Lohit; font-size: 13pt; line-height: 1.5'>
<p><b>Government of Maharashtra</b><br>Revenue and Forest Department</p>
<p>Survey number 142 is acquired for the district road project.</p>
<p>महाराष्ट्र शासन महसूल व वन विभाग. सर्वे क्रमांक १४२ जिल्हा रस्ता प्रकल्पासाठी संपादित करण्यात येत आहे.</p>
</div>"""


def scan_image(dpi: int = 200) -> Image.Image:
    """Render a trilingual page and rasterise it, like a scanner would."""
    doc = pymupdf.open()
    page = doc.new_page()
    css = f"@font-face {{font-family: Lohit; src: url({FONT_FILE});}}"
    page.insert_htmlbox(pymupdf.Rect(60, 60, 540, 780), HTML, css=css, archive=pymupdf.Archive(FONT_DIR))
    pix = page.get_pixmap(dpi=dpi)
    return Image.open(io.BytesIO(pix.tobytes("png"))).convert("L")


def png_bytes(image: Image.Image) -> bytes:
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return buf.getvalue()


def scanned_pdf(with_text_page: bool = False) -> bytes:
    doc = pymupdf.open()
    if with_text_page:
        doc.new_page().insert_textbox(pymupdf.Rect(50, 50, 550, 800), "Native text page. " * 20)
    page = doc.new_page()
    page.insert_image(page.rect, stream=png_bytes(scan_image()))
    return doc.tobytes()


def test_scanned_pdf_is_read_in_all_three_languages():
    r = run_ocr(scanned_pdf(), "pdf")
    page = r["pages"][0]
    assert r["summary"]["pages_ocr"] == 1
    assert page["source"] == "ocr"
    assert "Government of Maharashtra" in page["text"]
    assert "142" in page["text"]
    assert "महाराष्ट्र" in page["text"] and "१४२" in page["text"]
    assert page["confidence"] > 60 and page["check_page"] is False
    word = page["words"][0]
    assert set(word) == {"text", "conf", "bbox"} and len(word["bbox"]) == 4


def test_mixed_pdf_ocrs_only_pages_without_text():
    r = run_ocr(scanned_pdf(with_text_page=True), "pdf")
    assert [p["source"] for p in r["pages"]] == ["text_layer", "ocr"]
    assert r["summary"]["pages_ocr"] == 1


def test_image_ocr():
    r = run_ocr(png_bytes(scan_image()), "png")
    assert "Revenue and Forest Department" in r["pages"][0]["text"]


def test_blank_page_is_not_flagged():
    r = run_ocr(png_bytes(Image.new("L", (1200, 1600), 255)), "png")
    page = r["pages"][0]
    assert page["text"] == "" and page["confidence"] is None and page["check_page"] is False


def test_unreadable_page_with_ink_is_flagged():
    noise = Image.effect_noise((900, 1200), 120).point(lambda v: 0 if v < 110 else 255)
    r = run_ocr(png_bytes(noise), "png")
    page = r["pages"][0]
    assert page["check_page"] is True
    assert page["check_reason"] in {"no_text", "low_confidence"}
    assert r["summary"]["check_pages"] == [1]


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_ocr_endpoint(client):
    res = client.post("/api/ocr", files={"file": ("scan.pdf", scanned_pdf(), "application/pdf")})
    assert res.status_code == 200
    body = res.json()
    assert body["engine"]["name"] == "Tesseract"
    assert "Government" in body["pages"][0]["text"]


def test_ocr_endpoint_rejects_non_scannable_files(client):
    res = client.post("/api/ocr", files={"file": ("notes.md", b"# Title\n\nSome text.\n", "text/markdown")})
    assert res.status_code == 422


def test_health_reports_ocr(client):
    assert client.get("/api/health").json()["ocr"]["available"] is True


def test_a_box_on_a_turned_page_goes_back_to_its_place():
    """Turning the page and turning the box back must land on the same pixels."""
    from PIL import Image

    from app.ocr import TURNS, _turn_back

    page = Image.new("L", (300, 200), 255)
    page.paste(0, (40, 20, 90, 35))
    for angle, turn in TURNS.items():
        turned = page.transpose(turn)
        x0, y0, x1, y1 = turned.point(lambda v: 255 - v).getbbox()
        assert _turn_back([x0, y0, x1, y1], angle, *page.size) == [40, 20, 90, 35], angle


@pytest.mark.skipif(not engine_status()["available"], reason="Tesseract with eng/hin/mar is not installed")
def test_a_page_scanned_sideways_is_read():
    import io

    import pymupdf
    from PIL import Image

    from app.ocr import ocr_image

    with pymupdf.open(stream=scanned_pdf(), filetype="pdf") as doc:
        image = Image.open(io.BytesIO(doc[0].get_pixmap(dpi=300).tobytes("png")))
    straight = ocr_image(image, 1)
    side = ocr_image(image.transpose(Image.Transpose.ROTATE_270), 1)
    assert straight.turned == 0 and "महाराष्ट्र" in straight.text
    assert "महाराष्ट्र" in side.text  # Tesseract turns a simple page itself; a dense one is turned by us


def test_cells_of_a_ruled_table_are_read():
    """Tesseract drops the cells of a table with ruling lines unless the lines are removed first."""
    cells = [("पीक", "अनुदान (रुपये)"), ("सोयाबीन", "3,850"), ("तूर", "4,600"), ("मूग", "5,150")]
    rows = "".join(f"<tr><td style='border:1px solid black;padding:6px 16px'>{a}</td>"
                   f"<td style='border:1px solid black;padding:6px 16px'>{b}</td></tr>" for a, b in cells)
    html = ("<div style='font-family: Lohit; font-size: 13pt'><p>अनुदानाची रक्कम खालीलप्रमाणे आहे.</p>"
            f"<table style='border-collapse:collapse'>{rows}</table>"
            "<p>अर्ज तालुका कृषी अधिकारी कार्यालय येथे सादर करावा.</p></div>")
    doc = pymupdf.open()
    page = doc.new_page()
    css = f"@font-face {{font-family: Lohit; src: url({FONT_FILE});}}"
    page.insert_htmlbox(pymupdf.Rect(60, 60, 540, 780), html, css=css, archive=pymupdf.Archive(FONT_DIR))
    image = Image.open(io.BytesIO(page.get_pixmap(dpi=300).tobytes("png"))).convert("L").rotate(0.6, fillcolor=250)
    text = run_ocr(png_bytes(image), "png")["pages"][0]["text"]
    for amount in ("3,850", "4,600", "5,150"):
        assert amount in to_ascii_digits(text)  # the same digits in either script


def test_a_page_without_table_lines_is_left_alone():
    from app.ocr import without_rules

    assert without_rules(scan_image(300)) is None
