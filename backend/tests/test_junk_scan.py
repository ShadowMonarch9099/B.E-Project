"""A scan whose hidden text layer is junk from an earlier OCR run must be read with OCR again."""

import io

import pymupdf
from PIL import Image

from app.inspect_file import classify_page
from app.legacy_fonts import plausible_share

JUNK = "a4 fl*f# fl! ai4 $ifl $ *6 ++1,1 afl i+* i-i! #+ *!st 51 -4 S d q1=. ia21 4c ry? ***~ ^, sl c\" 4+e * ! i.n #11* $3"
GOOD = ("Written complaints of caste based discrimination by students and staff should be submitted to the Head of "
        "Department, who should resolve the grievance at that level and report the action taken in 2017.")


def _page(text: str, image: bool):
    doc = pymupdf.open()
    page = doc.new_page()
    if image:
        buf = io.BytesIO()
        Image.new("RGB", (60, 80), "white").save(buf, "PNG")
        page.insert_image(page.rect, stream=buf.getvalue(), keep_proportion=False)
    page.insert_textbox(pymupdf.Rect(40, 40, 550, 400), text, fontsize=10)
    return doc, page


def test_plausible_share_separates_junk_from_text():
    assert plausible_share(JUNK) < 0.5 < plausible_share(GOOD)
    assert plausible_share("राज्यातील गरीब व गरजू व्यक्तींसाठी राबविण्यात येणाऱ्या शिवभोजन योजना दर ५० रुपये " * 3) > 0.8
    assert plausible_share("too few words") is None


def test_only_junk_over_a_page_sized_scan_is_rejected():
    for text, image, kind in [(JUNK, True, "broken"), (GOOD, True, "text"), (JUNK, False, "text")]:
        doc, page = _page(text, image)
        assert classify_page(page)[0] == kind


def test_a_page_that_times_out_does_not_fail_the_document(monkeypatch):
    from app.ingest import pages

    def slow(image, page_no):
        raise RuntimeError("Tesseract process timeout")

    monkeypatch.setattr(pages, "ocr_image", slow)
    page = pages._ocr_page(Image.new("L", (10, 10)), 3, 100, 100, "no_text_layer")
    assert page.check_reason == "timed_out" and page.paragraphs == []
