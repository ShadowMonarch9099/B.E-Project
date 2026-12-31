"""OCR for scanned PDFs and images (plan section 6.1 step 2).

Tesseract 5 with the hin, mar and eng language packs, used as-is. PDF pages
are rendered at 300 DPI. For every word we keep Tesseract's confidence and
bounding box, and each page gets an OCR confidence equal to its mean word
confidence. Low-confidence pages get a "check the page" flag (plan N3).

Only PDF pages without a usable text layer are OCR'd; pages that already have
one are read from the text layer. A text layer in a legacy (non-Unicode)
Devanagari font is not usable, so those pages are OCR'd too.
"""

import io
import os
import re
import shutil
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from functools import lru_cache

from PIL import Image, ImageOps

from .inspect_file import classify_page

# Several pages run in parallel, so each Tesseract process uses one thread. The limit is set
# only in Tesseract's own environment (see _configure): set process-wide, OMP_THREAD_LIMIT
# would also cap PyTorch at one thread and make the reranker several times slower.
TESSERACT_ENV = {**os.environ, "OMP_THREAD_LIMIT": "1"}

# Language order matters. "hin" first read the digit 1 as a danda on our test page
# (142 -> 42). On 7 scanned pages of real Maharashtra GRs, "mar+hin+eng" had the lowest
# character error rate (19.3%) and the most amounts read exactly (60%); "eng+hin+mar"
# was 19.6% and 56%. Small samples: re-check on Sakshya-Bench.
OCR_LANGS = os.environ.get("SAKSHYA_OCR_LANGS", "mar+hin+eng")
OCR_MAX_PAGES = int(os.environ.get("SAKSHYA_OCR_MAX_PAGES", "10"))
PDF_DPI = 300
LOW_CONFIDENCE = 60.0  # mean word confidence (0-100) below which a page is flagged
INK_SHARE = 0.01  # a page with more dark pixels than this is not blank
PAGE_TIMEOUT_S = 90
MIN_LONG_SIDE_PX = 1500  # smaller images are upscaled; Tesseract reads small text poorly
WINDOWS_DEFAULT = r"C:\Program Files\Tesseract-OCR\tesseract.exe"


# Why a PDF page is OCR'd, by its classify_page() kind.
OCR_REASON = {"none": "no_text_layer", "legacy": "legacy_font", "broken": "broken_text",
              "mismatch": "text_mismatch"}


class OcrUnavailable(RuntimeError):
    pass


def _configure() -> None:
    import pytesseract

    cmd = os.environ.get("SAKSHYA_TESSERACT_CMD")
    if not cmd and not shutil.which("tesseract") and os.path.exists(WINDOWS_DEFAULT):
        cmd = WINDOWS_DEFAULT
    if cmd:
        pytesseract.pytesseract.tesseract_cmd = cmd
    mod = pytesseract.pytesseract
    if not getattr(mod.subprocess_args, "_sakshya", False):
        original = mod.subprocess_args

        def subprocess_args(include_stdout=True):
            kwargs = original(include_stdout)
            kwargs["env"] = TESSERACT_ENV
            return kwargs

        subprocess_args._sakshya = True
        mod.subprocess_args = subprocess_args


@lru_cache(maxsize=1)
def engine_status() -> dict:
    """Whether Tesseract and the needed language packs are installed."""
    wanted = OCR_LANGS.split("+")
    try:
        import pytesseract

        _configure()
        version = str(pytesseract.get_tesseract_version())
        installed = set(pytesseract.get_languages(config=""))
    except Exception as exc:  # not installed, or not on PATH
        return {"available": False, "engine": "Tesseract", "version": None, "languages": wanted,
                "missing": wanted, "error": f"Tesseract not found ({type(exc).__name__})"}
    missing = [lang for lang in wanted if lang not in installed]
    return {"available": not missing, "engine": "Tesseract", "version": version,
            "languages": wanted, "missing": missing,
            "error": f"Missing language data: {', '.join(missing)}" if missing else None}


@dataclass
class PageResult:
    page: int
    source: str  # "ocr" or "text_layer"
    text: str
    confidence: float | None = None
    words: list[dict] = field(default_factory=list)
    width: int | None = None
    height: int | None = None
    has_ink: bool = False
    ocr_reason: str | None = None  # "no_text_layer", "legacy_font" or "broken_text" for OCR'd PDF pages
    turned: int = 0  # degrees the page was turned counter-clockwise to be read
    # Words with Tesseract's block / paragraph / line numbers, for page-anchored ingestion.
    # Not part of the /api/ocr response.
    layout_words: list[dict] = field(default_factory=list)

    def check_reason(self) -> str | None:
        """Why a reader should check this page against the original, if at all."""
        if self.source != "ocr":
            return None
        if self.confidence is not None and self.confidence < LOW_CONFIDENCE:
            return "low_confidence"
        if not self.words and self.has_ink:
            return "no_text"  # marks on the page, but nothing readable
        return None

    def as_dict(self) -> dict:
        reason = self.check_reason()
        return {
            "page": self.page,
            "source": self.source,
            "text": self.text,
            "confidence": None if self.confidence is None else round(self.confidence, 1),
            "check_page": reason is not None,
            "check_reason": reason,
            "ocr_reason": self.ocr_reason,
            "word_count": len(self.words) if self.source == "ocr" else len(self.text.split()),
            "size": {"width": self.width, "height": self.height} if self.width else None,
            "words": self.words,
        }


def _prepare(image: Image.Image) -> Image.Image:
    image = ImageOps.exif_transpose(image)
    if image.mode not in ("L", "RGB"):
        image = image.convert("RGB")
    long_side = max(image.size)
    if long_side < MIN_LONG_SIDE_PX:
        factor = min(3.0, MIN_LONG_SIDE_PX / long_side)
        image = image.resize((round(image.width * factor), round(image.height * factor)), Image.LANCZOS)
    return image


TURNS = {90: Image.Transpose.ROTATE_90, 180: Image.Transpose.ROTATE_180, 270: Image.Transpose.ROTATE_270}
TRIAL_SIDE_PX = 2400  # orientations are compared on a smaller image, which is faster
MIN_WORDS = 15  # fewer words than this on an inked page: perhaps the page lies on its side


def _turn_back(box: list[int], angle: int, width: int, height: int) -> list[int]:
    """A box on the page turned counter-clockwise by `angle`, in the coordinates of the page as it is."""
    x0, y0, x1, y1 = box
    if angle == 90:
        return [width - y1, x0, width - y0, x1]
    if angle == 180:
        return [width - x1, height - y1, width - x0, height - y0]
    return [y0, height - x1, y1, height - x0]


def _good_words(image: Image.Image) -> int:
    """How many words of three or more letters Tesseract reads with confidence."""
    import pytesseract

    data = pytesseract.image_to_data(image, lang=OCR_LANGS, output_type=pytesseract.Output.DICT, timeout=PAGE_TIMEOUT_S)
    return sum(1 for t, c in zip(data["text"], data["conf"]) if len(t.strip()) >= 3 and float(c) >= 70)


RULE_WIDTH_SHARE = 0.15  # a horizontal run this wide is a table line; the headline of a Devanagari word is shorter
RULE_HEIGHT_SHARE = 0.025  # a vertical run this tall is a table line; letters are shorter


def without_rules(image: Image.Image) -> Image.Image | None:
    """The page with the ruling lines of its tables painted white, or None if it has no table lines. Tesseract
    takes a ruled table for a picture and drops many of its cells, amounts included."""
    import numpy as np
    from scipy.ndimage import maximum_filter1d, minimum_filter1d

    gray = np.array(image.convert("L"))
    dark = (gray < 150).astype("uint8")

    def rules(axis: int, length: int):
        # Thickened across the line first, so that a line on a slightly tilted scan stays one run.
        thick = maximum_filter1d(dark, 7, axis=1 - axis)
        runs = maximum_filter1d(minimum_filter1d(thick, length, axis=axis, mode="constant"), length, axis=axis)
        return runs.astype(bool)

    across = rules(1, max(60, round(gray.shape[1] * RULE_WIDTH_SHARE)))
    down = rules(0, max(60, round(gray.shape[0] * RULE_HEIGHT_SHARE)))
    if not across.any() or not down.any():
        return None
    # A little wider than the line itself, for its grey edges.
    gray[maximum_filter1d(across, 5, axis=0) | maximum_filter1d(down, 5, axis=1)] = 255
    return Image.fromarray(gray)


def _sure_letters(r: PageResult) -> int:
    return sum(len(w["text"]) for w in r.words if w["conf"] >= LOW_CONFIDENCE)


def ocr_image(image: Image.Image, page: int) -> PageResult:
    """OCR one page image. A page that reads badly is often a table scanned sideways (31 of the 37 flagged
    pages of Sakshya-Bench), so its other orientations are tried and the best one is kept, with the
    word boxes turned back to the page as the viewer shows it."""
    image = _prepare(image)
    first = _ocr_upright(image, page)
    if not (first.has_ink or first.words) or (len(first.words) >= MIN_WORDS and (first.confidence or 0) >= LOW_CONFIDENCE):
        return first
    small = image.copy()
    small.thumbnail((TRIAL_SIDE_PX, TRIAL_SIDE_PX))
    counts = {0: _good_words(small), **{a: _good_words(small.transpose(t)) for a, t in TURNS.items()}}
    angle = max(counts, key=counts.get)
    if angle == 0 or counts[angle] < max(5, 1.3 * counts[0]):
        return first
    turned = _ocr_upright(image.transpose(TURNS[angle]), page)
    for w in (*turned.words, *turned.layout_words):
        w["bbox"] = _turn_back(w["bbox"], angle, image.width, image.height)
    turned.width, turned.height, turned.turned = image.width, image.height, angle
    return turned


def _ocr_upright(image: Image.Image, page: int) -> PageResult:
    """OCR one page image as it is. A page with a ruled table is read with and without its lines, and the reading
    with more letters that Tesseract is sure of is kept."""
    first = _read(image, page)
    clean = without_rules(image)
    if clean is None:
        return first
    second = _read(clean, page)
    if _sure_letters(second) <= _sure_letters(first):
        return _reread_short_words(image, first)
    second.has_ink = first.has_ink
    return _reread_short_words(clean, second)


_SHORT_LATIN = re.compile(r"[A-Za-z]{1,3}")
_DEVANAGARI = re.compile(r"[\u0900-\u0963\u0970-\u097F]")
MAX_REREADS = 20


def _reread_short_words(image: Image.Image, r: PageResult) -> PageResult:
    """A short word alone in a table cell gives Tesseract no context, and it reads "तूर" as "R". On a page that is
    mostly Devanagari, short Latin words it is not sure of are read again with the Devanagari data only."""
    import pytesseract

    deva = sum(1 for w in r.words if _DEVANAGARI.search(w["text"]))
    latin = sum(1 for w in r.words if re.search("[A-Za-z]", w["text"]))
    langs = "+".join(x for x in OCR_LANGS.split("+") if x != "eng")
    if not langs or deva <= 2 * latin:
        return r
    doubtful = [i for i, w in enumerate(r.words) if w["conf"] < 90 and _SHORT_LATIN.fullmatch(w["text"])]
    changed = False
    for i in doubtful[:MAX_REREADS]:
        x0, y0, x1, y1 = r.words[i]["bbox"]
        d = pytesseract.image_to_data(image.crop((x0 - 14, y0 - 14, x1 + 14, y1 + 14)), lang=langs, config="--psm 8",
                                      output_type=pytesseract.Output.DICT, timeout=PAGE_TIMEOUT_S)
        found = [(t.strip(), float(c)) for t, c in zip(d["text"], d["conf"]) if t.strip()]
        if len(found) == 1 and found[0][1] >= 50 and len(_DEVANAGARI.findall(found[0][0])) >= 2:
            for w in (r.words[i], r.layout_words[i]):
                w["text"], w["conf"] = found[0][0], round(found[0][1], 1)
            changed = True
    if changed:
        r.text = _page_text(r.layout_words)
        r.confidence = sum(w["conf"] for w in r.words) / len(r.words)
    return r


def _page_text(layout_words: list[dict]) -> str:
    """Lines and paragraphs from Tesseract's block / paragraph / line numbers."""
    lines: dict[tuple, list[str]] = {}
    for w in layout_words:
        lines.setdefault(w["key"], []).append(w["text"])
    paragraphs: list[str] = []
    last_par = None
    for (block, par, _), line_words in lines.items():
        line = " ".join(line_words)
        if (block, par) != last_par:
            paragraphs.append(line)
            last_par = (block, par)
        else:
            paragraphs[-1] += "\n" + line
    return "\n\n".join(paragraphs)


def _read(image: Image.Image, page: int) -> PageResult:
    """One run of Tesseract; rebuild its lines and paragraphs from Tesseract's word table."""
    import pytesseract

    gray = image.convert("L")
    dark = gray.histogram()[:128]
    has_ink = sum(dark) / (gray.width * gray.height) > INK_SHARE
    data = pytesseract.image_to_data(image, lang=OCR_LANGS, output_type=pytesseract.Output.DICT,
                                     timeout=PAGE_TIMEOUT_S)
    words, confs, layout_words = [], [], []
    for i, raw in enumerate(data["text"]):
        text = raw.strip()
        conf = float(data["conf"][i])
        if not text or conf < 0:
            continue
        x, y, w, h = data["left"][i], data["top"][i], data["width"][i], data["height"][i]
        words.append({"text": text, "conf": round(conf, 1), "bbox": [x, y, x + w, y + h]})
        confs.append(conf)
        key = (data["block_num"][i], data["par_num"][i], data["line_num"][i])
        layout_words.append({"text": text, "conf": round(conf, 1), "bbox": [x, y, x + w, y + h], "key": key})
    mean = sum(confs) / len(confs) if confs else None  # a blank page has no words to score
    return PageResult(page, "ocr", _page_text(layout_words), mean, words, image.width, image.height, has_ink,
                      layout_words=layout_words)


def _pdf_pages(data: bytes) -> tuple[list[tuple[int, object, str | None]], int]:
    """(page number, rendered image or text-layer text, OCR reason) for the first OCR_MAX_PAGES pages."""
    import pymupdf

    pymupdf.TOOLS.mupdf_display_errors(False)
    items = []
    with pymupdf.open(stream=data, filetype="pdf") as doc:
        if doc.needs_pass:
            raise ValueError("The PDF is password-protected.")
        total = doc.page_count
        for i in range(min(total, OCR_MAX_PAGES)):
            page = doc[i]
            kind, text, _ = classify_page(page)
            if kind == "text":
                items.append((i + 1, text.strip(), None))
            else:
                pix = page.get_pixmap(dpi=PDF_DPI, colorspace=pymupdf.csGRAY)
                reason = OCR_REASON[kind]
                items.append((i + 1, Image.open(io.BytesIO(pix.tobytes("png"))), reason))
    return items, total


def _image_pages(data: bytes) -> tuple[list[tuple[int, object, str | None]], int]:
    items = []
    with Image.open(io.BytesIO(data)) as im:
        total = getattr(im, "n_frames", 1)
        for i in range(min(total, OCR_MAX_PAGES)):
            im.seek(i)
            items.append((i + 1, im.copy(), None))
    return items, total


def run_ocr(data: bytes, label: str) -> dict:
    """OCR a scanned PDF or an image. `label` is the detected type (e.g. "pdf", "png")."""
    status = engine_status()
    if not status["available"]:
        raise OcrUnavailable(status["error"])

    items, total = _pdf_pages(data) if label == "pdf" else _image_pages(data)
    to_ocr = [(n, img) for n, img, _ in items if isinstance(img, Image.Image)]
    workers = max(1, min(4, os.cpu_count() or 1, len(to_ocr)))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        ocr_results = {r.page: r for r in pool.map(lambda item: ocr_image(item[1], item[0]), to_ocr)}
    for n, _, reason in items:
        if n in ocr_results:
            ocr_results[n].ocr_reason = reason

    pages = [ocr_results[n] if n in ocr_results else PageResult(n, "text_layer", content)
             for n, content, _ in items]
    ocr_pages = [p for p in pages if p.source == "ocr"]
    confs = [p.confidence for p in ocr_pages if p.words]
    return {
        "engine": {"name": status["engine"], "version": status["version"], "languages": status["languages"]},
        "summary": {
            "pages_total": total,
            "pages_read": len(pages),
            "pages_ocr": len(ocr_pages),
            "truncated": total > len(pages),
            "max_pages": OCR_MAX_PAGES,
            "mean_confidence": round(sum(confs) / len(confs), 1) if confs else None,
            "check_pages": [p.page for p in ocr_pages if p.check_reason()],
            "legacy_font_pages": [p.page for p in ocr_pages if p.ocr_reason == "legacy_font"],
            "broken_text_pages": [p.page for p in ocr_pages if p.ocr_reason == "broken_text"],
            "low_confidence_threshold": LOW_CONFIDENCE,
        },
        "pages": [p.as_dict() for p in pages],
    }
