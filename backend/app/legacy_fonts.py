"""Detect Devanagari text stored in legacy (pre-Unicode) fonts.

Many Indian government PDFs and Word files were typed in fonts such as
Kruti Dev, DVB-TT Surekh or Shivaji. These fonts draw Devanagari glyphs on
ASCII / Latin-1 code points, so the page looks right but its text layer is
nonsense: "भारत का संविधान" is stored as "Hkkjr dk lafo/kku" (Kruti Dev) or
"£ÉÉ®iÉ BÉEÉ ºÉÆÉÊ´ÉvÉÉxÉ" (DVB-TT Surekh). Such a text layer is not usable
(plan section 6.1 step 1), so those pages go to OCR instead.

Three signals, any of which marks text as legacy:
1. the font name is a known legacy Devanagari font;
2. many Latin-1 Supplement characters (É, º, ®, ...) and almost no Unicode Devanagari (DVB/Shree style);
3. Kruti Dev spellings of very common Hindi/Marathi words ("dk" = का, "gS" = है, "esa" = में).
"""

import re

LEGACY_FONT_NAME = re.compile(
    r"kruti|dvb|dv-?tt|surekh|shivaji|yogesh|chanakya|walkman|aps-?dv|shusha|devlys|akruti|"
    r"shree[-_ ]?dev|shree[-_ ]?mar|agra|amar ?ujala|marathi[-_ ]?saral|priyanka|sanskrit ?99|ism-?dv",
    re.IGNORECASE,
)

# Kruti Dev spellings of frequent Hindi and Marathi words. English words that look the
# same (for example "us", "is") are left out on purpose.
KRUTI_WORDS = {
    "dk", "ds", "dh", "dks", "gS", "gSa", "esa", "ls", "vkSj", "fd", "ij", "Fkk", "Fkh", "Fks",
    "Hkh", "rks", "tks", "gks", "gksxk", "fd;k", "fy,", ";g", ";k", "vkfn", "ljdkj", "Hkkjr",
    "gksrs", "djus", "djsa", "vkgs", "vkf.k", "dsys", ";kaps", "gksrh",
}

LATIN1_SHARE = 0.15   # DVB-style text is full of Latin-1 Supplement characters
KRUTI_SHARE = 0.04    # share of words that are Kruti Dev spellings of common words
MIN_KRUTI_HITS = 5
DEVANAGARI_SHARE = 0.05  # text with more real Devanagari than this is already Unicode


def _devanagari_share(chars: list[str]) -> float:
    return sum(1 for c in chars if "ऀ" <= c <= "ॿ") / len(chars) if chars else 0.0


def looks_legacy(text: str) -> bool:
    """True when text looks like Devanagari typed in a legacy font (by content alone)."""
    chars = [c for c in text if not c.isspace()]
    if len(chars) < 20 or _devanagari_share(chars) > DEVANAGARI_SHARE:
        return False
    latin1 = sum(1 for c in chars if " " <= c <= "ÿ") / len(chars)
    if latin1 >= LATIN1_SHARE:
        return True
    words = text.split()
    hits = sum(1 for w in words if w.rstrip("A").rstrip(",.") in KRUTI_WORDS)
    return hits >= MIN_KRUTI_HITS and hits / len(words) >= KRUTI_SHARE


# Unicode Devanagari whose conjuncts were written with the wrong code points. Some PDF
# writers map each shaped conjunct glyph to a stray character from Latin Extended-B, IPA
# Extensions or Spacing Modifier Letters, so "राष्ट्रीय" is stored as "राʊȄीय" and "प्रकल्प" as
# "ɓकȧप". Found in the team's sample GRs (and in PDFs PyMuPDF writes in Lohit Devanagari).
_STRAY = re.compile(r"[ƀ-ͯḀ-ỿ]")
_DEVA = re.compile(r"[ऀ-ॿ]")
BROKEN_SHARE = 0.05  # share of Devanagari words with a stray character
MIN_BROKEN_WORDS = 5


def looks_broken(text: str) -> bool:
    """True when Unicode Devanagari words are mixed with stray glyph-mapped characters."""
    words = [w for w in text.split() if _DEVA.search(w)]
    broken = sum(1 for w in words if _STRAY.search(w))
    return broken >= MIN_BROKEN_WORDS and broken / len(words) >= BROKEN_SHARE


def is_legacy_font(name: str) -> bool:
    # Drop the "ABCDEF+" subset prefix that PDF writers add to embedded font names.
    return bool(LEGACY_FONT_NAME.search(name.split("+", 1)[-1]))


def legacy_spans(page) -> tuple[int, int, set[str]]:
    """(characters in legacy-font spans, all characters, legacy font names) for a PyMuPDF page.

    A span in a legacy-named font whose text is already mostly Unicode Devanagari is not
    counted: some newer fonts keep the old name but use Unicode.
    """
    legacy_chars = total = 0
    fonts: set[str] = set()
    for block in page.get_text("dict")["blocks"]:
        for line in block.get("lines", []):
            for span in line["spans"]:
                text = span["text"]
                n = len(text.strip())
                total += n
                if n and is_legacy_font(span["font"]):
                    chars = [c for c in text if not c.isspace()]
                    if _devanagari_share(chars) <= 0.5:
                        legacy_chars += n
                        fonts.add(span["font"].split("+", 1)[-1])
    return legacy_chars, total, fonts


# A scan can carry the text layer of an earlier, failed OCR run ("a4 fl*f# fl! ai4 $ifl"). Over the
# Sakshya-Bench PDFs (2026-12-30), pages whose image covers the page and whose text layer is such
# junk had 15-29% plausible words, and usable text layers 80-99%. Legacy-font text also scores
# low, so the test applies only to pages that are one large image.
JUNK_IMAGE_SHARE = 0.8
JUNK_PLAUSIBLE = 0.5
JUNK_MIN_WORDS = 20

_PLAUSIBLE = re.compile(r"[A-Za-z]?[a-z]{2,}|[A-Z]{2,}|\d[\d.,/:-]*|[\u0900-\u097F\u200c\u200d]{2,}"
                        r"|[A-Za-z][a-z]+[-/'’][A-Za-z][a-z]+")


def plausible_share(text: str) -> float | None:
    """Share of the text's words that look like words or numbers; None if there are too few."""
    words = [w for w in (t.strip(".,;:()[]\"'-–।|/?!“”‘’") for t in text.split()) if w]
    if len(words) < JUNK_MIN_WORDS:
        return None
    return sum(1 for w in words if _PLAUSIBLE.fullmatch(w)) / len(words)


def is_junk_scan(page, text: str) -> bool:
    share = plausible_share(text)
    if share is None or share >= JUNK_PLAUSIBLE:
        return False
    import pymupdf

    area = abs(page.rect)
    return bool(area) and any(abs(pymupdf.Rect(i["bbox"]) & page.rect) / area >= JUNK_IMAGE_SHARE
                              for i in page.get_image_info())
