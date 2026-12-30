"""The true words of a DOCX, put on the pages of its PDF (plan section 6.2 step 3).

A PDF exported from a DOCX gives the pages and the positions, but Microsoft Word's text layer often
garbles Devanagari ("निर्णय" comes out as "ननर्णय"), while the DOCX itself holds the right letters. The two
word lists are aligned in order, and each garbled word takes the DOCX's spelling and keeps its place on the page.
"""

import re
from difflib import SequenceMatcher

_DEVA = re.compile(r"[ऀ-ॿ]")
UNRESOLVED = 0.05  # more Devanagari words than this left without a partner: read the pages with OCR instead
CLOSE = 0.34  # similarity at which two words in an uneven stretch count as the same word
BLOCK = 80  # longest uneven stretch aligned word by word


def words(path) -> list[str]:
    """Every word of the body in reading order, tables included."""
    import docx
    from docx.oxml.ns import qn

    out: list[str] = []
    for p in docx.Document(str(path)).element.body.iter(qn("w:p")):
        text = "".join((t.text or "") if t.tag == qn("w:t") else " " for t in p.iter(qn("w:t"), qn("w:tab"), qn("w:br")))
        out.extend(text.split())
    return out


def _pairs(a: list[str], b: list[str]) -> list[tuple[int, int]]:
    """In-order pairs of similar words, for a stretch where the counts differ (a list number, a header)."""
    n, m = len(a), len(b)
    if n > BLOCK or m > BLOCK:
        return []
    sim = [[SequenceMatcher(None, x, y, False).ratio() for y in b] for x in a]
    best = [[0.0] * (m + 1) for _ in range(n + 1)]
    for i in range(n - 1, -1, -1):
        for j in range(m - 1, -1, -1):
            take = sim[i][j] + best[i + 1][j + 1] if sim[i][j] >= CLOSE else 0.0
            best[i][j] = max(take, best[i + 1][j], best[i][j + 1])
    out, i, j = [], 0, 0
    while i < n and j < m:
        if sim[i][j] >= CLOSE and best[i][j] == sim[i][j] + best[i + 1][j + 1]:
            out.append((i, j))
            i, j = i + 1, j + 1
        elif best[i][j] == best[i + 1][j]:
            i += 1
        else:
            j += 1
    return out


def repair(pages: list, true_words: list[str]) -> dict:
    """Correct the pages' words in place. {"words", "corrected", "unresolved", "trusted"}: Devanagari counts."""
    slots = [w for page in pages for para in page.paragraphs for line in para for w in line]
    seen = [w["t"] for w in slots]
    known = [False] * len(slots)
    corrected = 0
    for op, i1, i2, j1, j2 in SequenceMatcher(None, seen, true_words, len(seen) > 5000).get_opcodes():
        if op == "equal":
            known[i1:i2] = [True] * (i2 - i1)
        elif op == "replace":
            same = i2 - i1 == j2 - j1
            for i, j in ([(k, k) for k in range(i2 - i1)] if same else _pairs(seen[i1:i2], true_words[j1:j2])):
                slots[i1 + i]["t"], known[i1 + i] = true_words[j1 + j], True
                corrected += 1
    deva = [k for w, k in zip(seen, known) if _DEVA.search(w)]
    unresolved = deva.count(False)
    return {"words": len(deva), "corrected": corrected, "unresolved": unresolved,
            "trusted": not deva or unresolved / len(deva) <= UNRESOLVED}
