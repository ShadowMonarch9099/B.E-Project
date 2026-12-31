"""The text of a passage as the answer model reads it, with table rows put back together.

A PDF or an OCR'd scan gives a table as loose cells, often column by column, so "7107", its village and
its figure arrive as three separate lines and the model must guess which belong together. The page layout
keeps where every word stands, so cells on the same height are joined into one row again:
"7107 | Solapur | Mungashi | 86.55". Ordinary text keeps its words and only loses stray line breaks.
The stored text, search and highlighting are untouched.
"""

import re
import statistics
from dataclasses import dataclass

from sqlalchemy import select

from ..db import Chunk, Page, session_scope

_RULE = re.compile(r"^[|_=।\[\]\s]+$")  # a table's ruled lines, read as characters
MIN_ROWS = 3  # rows with several cells before a stretch counts as a table
MAX_CHARS = 2600  # a rebuilt table longer than this is cut
PROSE_WORDS = 5  # two columns whose lines are this long are text columns, not table cells


@dataclass
class Frag:
    """Words that stand together on one line."""

    text: str
    x0: float
    y0: float
    x1: float
    y1: float
    own: bool  # part of the passage itself, not only of the same page

    @property
    def h(self) -> float:
        return max(1.0, self.y1 - self.y0)


def _frags(layout: list, start: int, end: int) -> list[Frag] | None:
    out: list[Frag] = []
    for para in layout:
        for line in para:
            cur: Frag | None = None
            for w in line:
                b = w.get("b")
                if b is None:
                    return None  # a DOCX read without pages has no positions
                own = w["s"] < end and w["s"] + len(w["t"]) > start
                h = max(1.0, b[3] - b[1])
                if cur and cur.own == own and -0.5 * h <= b[0] - cur.x1 <= 1.3 * min(h, cur.h):
                    cur.text += " " + w["t"]
                    cur.x1, cur.y0, cur.y1 = max(cur.x1, b[2]), min(cur.y0, b[1]), max(cur.y1, b[3])
                else:
                    cur = Frag(w["t"], b[0], b[1], b[2], b[3], own)
                    out.append(cur)
    return out


def _rows(frags: list[Frag]) -> list[list[Frag]]:
    """Fragments whose heights overlap by half, left to right; rows from top to bottom."""
    rows: list[list[Frag]] = []
    for f in sorted(frags, key=lambda f: (f.y0 + f.y1) / 2):
        for row in reversed(rows[-4:]):
            near = min(row, key=lambda g: max(g.x0 - f.x1, f.x0 - g.x1))  # a slightly tilted scan drifts along the row
            overlap = min(f.y1, near.y1) - max(f.y0, near.y0)
            clear = all(min(f.x1, g.x1) - max(f.x0, g.x0) < 0.3 * min(f.x1 - f.x0, g.x1 - g.x0) for g in row)
            if clear and overlap >= 0.5 * min(f.h, near.h):
                row.append(f)
                break
        else:
            rows.append([f])
    for row in rows:
        row.sort(key=lambda f: f.x0)
    return rows


def _line(row: list[Frag]) -> str:
    out = row[0].text
    for a, b in zip(row, row[1:]):
        out += (" | " if b.x0 - a.x1 > 1.3 * min(a.h, b.h) else " ") + b.text
    return out


def _cells(row: list[Frag]) -> int:
    return _line(row).count(" | ") + 1


def _is_table(rows: list[list[Frag]]) -> bool:
    multi = [r for r in rows if _cells(r) >= 2]
    if len(multi) < MIN_ROWS or len(multi) < 0.4 * len(rows):
        return False
    words = [len(c.split()) for r in multi for c in _line(r).split(" | ")]
    return statistics.mean(words) < PROSE_WORDS


def rebuild(text: str, layout: list, start: int, end: int) -> str:
    """The passage [start, end) of a page for the answer model."""
    frags = _frags(layout, start, end)
    own = [f for f in frags or [] if f.own]
    if not own:
        return text
    if not _is_table(_rows(own)) and not _is_table([r for r in _rows(frags) if any(f.own for f in r)]):
        return tidy(text)
    rows = [r for r in ([f for f in row if not _RULE.match(f.text)] for row in _rows(frags)) if r]
    keep = [i for i, r in enumerate(rows) if any(f.own for f in r)]
    lines = {i: _line(rows[i]) for i in keep}
    size, out = 0, []
    for i in keep:
        size += len(lines[i]) + 1
        if size > MAX_CHARS:
            break
        out.append(lines[i])
    return "\n".join(out)


def tidy(text: str) -> str:
    """Prose without the PDF's stray line breaks (a justified line can arrive one word at a time)."""
    paras = []
    for para in re.split(r"\n\s*\n", text):
        lines = [x.strip() for x in para.split("\n") if x.strip()]
        if not lines:
            continue
        short = sum(len(x.split()) <= 2 for x in lines)
        paras.append(" ".join(lines) if len(lines) >= 4 and short >= 0.6 * len(lines) else "\n".join(lines))
    return "\n".join(paras)


def readable(chunk_ids: list[int]) -> dict[int, str]:
    """Chunk id -> its text for the answer model."""
    if not chunk_ids:
        return {}
    with session_scope() as s:
        found = s.execute(select(Chunk.id, Chunk.text_raw, Chunk.char_start, Chunk.char_end, Page.layout)
                          .join(Page, Page.id == Chunk.page_id).where(Chunk.id.in_(chunk_ids))).all()
    return {cid: rebuild(text, layout or [], a, b) for cid, text, a, b, layout in found}
