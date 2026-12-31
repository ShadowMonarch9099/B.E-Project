"""Table rows put back together for the answer model (app/answer/rows.py)."""

from app.answer.rows import rebuild, tidy
from app.ingest.pages import build_text


def word(t, x, y, w=30):
    return {"t": t, "b": [x, y, x + w, y + 10], "c": None}


def test_a_table_read_column_by_column_becomes_rows_again():
    column = lambda x, cells: [[word(c, x, 20 * i)] for i, c in enumerate(cells)]
    text, layout = build_text([column(0, ["7107", "7108", "7109"]), column(100, ["Solapur", "Solapur", "Barshi"]),
                               column(200, ["86.55", "|", "26.60"])])
    assert rebuild(text, layout, 0, len(text)) == "7107 | Solapur | 86.55\n7108 | Solapur\n7109 | Barshi | 26.60"


def test_two_columns_of_prose_are_not_mixed():
    side = lambda x, name: [[word(f"{name}{i}{j}", x + 32 * j, 20 * i) for j in range(6)] for i in range(4)]
    text, layout = build_text([side(0, "a"), side(300, "b")])
    out = rebuild(text, layout, 0, len(text))
    assert "|" not in out and out.index("a35") < out.index("b00")


def test_a_passage_without_positions_is_left_alone():
    assert rebuild("a b", [[[{"t": "a", "b": None, "s": 0}, {"t": "b", "b": None, "s": 2}]]], 0, 3) == "a b"


def test_words_on_lines_of_their_own_are_joined():
    assert tidy("record\n(Annexure\n2\nfor\nvisits).\n\nNext line here now\nand on") == \
        "record (Annexure 2 for visits).\nNext line here now\nand on"
