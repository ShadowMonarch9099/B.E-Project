"""Benchmark questions reworded the way people type (bench/natural_<split>.tsv -> bench/natural_<split>.jsonl).

    python bench/make_natural.py dev

The wordings were written by an AI model after reading public comments on a government-scheme forum: short,
misspelt, mixed languages, often no question word. No comment was copied. Each keeps the document, answer and
gold page of the question it rewords (same id, with "n" added).
"""

import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main(split: str) -> None:
    base = {r["id"]: r for r in map(json.loads, (HERE / "questions.jsonl").read_text(encoding="utf8").splitlines())}
    out = []
    for line in (HERE / f"natural_{split}.tsv").read_text(encoding="utf8").splitlines():
        qid, lang, text = line.split("\t")
        row = base[qid]
        assert row["split"] == split, qid
        latin = not re.search(r"[ऀ-ॿ]", text)
        out.append({**row, "id": qid + "n", "question": text, "lang": lang,
                    "script": "latin" if latin else "devanagari",
                    "slice": row["slice"] if not row["answerable"] else
                    "romanized" if latin and lang != "en" else row["slice"], "natural": True})
    missing = {q for q, r in base.items() if r["split"] == split} - {r["id"][:-1] for r in out}
    print(f"{len(out)} questions, {len(missing)} not reworded {sorted(missing)[:5]}")
    (HERE / f"natural_{split}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out),
                                                 encoding="utf8")


if __name__ == "__main__":
    main(sys.argv[1])
