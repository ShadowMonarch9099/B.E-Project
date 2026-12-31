"""python -m eval.language_check: is the language of a typed question recognised? 60 questions written for this check
(12 each: English, Hindi, Marathi, Hindi in Roman letters, Marathi in Roman letters), in bench/language_check.tsv."""

from collections import Counter
from pathlib import Path

from app.retrieval.query import AnalysisOptions, analyse_query

FILE = Path(__file__).parent.parent / "bench" / "language_check.tsv"


def main() -> None:
    right, total = Counter(), Counter()
    options = AnalysisOptions(transliterate=False, translate=False)
    for line in FILE.read_text(encoding="utf-8").splitlines():
        lang, script, question = line.split("\t")
        a = analyse_query(question, options)
        ok = a.lang == lang and a.romanized == (script == "roman")
        total[lang, script] += 1
        right[lang, script] += ok
        if not ok:
            print(f"wrong: {question!r} is {lang} ({script}), read as {a.lang}{' roman' if a.romanized else ''} "
                  f"({a.lang_label}, {a.lang_confidence:.2f}, {a.lang_scores})")
    for key in total:
        print(f"{key[0]} {key[1]}: {right[key]} of {total[key]}")
    print(f"all: {sum(right.values())} of {sum(total.values())}")


if __name__ == "__main__":
    main()
