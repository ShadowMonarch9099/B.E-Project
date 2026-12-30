"""Questions to start from, found in the document itself. No model: patterns over its text.

A suggestion is offered only when the document contains what it asks for (a date, an amount, a
list of papers to submit ...), and it is written in the language and script of the person's last question, or before
that in the document's main language.
"""

import re

from sqlalchemy import select

from ..db import Chunk, Document, session_scope

OVERVIEW = {"en": "What is this document about?", "hi": "यह दस्तावेज़ किस बारे में है?", "mr": "हा दस्तऐवज कशाबद्दल आहे?",
            "hi-latn": "Is document me kya hai?", "mr-latn": "Ha document kashabaddal aahe?"}
ALL_FILES = {
    "en": ["What are these documents about?", "What are the important dates?", "Which schemes or notices are described?"],
    "hi": ["ये दस्तावेज़ किस बारे में हैं?", "महत्वपूर्ण तिथियाँ कौन सी हैं?", "किन योजनाओं या सूचनाओं की जानकारी है?"],
    "mr": ["हे दस्तऐवज कशाबद्दल आहेत?", "महत्त्वाच्या तारखा कोणत्या आहेत?", "कोणत्या योजना किंवा सूचना दिल्या आहेत?"],
    "hi-latn": ["Ye documents kis baare me hain?", "Important dates kaun si hain?", "Kaun si yojana ya notice hain?"],
    "mr-latn": ["He documents kashabaddal aahet?", "Mahatvachya tarkha kontya aahet?", "Kontya yojana kiva notice aahet?"],
}

# (id, pattern, question per language); the most useful first.
TOPICS = [
    ("eligibility", r"\beligib\w+|पात्रता|पात्र अस|पात्र रह|अर्हता",
     {"en": "Who is eligible?", "hi": "कौन पात्र है?", "mr": "कोण पात्र आहे?",
      "hi-latn": "Kaun eligible hai?", "mr-latn": "Kon patra aahe?"}),
    ("papers", r"documents? (?:required|to be (?:submitted|attached))|required documents|आवश्यक कागदपत्र|कागदपत्रे|आवश्यक दस्तावेज",
     {"en": "Which documents are required?", "hi": "कौन से दस्तावेज़ चाहिए?", "mr": "कोणती कागदपत्रे आवश्यक आहेत?",
      "hi-latn": "Kaun se documents chahiye?", "mr-latn": "Konti kagadpatre lagtat?"}),
    ("deadline", r"last date|deadline|on or before|शेवटची तारीख|अंतिम दिनांक|अंतिम तिथि|अंतिम तारीख|पर्यंत सादर",
     {"en": "What is the last date?", "hi": "अंतिम तिथि क्या है?", "mr": "शेवटची तारीख कोणती आहे?",
      "hi-latn": "Last date kya hai?", "mr-latn": "Shevatchi tarikh konti aahe?"}),
    ("amount", r"(?:₹|\brs\.?|\brupees\b|रु\.|रुपये|रुपए|रूपये|लाख|कोटी|करोड़)",
     {"en": "What amounts are mentioned, and what are they for?", "hi": "कौन सी राशियाँ दी गई हैं और किसलिए?",
      "mr": "कोणत्या रकमा दिल्या आहेत आणि कशासाठी?",
      "hi-latn": "Kitne paise diye gaye hain aur kisliye?", "mr-latn": "Kiti rakkam dili aahe aani kashasathi?"}),
    ("land", r"\bacquisition\b|भूसंपादन|भू-अर्जन|भूमि अर्जन",
     {"en": "Which land is being acquired, and for what?", "hi": "कौन सी भूमि अर्जित की जा रही है और क्यों?",
      "mr": "कोणती जमीन संपादित केली जात आहे आणि कशासाठी?",
      "hi-latn": "Kaun si zameen li ja rahi hai aur kyon?", "mr-latn": "Konti jamin ghetli jaat aahe aani kashasathi?"}),
    ("committee", r"\bcommittee\b|समिती|समिति",
     {"en": "Who is on the committee?", "hi": "समिति में कौन-कौन है?", "mr": "समितीमध्ये कोण आहे?",
      "hi-latn": "Committee me kaun kaun hai?", "mr-latn": "Samitit kon kon aahe?"}),
    ("duty", r"\bresponsibilit\w+|\bduties\b|जबाबदारी|कर्तव्य|जिम्मेदारी",
     {"en": "Who is responsible for what?", "hi": "किसकी क्या जिम्मेदारी है?", "mr": "कोणाची काय जबाबदारी आहे?",
      "hi-latn": "Kiski kya zimmedari hai?", "mr-latn": "Konachi kay jababdari aahe?"}),
    ("dates", r"[0-9०-९]{1,2}[./-][0-9०-९]{1,2}[./-][0-9०-९]{2,4}|दिनांक",
     {"en": "What are the important dates?", "hi": "महत्वपूर्ण तिथियाँ कौन सी हैं?", "mr": "महत्त्वाच्या तारखा कोणत्या आहेत?",
      "hi-latn": "Important dates kaun si hain?", "mr-latn": "Mahatvachya tarkha kontya aahet?"}),
]


def language_of(question: str | None) -> str | None:
    """The language and script to suggest in, taken from what the person typed ("hi-latn" for
    Hinglish); None when it cannot be told, and the document's language is used."""
    from .query import MODELS_ON

    if not question or not MODELS_ON:
        return None
    from ..ml.langid import get_langid

    r = get_langid().identify(question)
    key = f"{r.lang}-latn" if r.romanized and r.lang != "en" else r.lang
    return key if key in OVERVIEW else None


def suggest(doc_ids: list[str] | None, limit: int = 5, lang: str | None = None, like: str | None = None) -> list[str]:
    """`like`: the person's last question; the suggestions follow its language and script."""
    lang = lang or language_of(like)
    with session_scope() as s:
        stmt = select(Chunk.text_norm, Chunk.lang).join(Document, Document.id == Chunk.doc_id) \
            .where(Document.status == "indexed").order_by(Chunk.doc_id, Chunk.seq)
        if doc_ids is not None:
            stmt = stmt.where(Chunk.doc_id.in_(doc_ids))
        rows = s.execute(stmt.limit(600)).all()
    if not rows:
        return []
    text = "\n".join(r.text_norm for r in rows).lower()
    if doc_ids is None or len(doc_ids) > 1:
        # "Who is eligible?" makes no sense across unrelated files.
        return ALL_FILES.get(lang or "en", ALL_FILES["en"])[:limit]
    if lang not in OVERVIEW:
        langs = [r.lang for r in rows if r.lang in OVERVIEW]
        lang = max(set(langs), key=langs.count) if langs else "en"
    out = [OVERVIEW[lang]]
    out += [q[lang] for _, pattern, q in TOPICS if re.search(pattern, text)]
    return out[:limit]
