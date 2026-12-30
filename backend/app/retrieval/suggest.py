"""Questions to start from, found in the document itself. No model: patterns over its text.

A suggestion is offered only when the document contains what it asks for (a date, an amount, a
list of papers to submit ...), and it is written in the document's main language.
"""

import re

from sqlalchemy import select

from ..db import Chunk, Document, session_scope

OVERVIEW = {"en": "What is this document about?", "hi": "यह दस्तावेज़ किस बारे में है?", "mr": "हा दस्तऐवज कशाबद्दल आहे?"}
OVERVIEW_ALL = "What are these documents about?"

# (id, pattern, question per language); the most useful first.
TOPICS = [
    ("eligibility", r"\beligib\w+|पात्रता|पात्र अस|पात्र रह|अर्हता",
     {"en": "Who is eligible?", "hi": "कौन पात्र है?", "mr": "कोण पात्र आहे?"}),
    ("papers", r"documents? (?:required|to be (?:submitted|attached))|required documents|आवश्यक कागदपत्र|कागदपत्रे|आवश्यक दस्तावेज",
     {"en": "Which documents are required?", "hi": "कौन से दस्तावेज़ चाहिए?", "mr": "कोणती कागदपत्रे आवश्यक आहेत?"}),
    ("deadline", r"last date|deadline|on or before|शेवटची तारीख|अंतिम दिनांक|अंतिम तिथि|अंतिम तारीख|पर्यंत सादर",
     {"en": "What is the last date?", "hi": "अंतिम तिथि क्या है?", "mr": "शेवटची तारीख कोणती आहे?"}),
    ("amount", r"(?:₹|\brs\.?|\brupees\b|रु\.|रुपये|रुपए|रूपये|लाख|कोटी|करोड़)",
     {"en": "What amounts are mentioned, and what are they for?", "hi": "कौन सी राशियाँ दी गई हैं और किसलिए?",
      "mr": "कोणत्या रकमा दिल्या आहेत आणि कशासाठी?"}),
    ("land", r"\bacquisition\b|भूसंपादन|भू-अर्जन|भूमि अर्जन",
     {"en": "Which land is being acquired, and for what?", "hi": "कौन सी भूमि अर्जित की जा रही है और क्यों?",
      "mr": "कोणती जमीन संपादित केली जात आहे आणि कशासाठी?"}),
    ("committee", r"\bcommittee\b|समिती|समिति",
     {"en": "Who is on the committee?", "hi": "समिति में कौन-कौन है?", "mr": "समितीमध्ये कोण आहे?"}),
    ("duty", r"\bresponsibilit\w+|\bduties\b|जबाबदारी|कर्तव्य|जिम्मेदारी",
     {"en": "Who is responsible for what?", "hi": "किसकी क्या जिम्मेदारी है?", "mr": "कोणाची काय जबाबदारी आहे?"}),
    ("dates", r"[0-9०-९]{1,2}[./-][0-9०-९]{1,2}[./-][0-9०-९]{2,4}|दिनांक",
     {"en": "What are the important dates?", "hi": "महत्वपूर्ण तिथियाँ कौन सी हैं?", "mr": "महत्त्वाच्या तारखा कोणत्या आहेत?"}),
]


def suggest(doc_ids: list[str] | None, limit: int = 5, lang: str | None = None) -> list[str]:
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
        return [OVERVIEW_ALL, "What are the important dates?", "Which schemes or notices are described?"][:limit]
    if lang not in OVERVIEW:
        langs = [r.lang for r in rows if r.lang in OVERVIEW]
        lang = max(set(langs), key=langs.count) if langs else "en"
    out = [OVERVIEW[lang]]
    out += [q[lang] for _, pattern, q in TOPICS if re.search(pattern, text)]
    return out[:limit]
