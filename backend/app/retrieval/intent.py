"""What kind of question is it? Local rules, no model call (decision log, 2026-12-30).

The evidence gate was tuned on precise questions ("What area of C.T.S. No. 20806 ...?"). People
mostly ask broad ones: of the last 37 questions in the team's own query log, most were like "what
is this document about", "iss document me kya hai" or "what skills are mentioned". The
cross-encoder scores those near zero against every passage, because no single passage reads like
an answer to them, so the gate refused questions the document answers. The kinds:

overview   about the document as a whole: representative passages are sent, not search hits
followup   leans on the previous turn ("and for girls?", "why?"): it must be completed first
broad      a few loose words, or "what X are mentioned here": searched, and the answer model,
           not the reranker's score, decides whether the passages cover it
specific   everything else: the normal path, with the evidence gate
"""

import re
from dataclasses import dataclass

# Words for the file itself, in English, Hindi and Marathi (Devanagari and romanized).
_DOC = (r"(?:documents?|docs?|files?|pdfs?|papers?|circulars?|notices?|gr|letters?|orders?|reports?|dastavej|"
        r"dastavez|kagad|kagaz|parip?atrak|shasan nirnay|sashan nirnay)")
_DOC_DEVA = r"(?:दस्तावेज़|दस्तावेज|दस्तऐवज|डॉक्युमेंट|डॉक्यूमेंट|फाइल|फाईल|पीडीएफ|कागद|परिपत्रक|परिपत्र|शासन निर्णय|आदेश|सूचना|नोटिस)"
_THIS = r"(?:this|the|these|that|my|it|is|iss|ye|yeh|ya|hya|hyaa|he|ha|hi)"
_THIS_DEVA = r"(?:इस|यह|ये|या|ह्या|हा|हे|ही)"

_OVERVIEW = [
    rf"\bwhat(?:'?s| is| are| does)?\b.*\b{_DOC}\b.*\b(?:about|say|says|saying|contain|contains|cover|covers|mean)\b",
    r"\b(?:what(?:'?s| is) (?:this|it|that)(?: all)? about)\b",
    rf"\bwhat(?:'?s| is| are)? (?:mentioned|written|given|there|inside|present|in)\b.*\b(?:in )?{_THIS} {_DOC}\b",
    r"\b(?:main|key|central|overall|important) (?:topics?|points?|ideas?|theme|subject|takeaways?|highlights?|"
    r"message|purpose|content|contents)\b",
    rf"\b(?:topic|subject|purpose|gist|summary|overview|aim|meaning|contents?) of (?:{_THIS} )?(?:{_DOC}|it|this)\b",
    r"\b(?:summari[sz]e|summary|overview|gist|tl;?dr|in short|brief me|short note)\b",
    rf"\b(?:explain|describe|tell me about|simplify|understand)\b (?:me )?(?:about )?{_THIS}\b(?: {_DOC})?\s*[?.!]*$",
    # romanized Hindi / Marathi
    rf"\b(?:{_THIS} )?{_DOC}\b.*\b(?:me|mein|madhe|madhye|mahde|madhla|ka|ki|cha|chi)\b.*\b(?:kya|kay|kaay)\b"
    r"(?:\s+\w+){0,3}\s*[?.!]*$",
    r"\b(?:saransh|sarans|saar|thodkyat|thodakyat|sankshep|mukhya (?:mudde|vishay|baat|baten)|main topic|"
    r"kis bare me|kis baare mein|kashabaddal|kasha baddal)\b",
]
_OVERVIEW_DEVA = [
    r"सारांश|थोडक्यात|संक्षेप|मुख्य मुद्दे|मुख्य विषय|मुख्य बातें|मुख्य बिंदु|महत्त्वाचे मुद्दे|महत्वाचे मुद्दे",
    r"(?:किस बारे में|किसके बारे में|कशाबद्दल|कशाविषयी|कशासंबंधी)",
    rf"{_THIS_DEVA}\s*{_DOC_DEVA}\S*\s*(?:में|मध्ये|मधे|का|की|चा|ची)?\s*(?:क्या|काय)(?:\s+\S+){{0,3}}\s*[?।.]*$",
]
# "what are the important dates" asks for dates, not for a summary.
_ASKS_ITEM = re.compile(r"\b(?:dates?|amounts?|names?|numbers?|rules?|documents? (?:required|needed)|deadlines?|"
                        r"persons?|people|officers?|fees?|tarikh|rakkam|naav|naam)\b|तारीख|रक्कम|राशि|नाव|नाम", re.I)

_FOLLOWUP_START = re.compile(
    r"^\s*(?:and|but|also|so|then|what about|how about|why|why not|how so|explain(?: more)?|more|more details?|"
    r"elaborate|tell me more|give (?:me )?(?:more|an example)|which one|the (?:first|second|third|last|other)|"
    r"aur|ani|aani|mag|phir|kyu|kyun|kyon|ka\??$|aur batao|ajun sanga|"
    r"और|आणि|मग|फिर|क्यों|अजून|का\s*\??$)(?=\W|$)", re.I)
_PRONOUN = re.compile(r"\b(?:it|its|they|them|their|those|that|he|she|his|her|him|this one|that one|the same|"
                      r"uska|uski|uske|unka|unki|unke|iska|iski|iske|tyacha|tyachi|tyache|tyanchi|tyancha|tyala|tich[aie])\b|"
                      r"उसका|उसकी|उसके|उनका|उनकी|इसका|इसकी|इसके|त्याचा|त्याची|त्याचे|त्यांची|त्यांचा|त्याला", re.I)

# Words that point at the file or carry no topic. Taken out, "what skills are mentioned in this
# document" becomes "skills", which the reranker can score.
_FILLER = re.compile(
    rf"\b(?:(?:in|from|of|as per|according to) {_THIS} {_DOC}|{_THIS} {_DOC} (?:me|mein|madhe|madhye|mahde)|"
    r"(?:are|is|were|was)?\s*(?:mentioned|given|listed|written|present|stated|provided|included)|"
    r"please|pls|plz|can you|could you|tell me|show me|give me|i want to know|do you know|batao|bataiye|sanga|dakhva)\b"
    rf"|{_THIS_DEVA}\s*{_DOC_DEVA}\S*\s*(?:में|मध्ये|मधे)|दिए गए|दिलेल्या|दिलेले|बताओ|बताइए|सांगा", re.I)
_REFERS_TO_DOC = re.compile(rf"\b(?:in|from) (?:{_THIS} )?{_DOC}\b|\bmentioned\b|\b{_DOC}\b (?:me|mein|madhe|madhye|mahde)\b|"
                            rf"{_DOC_DEVA}\S*\s*(?:में|मध्ये|मधे)", re.I)
_STOP = set("a an the is are was were be been do does did what whats which who whom whose when where why how of in on at to "
            "for from by with and or any there this that these those it its about me my i you we us our have has had can "
            "could should would will shall may much many please tell show give list all some "
            "kya hai hain ka ki ke ko se me mein aur kab kaun kitna kitne kitni kaise kahan ye yeh iss is "
            "kay ahe aahe ahet aahet cha chi che la ani aani kiti kon kontya konta konti kase kasa kuthe kevha hya ya madhe "
            "क्या है हैं का की के को से में और कब कौन कितना कितने कितनी कैसे कहाँ यह ये इस "
            "काय आहे आहेत चा ची चे ला आणि किती कोण कोणत्या कोणता कोणती कसे कसा कुठे केव्हा या हा ही हे मध्ये".split())

KINDS = ("overview", "followup", "broad", "specific")


@dataclass
class Intent:
    kind: str
    reason: str  # in words, for the "why this route" panel
    focus: str | None = None  # the question without filler, searched as an extra view
    content_words: int = 0

    def as_dict(self) -> dict:
        return {"kind": self.kind, "reason": self.reason, "focus": self.focus}


def content_words(text: str) -> list[str]:
    # \w alone would cut Devanagari words at their vowel signs
    words = re.findall(r"[\w\u0900-\u097F]+", text.lower())
    return [w for w in words if w not in _STOP]


def focus_of(question: str) -> str | None:
    """The question without phrases that only point at the file; None if nothing changes."""
    out = re.sub(r"\s+", " ", _FILLER.sub(" ", question)).strip(" ?.!,।")
    if not content_words(out) or out.lower() == question.strip(" ?.!,।").lower():
        return None
    return out


def is_overview(question: str) -> bool:
    q = re.sub(r"\s+", " ", question.strip().lower())
    if _ASKS_ITEM.search(q):
        return False
    return any(re.search(p, q) for p in _OVERVIEW) or any(re.search(p, q) for p in _OVERVIEW_DEVA)


def classify(question: str, has_history: bool = False) -> Intent:
    words = content_words(question)
    n = len(words)
    focus = focus_of(question)
    has_number = bool(re.search(r"[0-9०-९]{2,}", question))
    if has_history and not has_number and (
            _FOLLOWUP_START.search(question) and n <= 5 or (_PRONOUN.search(question) and n <= 5) or n == 0):
        return Intent("followup", "It leans on the previous question.", focus, n)
    if is_overview(question):
        return Intent("overview", "It asks about the document as a whole.", focus, n)
    if not has_number and (n <= 2 or (_REFERS_TO_DOC.search(question) and n <= 6)):
        return Intent("broad", "It is short or general, so no single passage reads like its answer.", focus, n)
    return Intent("specific", "It asks for something specific.", focus, n)
