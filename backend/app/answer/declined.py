"""Does a reply only say that the documents do not hold the answer? Then the app shows "not found" instead.

The answer model is told to say so when the passages do not answer, and it sometimes puts a passage number on that
sentence or adds a related fact after it. Either would be shown as an answer. A sentence counts only when it names
the document (or the information) and says that something is not stated there: "no fee will be refunded" is a fact.
"""

import re
import unicodedata

_EN_DOC = r"(?:documents?|passages?|excerpts?|sources?|texts?|pages?|context|information)"
_EN_SAID = (r"(?:mention|state|specif(?:y|ied)|provide|say|contain|give|given|include|indicate|answer|list|found|find|"
            r"available|present|stated|mentioned|provided|included|indicated|listed)")
_HI_DOC = r"(?:दस्तावेज|डॉक्यूमेंट|अंश|पाठ|गद्यांश|अनुच्छेद|परिच्छेद|जानकारी|पृष्ठ|स्रोत)"
_MR_DOC = r"(?:दस्तऐवज|दस्तावेज|कागदपत्र|उतार|परिच्छेद|मजकूर|मजकुर|माहिती|पृष्ठ|स्रोत)"
_RO_DOC = r"(?:do[ck]\w*ment\w*|dast[ae]+v[ae]+[zj]\w*|passage\w*|ka+gadpatr\w*|ja+nka+ri|ma+hiti\w*)"
_PATTERNS = [
    rf"\b{_EN_DOC}\b.{{0,60}}\b(?:do|does|did|is|are|was|were)(?:\s+not|n['’]t)\s+(?:\w+\s+){{0,2}}{_EN_SAID}\b",
    rf"\b(?:is|are|was|were)(?:\s+not|n['’]t)\s+(?:\w+\s+){{0,2}}{_EN_SAID}\b.{{0,30}}\b{_EN_DOC}\b",
    rf"\bno\s+(?:\w+\s+){{0,2}}(?:information|mention)\b.{{0,120}}\b{_EN_DOC}\b",
    rf"{_HI_DOC}.*(?:उल्लेख|जानकारी|विवरण|उत्तर|उपलब्ध|दी गई|दिया गया|बताया गया|बताई गई|निर्दिष्ट|स्पष्ट|मौजूद)\S*\s+(?:\S+\s+)?नहीं",
    rf"{_HI_DOC}.*नहीं\s+(?:दी|दिया|दिए|बताया|बताई|बताते|मिल\S*|किया गया|है|हैं)(?=[\s।.,|]|$)",
    rf"{_MR_DOC}.*(?:नमूद|उल्लेख|माहिती|दिलेल\S*|दिली|दिला|दिले|उपलब्ध|आढळ\S*|सांगितल\S*|स्पष्ट|उत्तर|केलेल\S*|केला|केली|केले|मिळत)\s+(?:\S+\s+)?नाही",
    rf"\b{_RO_DOC}\b.*\b(?:nahi|nahin|nahee|naahi)\b",
]
_RE = re.compile("|".join(f"(?:{p})" for p in _PATTERNS), re.IGNORECASE)


def says_not_stated(sentence: str) -> bool:
    return bool(_RE.search(re.sub(r"\s+", " ", unicodedata.normalize("NFC", sentence).replace("\u093c", ""))))


# Questions that only a figure or a date answers. "When" is left out: "after the harvest" answers it.
_ASKS_VALUE = re.compile(
    r"\bhow (?:much|many)\b|\b(?:what|which)\b.{0,40}\b(?:amount|date|fee|area|percentage)\b|"
    r"\b(?:kiti|kitn[aeiy]+|rakkam|kitni)\b|किती|कितन[ाीे]|रक्कम|राशि|तारीख|तिथि|दिनांक", re.IGNORECASE)
_VALUE = re.compile(
    r"[0-9०-९]|\b(?:one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|fifteen|twenty|thirty|hundred|"
    r"thousand|once|twice|half|all|every|daily|weekly|monthly|no|not|none|never|free|zero|single|both|"
    r"ek|har|don|do|teen|tin|char|paach|pach|nahi|nahin|muft|mofat|sab|sagle)\b|"
    r"(?<!\S)(?:एक|दो|दोन|तीन|चार|पांच|पाँच|पाच|छह|सहा|सात|आठ|नौ|नऊ|दस|दहा|पंद्रह|पंधरा|बीस|वीस|तीस|सौ|शंभर|हजार|हर|"
    r"प्रत्येक|दर|सभी|सर्व|नहीं|नाही|मुफ्त|मोफत|निःशुल्क|नि:शुल्क|शून्य|आधा|अर्धा|दोनों|दोन्ही|रोज|दररोज)", re.IGNORECASE)
_BLANK = re.compile(r"[.…_]{4,}|…")


def lacks_the_value(question: str, reply: str) -> bool:
    """The question asks for a figure or a date and the reply gives none, or only copies a blank left on the page
    ("dated ..../..../...."). Such a reply repeats the question, so it is no answer."""
    if not _ASKS_VALUE.search(unicodedata.normalize("NFC", question)):
        return False
    if _BLANK.search(reply):
        return not re.search(r"[0-9०-९]{2,}", reply)
    return not _VALUE.search(unicodedata.normalize("NFC", reply))
