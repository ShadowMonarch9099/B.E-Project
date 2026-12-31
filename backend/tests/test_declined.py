"""Replies that only say the document does not hold the answer are shown as "not found"."""

import pytest

from app.answer.declined import lacks_the_value, says_not_stated


@pytest.mark.parametrize("text", [
    "The provided passages do not mention the exact bank fee.",
    "The document doesn't state when the scheme ends.",
    "The fee is not specified in the document.",
    "There is no information about the fee in the passages.",
    "OEE फॉर्म की फीस कितनी है, यह दस्तावेज़ों में नहीं बताया गया है.",
    "दस्तावेज़ों में इस राशि का उल्लेख नहीं है।",
    "प्रदान केलेल्या कागदपत्रांमध्ये संपर्क क्रमांक नमूद केलेला नाही.",
    "Dokumenton mein iske baare mein koi jaankari nahi hai.",
])
def test_not_stated(text):
    assert says_not_stated(text)


@pytest.mark.parametrize("text", [
    "The fee is Rs. 500.",
    "No fee will be refunded after 12 September.",
    "Applicants who do not submit the documents will not be admitted.",
    "Late applications are not accepted.",
    "१५ दिवसांनंतर हरकत स्वीकारली जाणार नाही.",
    "आवेदन शुल्क वापस नहीं किया जाएगा।",
    "Fees parat milnar nahi.",
])
def test_a_fact_with_not_in_it_is_an_answer(text):
    assert not says_not_stated(text)


@pytest.mark.parametrize("question, reply", [
    ("On what date is the public hearing?", 'The hearing is on a date given as "दिनांक ..../..../....".'),
    ("एकूण किती रक्कम शिल्लक आहे?", "रक्कम या कार्यालयाच्या खात्यावर शिल्लक आहे."),
    ("What is the fee?", "The requisite fee is paid online."),
])
def test_a_reply_without_the_figure_asked_for_is_no_answer(question, reply):
    assert lacks_the_value(question, reply)


@pytest.mark.parametrize("question, reply", [
    ("What is the fee?", "The fee is Rs. 500."),
    ("How much does the medicine cost?", "It is free."),
    ("किती दिवसात हरकत द्यावी?", "पंधरा दिवसात हरकत द्यावी."),
    ("When is the crop sown?", "After the first rain."),
    ("Which document is listed as number 12?", "Migration Certificate."),
    ("Who signs the order?", "The Collector signs it."),
])
def test_other_replies_are_kept(question, reply):
    assert not lacks_the_value(question, reply)
