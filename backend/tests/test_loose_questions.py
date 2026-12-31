"""Loose questions: intent rules, rewriting, overviews, suggestions and the second search.

The questions in INTENTS marked (log) were typed by real users; the app refused most of them
before this existed (query_logs, October-December 2026).
"""

import asyncio
import json

import pytest
from fastapi.testclient import TestClient

from app.db import QueryLog, session_scope
from app.llm import get_provider
from app.llm.base import AnswerResult, Citation, Segment
from app.main import app
from app.retrieval import overview as ov
from app.retrieval import rewrite as rw
from app.retrieval.intent import classify
from tests.helpers import native_pdf
from tests.test_answer import ask

INTENTS = [
    ("what is this document about", "overview"),  # (log)
    ("iss document me kya hai", "overview"),  # (log)
    ("what is mentioned in this document", "overview"),  # (log)
    ("iss document ka main topic kya hai", "overview"),  # (log)
    ("document madhla sashan nirnay kay aahe", "overview"),  # (log)
    ("या दस्तऐवजात काय आहे?", "overview"),
    ("यह दस्तावेज़ किस बारे में है?", "overview"),
    ("summarize", "overview"),
    ("what skills are mentioned in this document", "broad"),  # (log)
    ("what is the title", "broad"),  # (log)
    ("fees", "broad"),
    ("important dates", "broad"),
    ("What area of C.T.S. No. 20806 at Shahapur is to be acquired for the playground?", "specific"),
    ("आयुष्मान भारत कार्ड बनवाने के लिए कौन से दस्तावेज़ चाहिए?", "specific"),
    ("Who won the cricket world cup in 2011?", "specific"),
]


@pytest.mark.parametrize("question,kind", INTENTS)
def test_intent(question, kind):
    assert classify(question).kind == kind


def test_follow_ups_need_an_earlier_question():
    for q in ("and for girls?", "why?", "what about the second one", "who signed it"):
        assert classify(q, has_history=True).kind == "followup", q
        assert classify(q, has_history=False).kind != "followup", q
    assert classify("When is the last date to apply for the scheme?", has_history=True).kind == "specific"


def test_filler_is_dropped_from_the_searched_words():
    assert classify("what skills are mentioned in this document").focus == "what skills"
    assert classify("fees").focus is None


def test_rewrite_replies_are_parsed_defensively():
    good = 'Sure: {"question": "What is the fee?", "queries": ["application fee", "शुल्क", "fees"]}'
    out = rw.parse(good, "fees")
    assert out.question == "What is the fee?" and out.queries == ["What is the fee?", "application fee", "शुल्क"]
    assert rw.parse("no json here", "fees") is None
    assert rw.parse('{"question": 3, "queries": "x"}', "fees") is None
    assert rw.parse('{"question": "Fees?", "queries": []}', "fees").question is None  # nothing new to show


def test_overview_samples_the_whole_document_in_order():
    import numpy as np

    chunks = [(i, 5 if i == 9 else 100) for i in range(40)]
    vecs = {i: np.array([1.0, 0.0]) if i % 7 == 0 else np.array([0.0, 1.0]) for i in range(40)}
    ids = ov.pick(chunks, vecs, 8)
    assert len(ids) == 8 and ids == sorted(ids) and ids[:2] == [0, 1] and ids[-1] >= 32
    assert ov.pick(chunks[:5], vecs, 8) == [0, 1, 2, 3, 4]


# ---------- end to end ----------

FILLER = "The department records the usual administrative arrangements for the district offices. " * 12
PAGES = [f"Government scheme for rural housing. {FILLER}",
         f"The Tahsildar shall verify every acknowledgement slip. {FILLER}",
         f"A security deposit of 7500 rupees is payable. {FILLER}",
         f"Meetings are held every quarter. {FILLER}", FILLER, FILLER, FILLER, FILLER]


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


@pytest.fixture(scope="module")
def doc_id(client):
    r = client.post("/api/documents", files={"file": ("housing.pdf", native_pdf(PAGES), "application/pdf")})
    return r.json()["document"]["id"]


@pytest.fixture()
def fake():
    p = get_provider()
    for x in (p.script, p.requests, p.completions, p.prompts):
        x.clear()
    return p


def start(client, doc_id):
    return client.post("/api/conversations", json={"doc_id": doc_id}).json()["id"]


def test_an_overview_question_is_answered_without_searching(client, doc_id, fake):
    events = dict(ask(client, start(client, doc_id), "what is this document about"))
    assert events["answer"]["status"] == "complete" and events["retrieval"]["route"] == "overview"
    pages = [p.title for p in fake.requests[-1].passages]
    assert pages[0].endswith("p. 1") and pages[-1].endswith("p. 8")
    assert "document as a whole" in fake.requests[-1].guidance
    assert fake.prompts == []  # no rewriting call was paid for


def test_a_clear_question_is_not_rewritten(client, doc_id, fake):
    events = dict(ask(client, start(client, doc_id), "What security deposit in rupees is payable?"))
    assert events["answer"]["status"] == "complete" and fake.prompts == []
    assert events["answer"]["payload"]["understanding"]["understood"] is None


def test_a_weak_search_is_repeated_with_other_wordings(client, doc_id, fake):
    fake.completions.append(json.dumps({"question": "How much money must be paid at the start?",
                                        "queries": ["security deposit payable rupees"]}))
    events = ask(client, start(client, doc_id), "How much cash upfront before joining begins?")
    assert {"stage": "rephrasing"} in [d for e, d in events if e == "status"]
    answer = dict(events)["answer"]
    u = answer["payload"]["understanding"]
    assert answer["status"] == "complete" and u["understood"] == "How much money must be paid at the start?"
    assert "security deposit payable rupees" in u["searched"]
    assert fake.requests[-1].question == "How much cash upfront before joining begins?"  # as typed
    assert fake.requests[-1].passages[0].title.endswith("p. 3")
    with session_scope() as s:
        row = s.get(QueryLog, dict(events)["done"]["query_log_id"])
        assert row.features["understanding"]["first_score"] < 0.15


def test_an_unrelated_question_is_still_refused_after_rewriting(client, doc_id, fake):
    fake.completions.append(json.dumps({"question": None, "queries": ["cricket world cup winner"]}))
    answer = dict(ask(client, start(client, doc_id), "Who won the cricket world cup in 2011?"))["answer"]
    assert answer["status"] == "abstained" and fake.requests == []
    assert answer["payload"]["suggestions"][0] == "What is this document about?"


def test_a_follow_up_is_completed_from_the_conversation(client, doc_id, fake):
    conv = start(client, doc_id)
    ask(client, conv, "What security deposit in rupees is payable?")
    fake.completions.append(json.dumps({"question": "Who shall verify the acknowledgement slip?", "queries": []}))
    answer = dict(ask(client, conv, "and who checks it?"))["answer"]
    assert answer["payload"]["understanding"]["kind"] == "followup"
    assert "What security deposit" in fake.prompts[-1]
    assert answer["payload"]["sentences"][0]["citations"][0]["page_no"] == 2


def test_spelling_is_corrected_from_the_document(client, doc_id):
    assert rw.correct_spelling("who checks the acknowlwdgement slip", [doc_id]) == "who checks the acknowledgement slip"
    assert rw.correct_spelling("who checks the slip", [doc_id]) is None


def test_the_model_saying_no_is_an_abstention_not_a_withheld_answer(client, doc_id, fake):
    fake.script.append(AnswerResult([Segment("The documents do not say.", [])], "complete", "stop", "fake"))
    p = dict(ask(client, start(client, doc_id), "what hobbies are mentioned in this document"))["answer"]["payload"]
    assert p["kind"] == "abstain" and p["unsupported"] is False
    fake.script.append(AnswerResult([Segment("The deposit is 9999 rupees.", [Citation(fake.requests[-1].passages[0].chunk_id, "")])],
                                    "complete", "stop", "fake"))
    p = dict(ask(client, start(client, doc_id), "what deposit is mentioned in this document"))["answer"]["payload"]
    assert p["kind"] == "abstain" and p["unsupported"] is True  # a wrong figure was caught


def test_an_answer_without_any_marker_is_asked_for_once_more(client, doc_id, fake):
    bare = AnswerResult([Segment("It is a hostel handbook. It lists the fees.", [])], "complete", "stop", "fake")
    fake.script = [bare]  # the second time, the scripted provider cites its passage
    msg = dict(ask(client, start(client, doc_id), "what is this document about"))["answer"]
    assert msg["payload"]["kind"] == "answer" and msg["payload"]["sentences"][0]["citations"]
    assert len(fake.requests) == 2 and "End every sentence" in fake.requests[1].guidance


def test_a_reply_cut_off_before_its_marker_is_asked_for_once_more(client, doc_id, fake):
    fake.script = [AnswerResult([Segment("The deposit is 3000 rupees", [])], "complete", "stop", "fake")]
    msg = dict(ask(client, start(client, doc_id), "What security deposit in rupees is payable?"))["answer"]
    assert msg["payload"]["kind"] == "answer" and len(fake.requests) == 2


def test_an_unusable_rewrite_is_asked_for_once_more(client, doc_id, fake):
    fake.completions = ["sorry", '{"question": null, "queries": ["zebra crossing"]}']
    ask(client, start(client, doc_id), "Who invented quantum chromodynamics lagrangians?")
    assert len(fake.prompts) == 2


def test_all_documents_can_be_searched_at_once(client, doc_id, fake):
    client.post("/api/documents", files={"file": ("canteen.pdf", native_pdf(["The canteen serves lunch at noon. " * 9]),
                                                  "application/pdf")})
    conv = start(client, None)
    answer = dict(ask(client, conv, "When does the canteen serve lunch?"))["answer"]
    assert answer["payload"]["sentences"][0]["citations"][0]["filename"] == "canteen.pdf"
    listed = client.get("/api/conversations", params={"all_documents": True}).json()["conversations"]
    assert conv in [c["id"] for c in listed] and all(c["doc_id"] is None for c in listed)


def test_suggestions_come_from_the_text(client, doc_id):
    one = client.get("/api/search/suggestions", params={"doc_id": doc_id}).json()["suggestions"]
    assert one[0] == "What is this document about?" and "What amounts are mentioned, and what are they for?" in one
    assert "Who is eligible?" not in one  # the document says nothing about eligibility


# ---------- the local model ----------

def test_the_local_model_comes_first_and_needs_no_key(monkeypatch):
    from app.llm import openai_compat as oc

    for p in oc.PRESETS.values():
        monkeypatch.delenv(p.key_env, raising=False)
    monkeypatch.delenv("SAKSHYA_LLM_ORDER", raising=False)
    monkeypatch.setenv("SAKSHYA_LOCAL_LLM", "off")
    assert oc.ChainProvider().status()["configured"] is False
    monkeypatch.setenv("SAKSHYA_LOCAL_LLM", "on")
    monkeypatch.setenv("GROQ_API_KEY", "test-key-not-real")
    chain = oc.ChainProvider()
    assert [p.name for p in chain.configured()] == ["local", "groq"]
    assert chain.status()["local"] is True and chain.configured()[0].client().api_key == "local"
    assert oc.ChainProvider("local").configured()[0].name == "local" and len(oc.ChainProvider("local").providers) == 1


def test_a_stopped_local_model_says_what_to_do(monkeypatch):
    import dataclasses

    from app.llm import openai_compat as oc

    monkeypatch.setenv("SAKSHYA_LOCAL_LLM", "on")
    provider = oc.OpenAICompatProvider(oc.LOCAL)
    provider._client = oc.openai.AsyncOpenAI(api_key="local", base_url="http://127.0.0.1:9/v1", timeout=5, max_retries=0)
    assert asyncio.run(provider.complete("s", "u")) is None
    err = provider._error(oc.openai.APIConnectionError(request=None))
    assert err.code == "connection" and "Start Sakshya again" in err.message
    assert dataclasses.is_dataclass(oc.LOCAL)


def test_reranker_scores_a_pair_only_once():
    import threading
    from collections import OrderedDict

    from app.ml.reranker import CrossEncoderReranker

    r = CrossEncoderReranker.__new__(CrossEncoderReranker)
    r._cache, r._lock, calls = OrderedDict(), threading.Lock(), []

    def compute(query, passages):
        calls.append(list(passages))
        return [len(p) / 10 for p in passages]

    r._compute = compute
    assert r.score("q", ["ccc", "a", "ccc"]) == [0.3, 0.1, 0.3]
    assert r.score("q", ["a", "bb"]) == [0.1, 0.2]
    assert r.score("other", ["a"]) == [0.1]
    assert calls == [["a", "ccc"], ["bb"], ["a"]]


def test_suggestions_follow_the_askers_language(client, doc_id, monkeypatch):
    from types import SimpleNamespace

    from app.ml import langid
    from app.retrieval import query
    from app.retrieval.suggest import suggest

    monkeypatch.setattr(query, "MODELS_ON", True)
    said = {"khana kitne ka hai": ("hi", True), "किंमत किती आहे": ("mr", False), "thali price": ("en", True)}
    monkeypatch.setattr(langid, "get_langid", lambda: SimpleNamespace(
        identify=lambda t: SimpleNamespace(lang=said[t][0], romanized=said[t][1])))
    assert suggest([doc_id], like="khana kitne ka hai")[0] == "Is document me kya hai?"
    assert suggest([doc_id], like="किंमत किती आहे")[0] == "हा दस्तऐवज कशाबद्दल आहे?"
    assert suggest([doc_id], like="thali price")[0] == "What is this document about?"
    assert suggest(None, like="khana kitne ka hai")[0].startswith("Ye documents")
