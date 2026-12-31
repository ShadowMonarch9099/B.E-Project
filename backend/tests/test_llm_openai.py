"""The OpenAI-compatible providers (Groq, OpenRouter, NVIDIA NIM): [n] citation markers, the
fallback chain, finish reasons and provider selection. No network and no key: the client is
replaced by a scripted stream. The live smoke test runs only with a key and SAKSHYA_LIVE_LLM=1."""

import asyncio
import os
from dataclasses import replace
from types import SimpleNamespace

import pytest

from app import config  # noqa: F401  (loads backend/.env, so the live test sees the keys)
from app.answer.verify import verify
from app.llm import get_provider
from app.llm import openai_compat as oc
from app.llm.base import AnswerRequest, Passage, ProviderError, Turn

P1 = Passage(11, "gharkul.pdf · p. 1", "The scheme gives a house to families without one. It started in 2016.")
P2 = Passage(12, "gharkul.pdf · p. 2", "The annual income limit is three lakh rupees. Apply at the Gram Panchayat.")


def test_markers_become_per_sentence_citations():
    numbers = {1: 11, 2: 12}
    passages = {11: P1, 12: P2}
    segs = oc.parse_cited("The income limit is three lakh rupees [2]. The scheme started in 2016 [1][2].",
                          numbers, passages)
    assert [s.text.strip() for s in segs] == ["The income limit is three lakh rupees.", "The scheme started in 2016."]
    assert [c.chunk_id for c in segs[0].citations] == [12]
    assert [c.chunk_id for c in segs[1].citations] == [11, 12]
    assert segs[0].citations[0].cited_text.startswith("The annual income limit is three lakh rupees")
    # a marker after the full stop, a range, "passage n", and a number that was never given
    segs = oc.parse_cited("Apply at the Gram Panchayat. [2] It began in 2016 [passage 1]. Houses for all [1-2]. "
                          "Also a bonus [9].", numbers, passages)
    assert [[c.chunk_id for c in s.citations] for s in segs] == [[12], [11], [11, 12], []]


def test_uncited_sentences_are_removed_by_the_verifier():
    segs = oc.parse_cited("Here is what the documents say. The annual income limit is three lakh rupees [2].",
                          {1: 11, 2: 12}, {11: P1, 12: P2})
    v = verify(segs, {11: P1.text, 12: P2.text})
    assert [s.text for s in v.kept] == ["The annual income limit is three lakh rupees."]
    assert v.removed[0].reason == "no_citation"


def test_passages_are_numbered_across_turns():
    req = AnswerRequest("And where do I apply?", [P2], [Turn("What is the limit?", [P1, P2], "Three lakh.")])
    messages, numbers = oc.build_messages(req)
    assert numbers == {1: 11, 2: 12, 3: 12}
    assert messages[0]["role"] == "system" and "[n]" not in messages[0]["content"]
    assert "[1] (gharkul.pdf · p. 1)" in messages[1]["content"] and messages[2]["content"] == "Three lakh."
    assert "[3] (gharkul.pdf · p. 2)" in messages[3]["content"] and messages[3]["content"].endswith(
        "Question: And where do I apply?")


def test_the_local_model_gets_earlier_turns_as_text_without_their_passages():
    req = AnswerRequest("And where do I apply?", [P2], [Turn("What is the limit?", [P1, P2], "Three lakh.")],
                        guidance="Be brief.")
    messages, numbers = oc.build_messages(req, compact=True)
    assert numbers == {1: 12} and len(messages) == 2  # one passage, and no reply without a marker to copy
    text = messages[1]["content"]
    assert "Question: What is the limit?\nAnswer: Three lakh." in text
    assert text.index("[1] (") < text.index("Three lakh.") < text.index("Question: And where do I apply?") < text.index("Be brief.")
    alone = replace(req, follow_up=False)
    assert "Three lakh." not in oc.build_messages(alone, compact=True)[0][1]["content"]


def test_an_abbreviation_before_the_marker_keeps_one_full_stop():
    segs = oc.parse_cited("The area is 1327.74 sq.m. [1].", {1: 11}, {11: P1})
    assert "".join(s.text for s in segs) == "The area is 1327.74 sq.m." and segs[0].citations


def chunk(content=None, finish=None, usage=None, model="openai/gpt-oss-120b"):
    choices = [SimpleNamespace(delta=SimpleNamespace(content=content), finish_reason=finish)] if (
        content is not None or finish) else []
    return SimpleNamespace(model=model, usage=usage, choices=choices)


def scripted(provider, pieces, finish="stop"):
    async def gen():
        for p in pieces:
            yield chunk(p)
        yield chunk(finish=finish)
        yield chunk(usage=SimpleNamespace(prompt_tokens=900, completion_tokens=40, prompt_tokens_details=None))

    async def create(messages, with_usage):
        provider.sent = messages
        return gen()

    provider._create = create


def run(provider, request):
    async def go():
        deltas, result = [], None
        async for e in provider.stream(request):
            if e.kind == "delta":
                deltas.append(e.text)
            else:
                result = e.result
        return deltas, result

    return asyncio.run(go())


@pytest.fixture
def keys(monkeypatch):
    for p in oc.PRESETS.values():
        monkeypatch.setenv(p.key_env, "test-key-not-real")
    yield
    get_provider.cache_clear()


def test_a_streamed_answer_with_usage_and_think_block(keys):
    p = oc.OpenAICompatProvider(oc.PRESETS["groq"])
    scripted(p, ["<think>the user wants the limit</think>", "The annual income limit is ", "three lakh rupees [1]."])
    deltas, result = run(p, AnswerRequest("What is the annual income limit?", [P2]))
    assert "think" not in "".join(deltas)
    assert result.status == "complete" and result.model == "openai/gpt-oss-120b via Groq"
    assert result.text.strip() == "The annual income limit is three lakh rupees."
    assert result.segments[0].citations[0].chunk_id == 12
    assert result.usage == {"input_tokens": 900, "output_tokens": 40}


def test_length_and_content_filter_finish_reasons(keys):
    p = oc.OpenAICompatProvider(oc.PRESETS["nvidia"])
    scripted(p, ["The annual income limit is [1"], finish="length")
    assert run(p, AnswerRequest("q", [P2]))[1].status == "cut_short"
    scripted(p, ["I can"], finish="content_filter")
    result = run(p, AnswerRequest("q", [P2]))[1]
    assert result.status == "refused" and result.segments == []


def test_the_chain_falls_back_when_a_provider_fails_before_streaming(keys):
    chain = oc.ChainProvider("groq,openrouter")
    groq, router = chain.providers

    async def rate_limited(messages, with_usage):
        raise oc.openai.RateLimitError("slow down", response=_response(429), body=None)

    groq._create = rate_limited
    scripted(router, ["The annual income limit is three lakh rupees [1]."])
    _, result = run(chain, AnswerRequest("q", [P2]))
    assert result.fallback_used and result.model.endswith("via OpenRouter")
    assert result.usage["failed_over"] == ["Groq: rate_limited"]


def test_the_chain_reports_every_failure(keys):
    chain = oc.ChainProvider("groq,nvidia")

    async def missing_model(messages, with_usage):
        raise oc.openai.NotFoundError("no such model", response=_response(404), body=None)

    for p in chain.providers:
        p._create = missing_model
    with pytest.raises(ProviderError) as info:
        run(chain, AnswerRequest("q", [P2]))
    assert info.value.code == "not_found" and "Also tried: Groq: not_found" in info.value.message
    assert "test-key-not-real" not in info.value.message


def test_without_keys_the_chain_explains_the_setup(monkeypatch):
    for p in oc.PRESETS.values():
        monkeypatch.delenv(p.key_env, raising=False)
    monkeypatch.setenv("SAKSHYA_LOCAL_LLM", "off")
    with pytest.raises(ProviderError) as info:
        run(oc.ChainProvider(), AnswerRequest("q", [P2]))
    assert info.value.code == "not_configured" and "GROQ_API_KEY" in info.value.message


def test_answers_stay_on_this_computer_even_when_api_keys_are_set(monkeypatch):
    monkeypatch.delenv("SAKSHYA_LLM_PROVIDER", raising=False)
    monkeypatch.delenv("SAKSHYA_LOCAL_LLM", raising=False)
    monkeypatch.setenv("GROQ_API_KEY", "test-key-not-real")
    get_provider.cache_clear()
    provider = get_provider()
    assert [p.name for p in provider.providers] == ["local"] and provider.status()["local"] is True
    assert provider.status()["configured"] is True
    get_provider.cache_clear()


def test_a_passage_title_in_the_answer_is_its_citation():
    numbers, passages = {1: 11, 2: 12}, {11: P1, 12: P2}
    for text in (f"({P1.title}) The limit is three lakh rupees.", f"The limit is three lakh rupees ({P1.title}).",
                 f"[1] {P1.title} The limit is three lakh rupees."):
        segs = oc.parse_cited(oc.titles_to_markers(text, numbers, passages), numbers, passages)
        assert [c.chunk_id for s in segs for c in s.citations] == [11] and ".pdf" not in "".join(s.text for s in segs)


def test_auto_selection(monkeypatch):
    for p in oc.PRESETS.values():
        monkeypatch.delenv(p.key_env, raising=False)
    monkeypatch.setenv("SAKSHYA_LOCAL_LLM", "off")
    monkeypatch.setenv("SAKSHYA_LLM_PROVIDER", "auto")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test-not-a-real-key")
    get_provider.cache_clear()
    assert get_provider().name == "anthropic"
    monkeypatch.setenv("NVIDIA_API_KEY", "test-key-not-real")
    get_provider.cache_clear()
    provider = get_provider()
    assert provider.name == "chain" and provider.status()["provider"] == "NVIDIA NIM"
    assert "test-key-not-real" not in str(provider.status())
    get_provider.cache_clear()


def _response(code):
    import httpx

    return httpx.Response(code, request=httpx.Request("POST", "https://example.invalid/v1/chat/completions"))


# ---------- live smoke test: needs a key and SAKSHYA_LIVE_LLM=1 (free tiers cost nothing) ----------

LIVE = os.environ.get("SAKSHYA_LIVE_LLM") == "1" and any(os.environ.get(p.key_env) for p in oc.PRESETS.values())


@pytest.mark.skipif(not LIVE, reason="set SAKSHYA_LIVE_LLM=1 and a provider key to call the real API")
def test_live_answer_cites_its_passage():
    chain = oc.ChainProvider()
    _, result = run(chain, AnswerRequest("What is the annual income limit?", [P1, P2]))
    assert result.status == "complete"
    assert any(c.chunk_id == 12 for s in result.segments for c in s.citations)
    assert "three lakh" in result.text.lower() or "3" in result.text


def test_answer_language_and_rewrite_parsing():
    req = AnswerRequest("What is the limit?", [P2], answer_language="Answer in English.")
    messages, _ = oc.build_messages(req)
    assert messages[-1]["content"].endswith("Question: What is the limit?\n\nAnswer in English.")
    assert oc.parse_numbered("Here you go:\n1. First.\n2) Second.", 2) == ["First.", "Second."]
    assert oc.parse_numbered("1. Only one.", 2) is None


@pytest.mark.parametrize("text,said,cited", [
    ("The scheme started in 2016【1】【2】.", "The scheme started in 2016.", [11, 12]),
    ("The scheme started in 2016【1†L3-5】.", "The scheme started in 2016.", [11]),
    ("The scheme started in 2016 [1", "The scheme started in 2016", []),  # cut off: asked for once more
    ("The scheme started in 2016 [", "The scheme started in 2016", []),
])
def test_other_citation_styles(text, said, cited):
    passages = {11: Passage(11, "f.pdf · p. 1", "The scheme started in 2016."), 12: Passage(12, "f.pdf · p. 2", "x")}
    (seg,) = oc.parse_cited(text, {1: 11, 2: 12}, passages)
    assert seg.text.strip() == said and [c.chunk_id for c in seg.citations] == cited
