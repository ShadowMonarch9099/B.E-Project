"""Answers from OpenAI-compatible chat APIs: Groq, OpenRouter and NVIDIA NIM (decision log,
2026-10-03, second entry).

- The official `openai` Python SDK (AsyncOpenAI) pointed at each provider's base URL; answers
  are streamed (`stream=True`) and token usage is requested in the last chunk.
- Keys come from the environment: GROQ_API_KEY, OPENROUTER_API_KEY, NVIDIA_API_KEY (put them in
  backend/.env, which is gitignored). They are never logged and never sent to the browser.
- Models are set per provider (SAKSHYA_GROQ_MODEL, SAKSHYA_OPENROUTER_MODEL, SAKSHYA_NVIDIA_MODEL);
  `python -m app.llm models` lists what each key can use.
- These APIs have no citations feature, so the passages are numbered in the user message and the
  model ends each sentence with the numbers it relies on ("... 3 lakh rupees [2]."). The markers
  are parsed back into per-sentence citations; the verifier (app/answer/verify.py) then removes
  any sentence that cites nothing, exactly as for the Claude provider.
- The chain (SAKSHYA_LLM_ORDER, default groq,openrouter,nvidia) tries each provider that has a key;
  if one fails before it has streamed any text (rate limit, outage, bad model name, no credit),
  the next one answers and the answer says which provider served it.
- finish_reason is checked: "length" -> cut short, "content_filter" -> a polite "cannot answer".
- Earlier turns are replayed append-only, so providers with automatic prefix caching can reuse them.
- Reasoning models (e.g. gpt-oss) return their reasoning in a separate field, which is ignored;
  a <think>...</think> block inside the content is stripped too.
"""

import logging
import os
import re
from collections.abc import AsyncIterator
from dataclasses import dataclass

import openai

from ..ingest.chunking import sentence_spans
from .base import AnswerEvent, AnswerRequest, AnswerResult, Citation, Passage, ProviderError, Segment
from .prompts import SYSTEM_PROMPT_NUMBERED

log = logging.getLogger("sakshya.llm")

MAX_TOKENS = int(os.environ.get("SAKSHYA_LLM_MAX_TOKENS", "4096"))  # reasoning tokens count too
LOCAL_MAX_TOKENS = 900
TEMPERATURE = float(os.environ.get("SAKSHYA_LLM_TEMPERATURE", "0.2"))
REASONING_EFFORT = os.environ.get("SAKSHYA_LLM_REASONING_EFFORT") or None  # e.g. "low" for gpt-oss
# One attempt per provider: the chain is the retry. A provider that hangs (seen on NVIDIA NIM for
# models it lists but does not serve) then delays the next one by TIMEOUT_S, not twice that.
TIMEOUT_S = float(os.environ.get("SAKSHYA_LLM_TIMEOUT", "45"))
RETRIES = int(os.environ.get("SAKSHYA_LLM_RETRIES", "0"))


@dataclass(frozen=True)
class Preset:
    name: str
    label: str
    base_url: str
    key_env: str
    model_env: str
    default_model: str
    headers: tuple = ()
    timeout_s: float | None = None  # None: TIMEOUT_S
    extra: tuple = ()  # request fields the API adds to OpenAI's, as (name, value) pairs


# A model on this computer: llama.cpp's server (`python -m app.llm serve`) or anything else that
# speaks the same API (Ollama: SAKSHYA_LOCAL_URL=http://127.0.0.1:11434/v1). It is the default, needs no key, and nothing leaves the machine while it answers. A laptop CPU
# reads the passages slowly, hence the long timeout; a server that is not running fails at once.
LOCAL = Preset("local", "this computer", os.environ.get("SAKSHYA_LOCAL_URL", "http://127.0.0.1:8081/v1"), "",
               "SAKSHYA_LOCAL_MODEL",
               "gemma-4-e2b-it" if "e2b" in os.environ.get("SAKSHYA_LOCAL_GGUF", "").lower() else "gemma-4-e4b-it",
               timeout_s=float(os.environ.get("SAKSHYA_LOCAL_TIMEOUT", "240")))


def local_on() -> bool:
    return os.environ.get("SAKSHYA_LOCAL_LLM", "on").strip().lower() in {"1", "on", "true", "yes"}


PRESETS = {p.name: p for p in [
    Preset("groq", "Groq", "https://api.groq.com/openai/v1", "GROQ_API_KEY", "SAKSHYA_GROQ_MODEL",
           "openai/gpt-oss-120b"),
    Preset("openrouter", "OpenRouter", "https://openrouter.ai/api/v1", "OPENROUTER_API_KEY",
           "SAKSHYA_OPENROUTER_MODEL", "openai/gpt-oss-120b", (("X-Title", "Sakshya"),)),
    Preset("nvidia", "NVIDIA NIM", "https://integrate.api.nvidia.com/v1", "NVIDIA_API_KEY",
           "SAKSHYA_NVIDIA_MODEL", "nvidia/nemotron-3-ultra-550b-a55b",
           # gpt-oss-20b was withdrawn there (410, 2026-12-31). With thinking on, Nemotron can spend the
           # whole reply on reasoning.
           extra=(("chat_template_kwargs", {"enable_thinking": False}),)),
]}
DEFAULT_ORDER = "groq,openrouter,nvidia"
ALL_PRESETS = {**PRESETS, "local": LOCAL}

SETUP_HINT = ("Answers are not set up yet. Set SAKSHYA_LOCAL_LLM=on to use the one on this computer, or add an API key for Groq, OpenRouter or NVIDIA NIM: GROQ_API_KEY, "
              "OPENROUTER_API_KEY and/or NVIDIA_API_KEY in backend/.env (see backend/.env.example) and "
              "SAKSHYA_LLM_PROVIDER=auto, then restart the backend. Search and the document viewer work without either.")

# "[2]", "[1][4]", "[1, 3]", "[2-3]", "[passage 2]"; leading spaces go with the marker.
# gpt-oss also writes "【2】" and "【2†L3-5】", and a host sometimes cuts the reply inside the last
# marker ("... [7", "... ["): unread, these made correct answers look uncited and they were withheld.
_NUMS = r"(?:passages?|source|p\.?)?\s*\d+(?:\s*(?:,|;|–|-|and)\s*\d+)*"
_MARKER = re.compile(rf"\s*(?:\[\s*{_NUMS}\s*\]|【\s*{_NUMS}\s*(?:†[^】]*)?】)+|\s*[\[【]\s*(?:\d+\s*)?$",
                     re.IGNORECASE)
_THINK = re.compile(r"<think>.*?(?:</think>|$)", re.DOTALL)
_WORDS = re.compile(r"[^\W_]+", re.UNICODE)


def passage_block(n: int, p: Passage) -> str:
    head = f"[{n}] ({p.title})"
    if p.context:
        head += f" Note: {p.context}"
    return f"{head}\n{p.text}"


EARLIER_CHARS = 400  # of an earlier answer, when only its text is repeated


def build_messages(request: AnswerRequest, compact: bool = False) -> tuple[list[dict], dict[int, int]]:
    """The chat messages, and passage number -> chunk id. Passages are numbered across the
    whole conversation (turn 1: 1-6, turn 2: 7-12, ...) so earlier turns never change.

    `compact`, for the model on this computer: earlier turns are repeated as text above the question, without their
    passages. Reading those again took about 15 s per follow-up. Stored answers also carry no passage numbers, and
    a small model that sees them as its own replies stops writing numbers itself, so right answers were withheld.
    A question that stands on its own is sent alone: next to the last answer, the model avoided repeating it and
    replied with something else (the price asked twice came back as opening hours)."""
    messages: list[dict] = [{"role": "system", "content": SYSTEM_PROMPT_NUMBERED}]
    numbers: dict[int, int] = {}

    def user_turn(question: str, passages: list[Passage]) -> dict:
        blocks = []
        for p in passages:
            n = len(numbers) + 1
            numbers[n] = p.chunk_id
            blocks.append(passage_block(n, p))
        return {"role": "user", "content": "Passages:\n\n" + "\n\n".join(blocks) + f"\n\nQuestion: {question}"}

    for turn in ([] if compact else request.history):
        messages.append(user_turn(turn.question, turn.passages))
        messages.append({"role": "assistant", "content": turn.answer})
    last = user_turn(request.question, request.passages)
    if compact and request.history and request.follow_up:
        earlier = "\n".join(f"Question: {t.question}\nAnswer: {t.answer[:EARLIER_CHARS]}" for t in request.history)
        head, _, _ = last["content"].rpartition("\n\nQuestion: ")
        last["content"] = (f"{head}\n\nEarlier in this conversation (to understand the question; do not cite it):\n{earlier}"
                           f"\n\nQuestion: {request.question}")
    if request.closing():
        last["content"] += "\n\n" + request.closing()
    messages.append(last)
    return messages, numbers


def _expand(marker: str) -> list[int]:
    out: list[int] = []
    for group in re.findall(r"[\[【]([^\]】]*)[\]】]", marker):  # a marker cut short ("[1") is not trusted
        for a, b in re.findall(r"(\d+)\s*(?:[–-]\s*(\d+))?", group):
            lo, hi = int(a), int(b or a)
            out.extend(range(lo, min(hi, lo + 20) + 1) if hi >= lo else [lo])
    return out


def _best_sentence(passage: str, sentence: str) -> str:
    """The passage sentence that shares most words with the answer sentence (shown as the cited text)."""
    want = set(w.lower() for w in _WORDS.findall(sentence))
    best, best_n = passage[:200], -1
    spans = [(m.start(), m.end()) for m in re.finditer(r"[^\n]+", passage)] if " | " in passage else sentence_spans(passage)
    for s, e in spans:  # in a rebuilt table, the row
        n = len(want & set(w.lower() for w in _WORDS.findall(passage[s:e])))
        if n > best_n:
            best, best_n = passage[s:e], n
    return best


def strip_reasoning(text: str) -> str:
    return _THINK.sub("", text).lstrip()


def titles_to_markers(text: str, numbers: dict[int, int], passages: dict[int, Passage]) -> str:
    """"(gr-08.pdf · p. 5)" or "[2] gr-08.pdf · p. 5" -> "[2]". The small model sometimes names its source by the
    passage's title; read as text, the digits in it made the number check delete a correct sentence."""
    for n, cid in numbers.items():
        title = passages[cid].title if cid in passages else None
        if title:
            t = re.escape(title)
            text = re.sub(rf"\[{n}\]\s*\(?{t}\)?|\(\s*(?:\[{n}\]\s*)?{t}\s*\)|{t}", f"[{n}]", text)
    # A marker in front of its sentence belongs to that sentence, not to the one before.
    return re.sub(r"(?m)^\s*((?:\[\d+\]\s*)+)(?=\S)(.+?)\s*$", lambda m: f"{m[2]} {m[1].strip()}", text)


def parse_cited(text: str, numbers: dict[int, int], passages: dict[int, Passage]) -> list[Segment]:
    """Answer text with [n] markers -> one segment per sentence, carrying the citations of the
    markers inside it (or right after its full stop). Markers are removed from the text."""
    clean, marks, pos = "", [], 0
    for m in _MARKER.finditer(text):
        clean += text[pos:m.start()]
        marks.append((len(clean), _expand(re.sub(r"†[^】]*", "", m.group()))))
        pos = m.end()
        if clean.endswith(".") and re.match(r"\.(?!\.)", text[pos:]):  # "1327.74 sq.m. [1]." needs one full stop
            pos += 1
    clean += text[pos:]
    spans, offset = [], 0
    for line in clean.split("\n"):
        spans.extend(sentence_spans(line, offset))
        offset += len(line) + 1
    if not spans:
        return [Segment(clean, [])] if clean.strip() else []
    cited: list[list[int]] = [[] for _ in spans]
    for at, nums in marks:
        i = max([k for k, (s, _) in enumerate(spans) if s <= at] or [0])
        cited[i].extend(n for n in nums if n in numbers and n not in cited[i])
    segments, prev = [], 0
    for k, (s, e) in enumerate(spans):
        end = spans[k + 1][0] if k + 1 < len(spans) else len(clean)
        body = clean[prev:end]
        sentence = clean[s:e]
        cits = [Citation(numbers[n], _best_sentence(passages[numbers[n]].text, sentence)) for n in cited[k]
                if numbers[n] in passages]
        segments.append(Segment(body, cits))
        prev = end
    return segments


REWRITE_PROMPT = ("You rewrite sentences as instructed. Keep every number, name, date and ID exactly as "
                  "written. Add nothing and leave nothing out. Reply with exactly one numbered line per "
                  "sentence, in the same order (1. ..., 2. ...), and nothing else.")
_NUMBERED = re.compile(r"^\s*(\d+)[.)]\s*(.*\S)\s*$")


def parse_numbered(text: str, n: int) -> list[str] | None:
    """Lines "1. ..." to "n. ..." of a reply, in order; None unless all n are there."""
    lines: dict[int, str] = {}
    for line in strip_reasoning(text).splitlines():
        m = _NUMBERED.match(line)
        if m:
            lines.setdefault(int(m.group(1)), m.group(2))
    return [lines[i] for i in range(1, n + 1)] if all(i in lines for i in range(1, n + 1)) else None


class OpenAICompatProvider:
    def __init__(self, preset: Preset, model: str | None = None) -> None:
        self.preset = preset
        self.name = preset.name
        self.model = model or os.environ.get(preset.model_env) or preset.default_model
        self._client: openai.AsyncOpenAI | None = None

    def configured(self) -> bool:
        return local_on() if self.preset is LOCAL else bool(os.environ.get(self.preset.key_env))

    def status(self) -> dict:
        return {"provider": self.preset.label, "configured": self.configured(), "model": self.model,
                "local": self.preset is LOCAL}

    def client(self) -> openai.AsyncOpenAI:
        if self._client is None:
            self._client = openai.AsyncOpenAI(api_key=os.environ.get(self.preset.key_env) if self.preset.key_env else "local",
                                              base_url=self.preset.base_url,
                                              timeout=self.preset.timeout_s or TIMEOUT_S, max_retries=RETRIES,
                                              default_headers=dict(self.preset.headers) or None)
        return self._client

    def _error(self, exc: Exception) -> ProviderError:
        who = f"{self.preset.label} ({self.model})"
        if isinstance(exc, openai.AuthenticationError):
            return ProviderError("auth", f"{self.preset.label} rejected the API key. Check {self.preset.key_env} "
                                         "in backend/.env and restart the backend.")
        if isinstance(exc, openai.PermissionDeniedError):
            return ProviderError("permission", f"This {self.preset.label} key may not use {self.model}.")
        if isinstance(exc, openai.NotFoundError):
            return ProviderError("not_found", f"{self.preset.label} does not offer the model {self.model}. Set "
                                              f"{self.preset.model_env} (see `python -m app.llm models`).")
        if isinstance(exc, openai.RateLimitError):
            return ProviderError("rate_limited", f"{who} is rate-limited right now. Please retry in a minute.")
        if isinstance(exc, openai.APIStatusError):
            if exc.status_code == 402:
                return ProviderError("payment", f"{self.preset.label} reports no credit left for {self.model}.")
            if exc.status_code >= 500:
                return ProviderError("busy", f"{who} is unavailable right now ({exc.status_code}).")
            return ProviderError("api_error", f"{who} returned an error ({exc.status_code}).")
        if isinstance(exc, openai.APIConnectionError) and self.preset is LOCAL:
            return ProviderError("connection", "The part of Sakshya that writes answers is not running. Start Sakshya "
                                               "again, wait a minute, and ask once more.")
        if isinstance(exc, openai.APIConnectionError):
            return ProviderError("connection", f"Could not reach {self.preset.label}. Check the internet connection.")
        return ProviderError("api_error", f"{who} failed: {type(exc).__name__}")

    async def rewrite(self, sentences: list[str], instruction: str) -> tuple[list[str], str] | None:
        return await _rewrite(self, sentences, instruction) if self.configured() else None

    async def complete(self, system: str, user: str, max_tokens: int = 1000) -> tuple[str, str] | None:
        if not self.configured():
            return None
        try:
            r = await self.client().chat.completions.create(
                model=self.model, max_tokens=max_tokens, temperature=0.0, extra_body=dict(self.preset.extra) or None,
                messages=[{"role": "system", "content": system}, {"role": "user", "content": user}])
        except openai.OpenAIError as exc:
            log.warning("%s completion failed: %s", self.preset.label, type(exc).__name__)
            return None
        text = strip_reasoning(r.choices[0].message.content or "") if r.choices else ""
        return (text, f"{r.model or self.model} via {self.preset.label}") if text else None

    async def _create(self, messages: list[dict], with_usage: bool):
        kwargs = dict(model=self.model, messages=messages, stream=True, max_tokens=MAX_TOKENS,
                      temperature=TEMPERATURE)
        if self.preset.name == "local":  # the same question gets the same answer; a loop stops early
            kwargs.update(temperature=0.0, max_tokens=min(MAX_TOKENS, LOCAL_MAX_TOKENS))
        if with_usage:
            kwargs["stream_options"] = {"include_usage": True}
        if REASONING_EFFORT:
            kwargs["reasoning_effort"] = REASONING_EFFORT
        if self.preset.extra:
            kwargs["extra_body"] = dict(self.preset.extra)
        return await self.client().chat.completions.create(**kwargs)

    async def stream(self, request: AnswerRequest) -> AsyncIterator[AnswerEvent]:
        if not self.configured():
            raise ProviderError("not_configured", SETUP_HINT)
        messages, numbers = build_messages(request, compact=self.preset is LOCAL)
        passages = {p.chunk_id: p for t in request.history for p in t.passages}
        passages.update({p.chunk_id: p for p in request.passages})
        text, finish, usage, served_model = "", None, {}, self.model
        in_think = False
        try:
            try:
                stream = await self._create(messages, with_usage=True)
            except openai.BadRequestError as exc:
                if "stream_options" not in str(exc):
                    raise
                stream = await self._create(messages, with_usage=False)  # a provider without usage-in-stream
            async for chunk in stream:
                served_model = chunk.model or served_model
                if chunk.usage:
                    u = chunk.usage
                    usage = {"input_tokens": u.prompt_tokens, "output_tokens": u.completion_tokens}
                    cached = getattr(getattr(u, "prompt_tokens_details", None), "cached_tokens", None)
                    if cached:
                        usage["cache_read_input_tokens"] = cached
                for choice in chunk.choices:
                    piece = choice.delta.content or ""
                    if choice.finish_reason:
                        finish = choice.finish_reason
                    if not piece:
                        continue
                    text += piece
                    if "<think>" in piece:
                        in_think = True
                    if in_think:
                        in_think = "</think>" not in piece
                        continue
                    yield AnswerEvent("delta", text=piece)
        except openai.OpenAIError as exc:
            log.warning("%s error: %s%s", self.preset.label, type(exc).__name__, " (start it with python -m app.llm serve)"
                        if self.preset is LOCAL and isinstance(exc, openai.APIConnectionError) else "")
            raise self._error(exc) from exc
        model_label = f"{served_model} via {self.preset.label}"
        if finish == "content_filter":
            result = AnswerResult([], "refused", finish, model_label, refusal_category="content_filter",
                                         usage=usage)
        else:
            segments = parse_cited(titles_to_markers(strip_reasoning(text), numbers, passages), numbers, passages)
            result = AnswerResult(segments, "cut_short" if finish == "length" else "complete", finish,
                                         model_label, usage=usage)
        yield AnswerEvent("result", result=result)


async def _rewrite(provider: "OpenAICompatProvider", sentences: list[str],
                   instruction: str) -> tuple[list[str], str] | None:
    body = "\n".join(f"{i}. {s}" for i, s in enumerate(sentences, start=1))
    try:
        r = await provider.client().chat.completions.create(
            model=provider.model, max_tokens=MAX_TOKENS, temperature=0.0,
            extra_body=dict(provider.preset.extra) or None,
            messages=[{"role": "system", "content": REWRITE_PROMPT},
                      {"role": "user", "content": f"{instruction}\n\n{body}"}])
    except openai.OpenAIError as exc:
        log.warning("%s rewrite failed: %s", provider.preset.label, type(exc).__name__)
        return None
    out = parse_numbered(r.choices[0].message.content or "", len(sentences)) if r.choices else None
    return (out, f"{r.model or provider.model} via {provider.preset.label}") if out else None


FALLBACK_CODES = {"rate_limited", "busy", "connection", "api_error", "not_found", "payment", "auth", "permission"}


class ChainProvider:
    """Each configured provider in turn; the next one answers when one fails before streaming."""

    name = "chain"

    def __init__(self, order: str | None = None) -> None:
        default = os.environ.get("SAKSHYA_LLM_ORDER") or ("local," if local_on() else "") + DEFAULT_ORDER
        names = [n.strip() for n in (order or default).split(",")
                 if n.strip()]
        unknown = [n for n in names if n not in ALL_PRESETS]
        if unknown:
            raise ValueError(f"Unknown provider(s) in SAKSHYA_LLM_ORDER: {', '.join(unknown)}")
        self.providers = [OpenAICompatProvider(ALL_PRESETS[n]) for n in names]

    def configured(self) -> list[OpenAICompatProvider]:
        return [p for p in self.providers if p.configured()]

    def status(self) -> dict:
        ready = self.configured()
        first = ready[0] if ready else (self.providers[0] if self.providers else None)
        return {"provider": first.preset.label if first else None, "configured": bool(ready),
                "model": first.model if first else None, "local": bool(first and first.preset is LOCAL),
                "chain": [p.status() for p in self.providers]}

    async def rewrite(self, sentences: list[str], instruction: str) -> tuple[list[str], str] | None:
        for provider in self.configured():
            out = await provider.rewrite(sentences, instruction)
            if out:
                return out
        return None

    async def complete(self, system: str, user: str, max_tokens: int = 1000) -> tuple[str, str] | None:
        for provider in self.configured():
            out = await provider.complete(system, user, max_tokens)
            if out:
                return out
        return None

    async def stream(self, request: AnswerRequest) -> AsyncIterator[AnswerEvent]:
        ready = self.configured()
        if not ready:
            raise ProviderError("not_configured", SETUP_HINT)
        failures: list[str] = []
        for i, provider in enumerate(ready):
            streamed = False
            try:
                async for event in provider.stream(request):
                    if event.kind == "delta":
                        streamed = True
                    elif event.kind == "result" and event.result is not None:
                        event.result.fallback_used = i > 0
                        if failures:
                            event.result.usage = {**event.result.usage, "failed_over": failures}
                    yield event
                return
            except ProviderError as exc:
                failures.append(f"{provider.preset.label}: {exc.code}")
                if streamed or exc.code not in FALLBACK_CODES or i == len(ready) - 1:
                    if len(failures) > 1:
                        raise ProviderError(exc.code, exc.message + " Also tried: "
                                            + "; ".join(failures[:-1]) + ".") from exc
                    raise
                log.info("%s failed (%s); trying the next provider", provider.preset.label, exc.code)
