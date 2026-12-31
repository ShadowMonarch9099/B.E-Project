"""Load the models in the background at startup, so the first question does not wait for them.

IndicLID's two FastText models alone take about 35 s to load on the team's laptop. The
server answers health checks and uploads while this runs; a question asked before it
finishes simply loads what it needs itself.
"""

import logging
import os
import threading
import time

log = logging.getLogger("sakshya.warmup")

_state: dict = {"started": False, "done": False, "loaded": [], "failed": {}}


def _use_retrieval() -> None:
    """Loading only reads the weights; the first call still sets up its kernels and dictionaries."""
    from ..answer.doubt import check
    from ..retrieval.query import analyse_query
    from .embedder import get_embedder
    from .reranker import get_reranker

    analysis = analyse_query("ha arj kasa karaycha")  # romanized Marathi: language, script and translation
    get_embedder().embed_queries([analysis.normalized])
    get_reranker().score("arj", ["अर्ज करण्याची पद्धत"])
    check(["अर्ज कसा करायचा?"], ["अर्ज ऑनलाइन करायचा आहे."], "mr", [[("अर्ज ऑनलाइन करावा.", None)]])


def _use_answer_model() -> None:
    """The local model reads its instructions once; llama.cpp then keeps them for the first question."""
    import asyncio

    from ..llm.openai_compat import LOCAL, OpenAICompatProvider, local_on
    from ..llm.prompts import SYSTEM_PROMPT_NUMBERED
    from ..llm import get_provider

    if not (local_on() and get_provider().status().get("local")):
        return

    async def once() -> None:
        for _ in range(60):  # start.bat starts it at the same moment as this
            if await OpenAICompatProvider(LOCAL).complete(SYSTEM_PROMPT_NUMBERED, "Reply with: ready", 5):
                _state["loaded"].append("answer model")
                return
            await asyncio.sleep(2)
        raise RuntimeError("the answer model on this computer is not running")

    asyncio.run(once())


def _load_all() -> None:
    from ..retrieval.query import MODELS_ON

    steps = [("embedder", "app.ml.embedder", "get_embedder"), ("reranker", "app.ml.reranker", "get_reranker")]
    if MODELS_ON:
        steps += [("langid", "app.ml.langid", "get_langid"), ("xlit", "app.ml.xlit", "get_xlit"),
                  ("translator", "app.ml.translate", "get_translator")]
    from .nli import DOUBT_ON

    if DOUBT_ON:
        steps.append(("nli", "app.ml.nli", "get_nli"))
    import importlib

    for name, module, fn in steps:
        t = time.perf_counter()
        try:
            getattr(importlib.import_module(module), fn)()
            _state["loaded"].append(name)
            log.info("Loaded %s in %.1fs", name, time.perf_counter() - t)
        except Exception as exc:  # a model that cannot load is reported in /api/health
            _state["failed"][name] = f"{type(exc).__name__}: {str(exc)[:200]}"
            log.warning("Could not load %s: %s", name, exc)
    t = time.perf_counter()
    try:  # the BM25 indexes over every chunk; built here so the first question does not wait 10-50 s
        from ..index.lexical import get_lexical_index

        get_lexical_index().current()
        _state["loaded"].append("lexical")
        log.info("Built the lexical index in %.1fs", time.perf_counter() - t)
    except Exception as exc:
        _state["failed"]["lexical"] = f"{type(exc).__name__}: {str(exc)[:200]}"
    for name, use in (("retrieval", _use_retrieval), ("answer model", _use_answer_model)):
        t = time.perf_counter()
        try:
            use()
            log.info("Ran the %s once in %.1fs", name, time.perf_counter() - t)
        except Exception as exc:
            _state["failed"][f"{name} (first use)"] = f"{type(exc).__name__}: {str(exc)[:200]}"
    _state["done"] = True


def start() -> None:
    if _state["started"] or os.environ.get("SAKSHYA_TEST_MODE") == "1":
        return
    _state["started"] = True
    threading.Thread(target=_load_all, name="model-warmup", daemon=True).start()


def status() -> dict:
    return {k: v for k, v in _state.items() if k != "started"}
