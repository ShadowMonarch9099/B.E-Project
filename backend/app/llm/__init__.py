"""Answer providers. SAKSHYA_LLM_PROVIDER picks one:

- "local" (default since 2026-12-31): the model on this computer; no question or passage is sent to an API;
- "auto": the local model unless SAKSHYA_LOCAL_LLM=off, then the OpenAI-compatible chain (Groq, OpenRouter, NVIDIA NIM, in the order
  SAKSHYA_LLM_ORDER) when any of their keys is set; otherwise Claude if ANTHROPIC_API_KEY is set;
  otherwise the chain, which explains how to add a key.
- "chain", or one of "groq" / "openrouter" / "nvidia" alone;
- "anthropic": the Claude API with its citations feature;
- "fake": the scripted provider used by the tests.
"""

import os
from functools import lru_cache

from .base import AnswerProvider


@lru_cache(maxsize=1)
def get_provider() -> AnswerProvider:
    name = os.environ.get("SAKSHYA_LLM_PROVIDER", "local")
    if name == "auto":
        from .anthropic_provider import key_configured
        from .openai_compat import PRESETS, local_on

        if not local_on() and not any(os.environ.get(p.key_env) for p in PRESETS.values()) and key_configured():
            name = "anthropic"
        else:
            name = "chain"
    if name == "anthropic":
        from .anthropic_provider import AnthropicProvider

        return AnthropicProvider()
    if name == "chain":
        from .openai_compat import ChainProvider

        return ChainProvider()
    if name in ("local", "groq", "openrouter", "nvidia"):
        from .openai_compat import ChainProvider

        return ChainProvider(name)
    if name == "fake":  # tests only
        from .fake import FakeProvider

        return FakeProvider()
    raise ValueError(f"Unknown SAKSHYA_LLM_PROVIDER: {name}")
