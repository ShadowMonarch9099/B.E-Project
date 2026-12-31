"""python -m app.llm models: the chat models each configured key can use (no answer is generated,
nothing is billed). python -m app.llm status: the provider the app will use.
python -m app.llm serve: run the local model (plan section 7.3) with llama.cpp."""

import asyncio
import json
import os
import subprocess
import sys

from .. import config  # noqa: F401  (loads backend/.env)
from . import get_provider
from .openai_compat import PRESETS, OpenAICompatProvider


async def models(filter_text: str | None) -> None:
    for preset in PRESETS.values():
        p = OpenAICompatProvider(preset)
        if not p.configured():
            print(f"{preset.label}: no key ({preset.key_env} is not set)")
            continue
        try:
            page = await p.client().models.list()
            ids = sorted(m.id for m in page.data)
        except Exception as exc:  # show the failure, never the key
            print(f"{preset.label}: could not list models ({type(exc).__name__})")
            continue
        shown = [i for i in ids if not filter_text or filter_text.lower() in i.lower()]
        mark = "available" if p.model in ids else "NOT in the list"
        print(f"{preset.label}: {len(ids)} models; configured model {p.model} is {mark}")
        for i in shown:
            print(f"  {i}")


CONTEXT = os.environ.get("SAKSHYA_LOCAL_CONTEXT", "12288")  # tokens: passages, history and answer


def server_command(model, port: int = 8081) -> list[str]:
    """llama-server for one .gguf. Thinking is off: a laptop cannot spare minutes of hidden reasoning."""
    binary = next((p for p in (config.MODEL_DIR / "llama.cpp").rglob("llama-server*")
                   if p.name in ("llama-server", "llama-server.exe")), None)
    if binary is None or model is None:
        sys.exit(f"The local model is not installed: put llama.cpp in {config.MODEL_DIR / 'llama.cpp'} and a .gguf "
                 f"model in {config.MODEL_DIR / 'llm'} (see the README, \"The answer model\").")
    threads = os.environ.get("SAKSHYA_LOCAL_THREADS") or str(max(2, (os.cpu_count() or 4) - 4))
    return [str(binary), "-m", str(model), "--host", "127.0.0.1", "--port", str(port), "-c", CONTEXT, "-np", "1",
            # Reading the passages is most of the wait and uses every core; writing gains nothing from more.
            "-t", threads, "-tb", str(os.cpu_count() or int(threads)), "--alias", model.stem, "--reasoning", "off", "--no-webui",
            # llama.cpp keeps up to 8 GB of earlier prompts in memory by default; each question has new passages.
            "--cache-ram", "0", "--ctx-checkpoints", "1"]


def serve() -> None:
    """llama-server on 127.0.0.1:8081 with the .gguf in <models>/llm whose file name holds SAKSHYA_LOCAL_GGUF. Unset:
    Gemma 4 E4B, which declines unanswerable questions best, or else the first file. Downloads: README."""
    files = sorted((config.MODEL_DIR / "llm").glob("*.gguf"))
    want = os.environ.get("SAKSHYA_LOCAL_GGUF", "").lower()
    model = next((p for p in files if (want or "e4b") in p.name.lower()), None)
    if model is None and not want and files:
        model = files[0]
    cmd = server_command(model)
    print(f"Serving {model.name} on http://127.0.0.1:8081", flush=True)
    sys.exit(subprocess.call(cmd))


def main() -> None:
    cmd = sys.argv[1] if len(sys.argv) > 1 else "status"
    if cmd == "models":
        asyncio.run(models(sys.argv[2] if len(sys.argv) > 2 else None))
    elif cmd == "status":
        print(json.dumps(get_provider().status(), indent=2))
    elif cmd == "serve":
        serve()
    else:
        sys.exit("usage: python -m app.llm [status | models [filter] | serve]")


if __name__ == "__main__":
    main()
