"""Does a passage support a sentence? A pretrained multilingual entailment (NLI) model, used as it is.

MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7 (MIT, 558 MB). It was trained on Hindi but not on
Marathi (plan section 11), so app/answer/doubt.py also asks it in English. How well that works is measured by
`python -m eval claims run`.
"""

import logging
import os
import threading

from .loading import load_once

log = logging.getLogger("sakshya.nli")

NLI_MODEL = os.environ.get("SAKSHYA_NLI_MODEL", "MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7")
DOUBT_ON = os.environ.get("SAKSHYA_DOUBT", "on") != "off" and os.environ.get("SAKSHYA_QUERY_MODELS", "on") != "off"
HF_FILES = ["*.json", "model.safetensors", "spm.model"]


class NliModel:
    def __init__(self, name: str = NLI_MODEL) -> None:
        import torch
        from huggingface_hub import snapshot_download
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        path = snapshot_download(name, allow_patterns=HF_FILES)
        self.name = name
        self.tokenizer = AutoTokenizer.from_pretrained(path)
        self.model = AutoModelForSequenceClassification.from_pretrained(path).float().eval()  # stored as float16: 15x slower on a CPU
        labels = {v.lower(): int(k) for k, v in self.model.config.id2label.items()}
        self.entail = labels["entailment"]
        self._torch = torch
        self._lock = threading.Lock()

    def entailment(self, pairs: list[tuple[str, str]]) -> list[float]:
        """P(entailment) for each (premise, hypothesis) pair."""
        torch = self._torch
        out: list[float] = []
        with self._lock, torch.inference_mode():
            order = sorted(range(len(pairs)), key=lambda k: len(pairs[k][0]) + len(pairs[k][1]))  # less padding
            out = [0.0] * len(pairs)
            for i in range(0, len(order), 8):
                batch = [pairs[k] for k in order[i:i + 8]]
                enc = self.tokenizer([p for p, _ in batch], [h for _, h in batch], truncation="only_first",
                                     max_length=512, padding=True, return_tensors="pt")
                probs = self.model(**enc).logits.softmax(-1)[:, self.entail]
                for k, p in zip(order[i:i + 8], probs.tolist()):
                    out[k] = p
        return out


@load_once
def get_nli() -> NliModel:
    log.info("Loading %s", NLI_MODEL)
    return NliModel()


def status() -> dict:
    return {"enabled": DOUBT_ON, "model": NLI_MODEL,
            "loaded": get_nli.cache_info().currsize > 0}
