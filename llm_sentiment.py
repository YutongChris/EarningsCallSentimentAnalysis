"""
llm_sentiment.py
================
Zero-shot sentiment from an open instruction-tuned LLM (default: Qwen/Qwen3-1.7B).

No generation: the prompt ends where the one-word answer would start, and we read
the next-token probabilities of "positive" / "negative" / "neutral" (summing the
usual spelling variants). That gives a calibrated 3-way distribution per chunk in a
single forward pass, and the scorer is deterministic.

Earnings-call sentences are scored in chunks of `chunk_size` consecutive sentences
(more context, ~8x fewer forward passes); every sentence gets its chunk's
probabilities. ec_pipeline calls the scorer once per speaker block, so a chunk never
mixes management and analyst text.

Bigger models (e.g. Qwen3-4B / 8B) are a one-line change but need a GPU.
"""
from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
import torch

LABELS = ("positive", "negative", "neutral")


def _best_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class LLMSentimentScorer:
    SYSTEM = "You are an equity research analyst. You answer with exactly one word."
    USER = ("Here is an excerpt from a company's quarterly earnings call.\n\n"
            "\"\"\"\n{text}\n\"\"\"\n\n"
            "For the company's business outlook, is the tone of this excerpt positive, negative, or neutral? "
            "Answer with exactly one word: positive, negative, or neutral.")

    def __init__(self, model_name: str = "Qwen/Qwen3-1.7B", device: Optional[str] = None,
                 chunk_size: int = 8, batch_size: int = 8, max_chars: int = 2500,
                 tokenizer=None, model=None):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.device = device or _best_device()
        self.tok = tokenizer or AutoTokenizer.from_pretrained(model_name)
        self.tok.padding_side = "left"
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        if model is None:
            dtype = torch.float16 if self.device in ("cuda", "mps") else torch.float32
            model = AutoModelForCausalLM.from_pretrained(model_name, dtype=dtype)
        self.model = model.to(self.device).eval()
        self.chunk_size, self.batch_size, self.max_chars = chunk_size, batch_size, max_chars
        self.name = model_name
        # token ids of each label's spelling variants (first sub-token)
        self.label_ids = []
        for w in LABELS:
            ids = set()
            for v in (w, " " + w, w.capitalize(), " " + w.capitalize()):
                t = self.tok.encode(v, add_special_tokens=False)
                if t:
                    ids.add(t[0])
            self.label_ids.append(sorted(ids))
        firsts = [set(x) for x in self.label_ids]
        assert not (firsts[0] & firsts[1]) and not (firsts[0] & firsts[2]) and not (firsts[1] & firsts[2]), \
            "label words share a first token; change LABELS"
        print(f"LLM scorer {model_name} on {self.device}")

    def _prompt(self, text: str) -> str:
        msgs = [{"role": "system", "content": self.SYSTEM},
                {"role": "user", "content": self.USER.format(text=text[: self.max_chars])}]
        try:   # Qwen3: switch off the thinking block so the answer word comes first
            return self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                                enable_thinking=False)
        except TypeError:
            return self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    @torch.no_grad()
    def score_texts(self, texts: Sequence[str]) -> np.ndarray:
        """(n,3) probabilities [pos, neg, neu] renormalised over the three label words."""
        out = []
        for i in range(0, len(texts), self.batch_size):
            prompts = [self._prompt(t) for t in texts[i:i + self.batch_size]]
            enc = self.tok(prompts, return_tensors="pt", padding=True).to(self.device)
            logits = self.model(**enc).logits[:, -1, :].float()          # left padding -> last = next token
            logp = torch.log_softmax(logits, dim=-1)
            lab = torch.stack([torch.logsumexp(logp[:, ids], dim=-1) for ids in self.label_ids], dim=-1)
            out.append(torch.softmax(lab, dim=-1).cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, 3))

    def __call__(self, sentences: Sequence[str]) -> np.ndarray:
        n = len(sentences)
        if n == 0:
            return np.zeros((0, 3))
        bounds = [(s, min(s + self.chunk_size, n)) for s in range(0, n, self.chunk_size)]
        probs = self.score_texts([" ".join(sentences[a:b]) for a, b in bounds])
        res = np.zeros((n, 3))
        for (a, b), p in zip(bounds, probs):
            res[a:b] = p
        return res
