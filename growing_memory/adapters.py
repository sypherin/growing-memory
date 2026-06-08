"""Plug-in adapters for the two things growing-memory needs: an LLM (to compress
segments) and an embedder (to retrieve). Bring your own, or use these.

Everything is just a function — `llm(prompt)->str` and `embed(text)->list[float]`
— so you can wire in ANY provider in one line.
"""
from __future__ import annotations

import json
import urllib.request
from typing import Callable


def openai_chat(base_url: str, model: str, api_key: str = "", temperature: float = 0.2) -> Callable[[str], str]:
    """An LLM compressor backed by any OpenAI-compatible /v1/chat/completions
    endpoint — OpenAI, your local llama-server, vLLM, neo.altronis.sg, etc.
        llm = openai_chat("http://localhost:8001/v1", "my-model")
    """
    url = base_url.rstrip("/") + "/chat/completions"

    def _call(prompt: str) -> str:
        body = {"model": model, "temperature": temperature,
                "messages": [{"role": "user", "content": prompt}], "max_tokens": 256}
        req = urllib.request.Request(
            url, data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json",
                     **({"Authorization": f"Bearer {api_key}"} if api_key else {})})
        r = json.load(urllib.request.urlopen(req, timeout=60))
        return r["choices"][0]["message"]["content"]

    return _call


def openai_embed(base_url: str, model: str, api_key: str = "") -> Callable[[str], list]:
    """An embedder backed by any OpenAI-compatible /v1/embeddings endpoint."""
    url = base_url.rstrip("/") + "/embeddings"

    def _embed(text: str) -> list:
        body = {"model": model, "input": text}
        req = urllib.request.Request(
            url, data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json",
                     **({"Authorization": f"Bearer {api_key}"} if api_key else {})})
        r = json.load(urllib.request.urlopen(req, timeout=60))
        return r["data"][0]["embedding"]

    return _embed


def sentence_transformer_embed(model_name: str = "all-MiniLM-L6-v2") -> Callable[[str], list]:
    """A fully-local embedder (no API, runs on CPU). `pip install sentence-transformers`.
    The recommended default for a forked repo that should just work offline.
    """
    from sentence_transformers import SentenceTransformer  # lazy import
    _model = SentenceTransformer(model_name)

    def _embed(text: str) -> list:
        return _model.encode(text, normalize_embeddings=True).tolist()

    return _embed


def hashing_embed(dim: int = 256) -> Callable[[str], list]:
    """Zero-dependency fallback embedder (character-ngram hashing). Lower quality
    than a real model — fine for tests/demos so the repo runs with NOTHING
    installed; swap in sentence_transformer_embed or openai_embed for real use.
    """
    import hashlib

    def _embed(text: str) -> list:
        vec = [0.0] * dim
        t = text.lower()
        grams = [t[i:i + 3] for i in range(max(1, len(t) - 2))]
        for g in grams:
            h = int(hashlib.md5(g.encode()).hexdigest(), 16)
            vec[h % dim] += 1.0
        norm = sum(v * v for v in vec) ** 0.5 or 1.0
        return [v / norm for v in vec]

    return _embed
