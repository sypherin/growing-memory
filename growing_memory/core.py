"""growing-memory — an application-layer implementation of Memory Caching
(Behrouz et al., 2026, arXiv:2602.24281) as a drop-in long-term memory for any
LLM app.

The paper's idea, at the architecture level: split a sequence into segments,
cache a *compressed* checkpoint of each segment, and let the model retrieve the
relevant checkpoints instead of either keeping everything (Transformer, O(L^2))
or forgetting (RNN, fixed memory). This library applies the same idea at the
application layer — no model surgery, works with the models you already use:

    segment  →  compress to a checkpoint (LLM summary + embedding)  →  store
    recall   →  embed the query  →  return the most relevant checkpoints

So your chatbot remembers across months, and your prompt stays small.

    from growing_memory import MemoryCache
    mc = MemoryCache(llm=my_llm, embed=my_embedder)   # see adapters.py
    mc.add(long_conversation_or_doc)                  # caches checkpoints
    context = mc.recall("what did we decide on pricing?", k=5)
    # ...drop `context` into your next prompt.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Callable, Optional

from .backends import SqliteStore


# An LLM is any callable: (prompt:str) -> str   (used to compress segments).
LLMFn = Callable[[str], str]
# An embedder is any callable: (text:str) -> list[float]   (used for retrieval).
EmbedFn = Callable[[str], "list[float]"]

_SUMMARY_PROMPT = (
    "Compress the following passage into a dense factual checkpoint that "
    "preserves names, numbers, decisions, and any detail someone might later "
    "need to recall. 2-4 sentences, no preamble.\n\nPASSAGE:\n{seg}\n\nCHECKPOINT:"
)


@dataclass
class Checkpoint:
    id: int
    text: str            # the compressed summary
    raw: str             # the original segment (kept for full fidelity recall)
    embedding: list      # vector of the summary
    n: int               # segment index
    ts: float
    meta: dict = field(default_factory=dict)


def _cosine(a, b) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a)) or 1.0
    nb = math.sqrt(sum(y * y for y in b)) or 1.0
    return dot / (na * nb)


import re as _re

def _keywords(s: str) -> set:
    # content tokens: words >=3 chars + ALL numbers (codes/IDs are the needles)
    toks = _re.findall(r"[a-z0-9]+", s.lower())
    return {t for t in toks if len(t) >= 3 or t.isdigit()}


def _lexical(qtok: set, text: str) -> float:
    """Fraction of the query's keywords present in the segment — a cheap BM25-ish
    signal. Exact IDs/numbers in the query that appear in the segment score high."""
    if not qtok:
        return 0.0
    ttok = _keywords(text)
    return len(qtok & ttok) / len(qtok)


def segment(text: str, max_chars: int = 1200, overlap: int = 120) -> "list[str]":
    """Split text into segments on paragraph/sentence boundaries, ~max_chars each.
    Overlap carries a little context across the cut so nothing is orphaned."""
    text = text.strip()
    if len(text) <= max_chars:
        return [text] if text else []
    # prefer paragraph breaks, fall back to sentences, then hard cut
    units, buf = [], ""
    for para in text.replace("\r", "").split("\n"):
        if len(buf) + len(para) + 1 <= max_chars:
            buf = (buf + "\n" + para).strip()
        else:
            if buf:
                units.append(buf)
            if len(para) <= max_chars:
                buf = para
            else:  # a giant paragraph — split by sentence-ish
                cur = ""
                for sent in _split_sentences(para):
                    if len(cur) + len(sent) + 1 <= max_chars:
                        cur = (cur + " " + sent).strip()
                    else:
                        if cur:
                            units.append(cur)
                        cur = sent
                buf = cur
    if buf:
        units.append(buf)
    if overlap:  # prepend a tail of the previous unit to each
        out = []
        for i, u in enumerate(units):
            if i and overlap:
                tail = units[i - 1][-overlap:]
                out.append((tail + " … " + u).strip())
            else:
                out.append(u)
        return out
    return units


def _split_sentences(p: str) -> "list[str]":
    out, cur = [], ""
    for ch in p:
        cur += ch
        if ch in ".!?\n" and len(cur) > 1:
            out.append(cur.strip())
            cur = ""
    if cur.strip():
        out.append(cur.strip())
    return out


class MemoryCache:
    """Growing, cheap long-term memory for an LLM app.

    Parameters
    ----------
    llm     : (prompt)->str         compresses each segment into a checkpoint.
    embed   : (text)->list[float]   embeds checkpoints/queries for retrieval.
    db      : path to a sqlite file (default ':memory:'-style file 'memory.db').
    namespace : isolate memories per user/conversation/agent.
    max_chars : segment size (the "checkpoint interval" of the paper).
    """

    def __init__(
        self,
        llm: Optional[LLMFn] = None,
        embed: Optional[EmbedFn] = None,
        db: str = "memory.db",
        namespace: str = "default",
        max_chars: int = 1200,
        overlap: int = 120,
    ):
        if embed is None:
            raise ValueError("growing-memory needs an `embed` function — see adapters.py")
        self.llm = llm
        self.embed = embed
        self.max_chars = max_chars
        self.overlap = overlap
        self.namespace = namespace
        self.store = SqliteStore(db)

    # -- write path -------------------------------------------------------
    def add(self, text: str, meta: Optional[dict] = None) -> "list[int]":
        """Segment `text`, compress each segment to a checkpoint, embed + store.
        Returns the ids of the checkpoints created."""
        ids = []
        n0 = self.store.count(self.namespace)
        for i, seg in enumerate(segment(text, self.max_chars, self.overlap)):
            summary = self._compress(seg)
            # Embed the SUMMARY + RAW together: the summary gives semantic recall,
            # the raw keeps exact tokens (IDs, codes, names) findable. Embedding
            # only the compressed summary was the cause of missed needles.
            vec = self.embed(f"{summary}\n{seg}")
            cid = self.store.add(
                namespace=self.namespace, text=summary, raw=seg,
                embedding=vec, n=n0 + i, ts=time.time(), meta=meta or {},
            )
            ids.append(cid)
        return ids

    def _compress(self, seg: str) -> str:
        if self.llm is None:        # no LLM → store the raw segment as its own checkpoint
            return seg
        try:
            out = self.llm(_SUMMARY_PROMPT.format(seg=seg)).strip()
            return out or seg
        except Exception:
            return seg              # never lose a memory to a flaky LLM call

    # -- read path --------------------------------------------------------
    def recall(self, query: str, k: int = 5, with_raw: bool = False,
               alpha: float = 0.5) -> "list[dict]":
        """Return the `k` checkpoints most relevant to `query`, best first.
        This is the paper's "selective" retrieval — only the relevant cached
        memories are pulled in, keeping the prompt small.

        Hybrid score = alpha * semantic(cosine) + (1-alpha) * lexical(keyword
        overlap on the raw segment). The lexical term is what rescues exact-token
        needles (IDs, codes, vault numbers) that pure embeddings miss.
        """
        qv = self.embed(query)
        qtok = _keywords(query)
        cps = list(self.store.all(self.namespace))
        # IDF over the cached checkpoints: a query token that appears in FEW
        # checkpoints (an ID, a code, a vault number) is the needle and must
        # dominate; a token in every checkpoint ("vault", "access") is useless.
        df = {}
        cp_toks = []
        for cp in cps:
            tk = _keywords(cp.get("raw") or cp["text"])
            cp_toks.append(tk)
            for t in tk:
                df[t] = df.get(t, 0) + 1
        nN = len(cps) or 1
        idf = lambda t: math.log((nN + 1) / (df.get(t, 0) + 0.5))
        q_idf = sum(idf(t) for t in qtok) or 1.0
        scored = []
        for cp, tk in zip(cps, cp_toks):
            sem = _cosine(qv, cp["embedding"])
            lex = sum(idf(t) for t in (qtok & tk)) / q_idf   # IDF-weighted overlap
            scored.append((alpha * sem + (1 - alpha) * lex, cp))
        scored.sort(key=lambda x: x[0], reverse=True)
        out = []
        for score, cp in scored[:k]:
            item = {"score": round(score, 4), "text": cp["text"], "n": cp["n"], "meta": cp["meta"]}
            if with_raw:
                item["raw"] = cp["raw"]
            out.append(item)
        return out

    def context(self, query: str, k: int = 5, header: str = "Relevant memory:") -> str:
        """Convenience: a ready-to-paste prompt block of the top-k memories."""
        hits = self.recall(query, k)
        if not hits:
            return ""
        lines = [header] + [f"- {h['text']}" for h in hits]
        return "\n".join(lines)

    def stats(self) -> dict:
        return {"namespace": self.namespace, "checkpoints": self.store.count(self.namespace)}
