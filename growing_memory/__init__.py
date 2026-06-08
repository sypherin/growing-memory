"""growing-memory — drop-in long-term memory for LLM apps, inspired by
Memory Caching (Behrouz et al., 2026, arXiv:2602.24281)."""
from .core import MemoryCache, segment, Checkpoint
from .adapters import (
    openai_chat,
    openai_embed,
    sentence_transformer_embed,
    hashing_embed,
)

__version__ = "0.1.0"
__all__ = [
    "MemoryCache", "segment", "Checkpoint",
    "openai_chat", "openai_embed", "sentence_transformer_embed", "hashing_embed",
]
