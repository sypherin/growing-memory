"""Quickstart: cache a long document into checkpoints, then recall the relevant
bits for a query — keeping your prompt small.

Run:  python examples/quickstart.py
Needs:  pip install sentence-transformers   (the local default embedder)
        and an OpenAI-compatible LLM for compression (or pass llm=None to skip).
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from growing_memory import MemoryCache, sentence_transformer_embed, openai_chat

# A long, rambling "conversation history" — pretend this is months of chat.
HISTORY = """
Day 1: Kicked off the project with Acme Corp. Their main pain is delivery-order
processing — staff hand-key 300 paper DOs a day into SAP. Budget signalled ~SGD
40k for a pilot. Primary contact is Mei Ling (ops director), cc Raymond (IT).

Day 3: Raymond raised a hard requirement — data cannot leave their premises,
PDPA + their own client NDAs. So cloud OCR is out; it has to be on-prem.

Day 8: Demoed a local pipeline. Mei Ling loved that supplier names auto-match to
their master list. Raymond wants it to run on a box they own, not a subscription.

Day 12: Pricing discussion. They balked at per-document pricing. Settled
direction: fixed-price pilot of SGD 38k, 6-week delivery, then a SGD 3k/month
support retainer. Need to send the formal quote by Friday.

Day 15: Mei Ling mentioned their sister company, Beacon Logistics, has the same
DO problem and she'd intro us if the pilot goes well.

Day 20: Raymond asked about the hardware — we proposed a mini PC with 128GB
unified memory running the models locally. He was happy it's a one-time capex.
"""

QUESTIONS = [
    "what was the agreed pricing?",
    "why can't we use cloud OCR for Acme?",
    "any referral opportunities?",
    "what hardware did we propose?",
]


def main():
    embed = sentence_transformer_embed("all-MiniLM-L6-v2")
    # compression via a local llama-server; set to None to store raw segments.
    llm = None
    base = os.environ.get("GM_LLM_BASE")  # e.g. http://localhost:8001/v1
    if base:
        llm = openai_chat(base, os.environ.get("GM_LLM_MODEL", "local"))

    mc = MemoryCache(llm=llm, embed=embed, db="/tmp/gm_demo.db", namespace="acme",
                     max_chars=400)
    # fresh run
    import os as _os
    if _os.path.exists("/tmp/gm_demo.db"):
        _os.remove("/tmp/gm_demo.db")
    mc = MemoryCache(llm=llm, embed=embed, db="/tmp/gm_demo.db", namespace="acme", max_chars=400)

    ids = mc.add(HISTORY)
    print(f"cached {len(ids)} checkpoints from {len(HISTORY)} chars\n")

    for q in QUESTIONS:
        hits = mc.recall(q, k=2)
        print(f"Q: {q}")
        for h in hits:
            print(f"   [{h['score']}] {h['text'][:110]}")
        print()


if __name__ == "__main__":
    main()
