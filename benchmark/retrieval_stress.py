"""Intensive retrieval validation — does growing-memory's selective recall hold
up at SCALE, across SEEDS, and on SEMANTIC (not just exact-ID) queries?

Measures retrieval recall@k DIRECTLY (is the gold checkpoint in the top-k pulled?)
— no LLM in the loop, so it runs thousands of trials cleanly and isolates the
retrieval, which is the whole claim. Reports mean ± std over seeds.

Two task types:
  exact   — query names the entity + asks for an exact ID/number (IDF's turf).
  semantic— query PARAPHRASES the fact with synonyms (no shared rare attribute
            token); only the embedding can find it. The honest hard case, and
            the one that mirrors real use ("what did we decide about X").
Both include DISTRACTORS: other segments on the same/similar topics that must NOT
be picked.

Run:  python benchmark/retrieval_stress.py
"""
import os, sys, random, statistics

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from growing_memory import MemoryCache, sentence_transformer_embed

EMBED_MODEL = os.environ.get("GM_EMBED", "all-MiniLM-L6-v2")
SEEDS = [int(x) for x in os.environ.get("GM_SEEDS", "0,1,2,3,4").split(",")]
SIZES = [int(x) for x in os.environ.get("GM_SIZES", "50,100,200").split(",")]
QUERIES = int(os.environ.get("GM_Q", "60"))
TOPK = int(os.environ.get("GM_TOPK", "4"))
WIN = int(os.environ.get("GM_WIN", "4"))

# realistic entities + a distinct fact each; query paraphrases the attribute.
ENTITIES = [
    "Project Falcon", "the Meridian contract", "the Q3 marketing budget",
    "the Helios payment gateway", "the Northwind merger", "the Aurora data centre",
    "the Riverside warehouse lease", "the Pinnacle mobile app", "the Sterling audit",
    "the Cobalt supplier deal", "the Vanguard pension plan", "the Onyx rebrand",
    "the Beacon logistics route", "the Summit pricing review", "the Atlas API",
    "the Crimson security patch", "the Delta hiring freeze", "the Echo product launch",
    "the Fairview clinic rollout", "the Granite construction permit",
]
# (segment phrasing, paraphrased-query phrasing) — synonym-shifted so semantic
# retrieval is required (the attribute words differ between segment and query).
FACT_TEMPLATES = [
    ("was delayed to {m} after a vendor missed a deadline",
     "got pushed back — when is {e} now expected to finish?"),
    ("came in 18% over the original cost estimate",
     "did {e} stay within its planned spend?"),
    ("was approved by the board on the second attempt",
     "did the directors sign off on {e}?"),
    ("stalled because legal flagged an indemnity clause",
     "what is holding up {e}?"),
    ("will be handled by the Singapore team going forward",
     "who is now responsible for {e}?"),
    ("was scrapped in favour of an off-the-shelf tool",
     "is {e} being built in-house?"),
    ("doubled its throughput after the caching change",
     "did performance improve for {e}?"),
    ("lost its main sponsor and is now at risk",
     "is {e} still funded?"),
]
MONTHS = ["March", "April", "May", "June", "July", "September"]
FILLER = ("The weekly operations sync covered staffing, supplier timelines, and "
          "budget variance across the regional portfolio. ")


def build(n, seed):
    rnd = random.Random(seed)
    ents = (ENTITIES * (n // len(ENTITIES) + 1))[:n]
    rnd.shuffle(ents)
    segs, gold = [], {}
    for i, e in enumerate(ents):
        seg_t, q_t = rnd.choice(FACT_TEMPLATES)
        m = rnd.choice(MONTHS)
        code = f"{rnd.randint(1000,9999)}-{rnd.choice('ABCDEFGHJKLMNP')}"
        distractor = rnd.choice([x for x in ents if x != e])
        seg = (f"Update {i}. {FILLER*rnd.randint(1,3)} {e} {seg_t.format(m=m)}. "
               f"Reference code {code}. (Note: unrelated to {distractor}.) {FILLER*rnd.randint(0,2)}")
        segs.append(seg)
        gold[i] = {"e": e, "code": code,
                   "exact_q": f"What is the reference code for {e}? Answer the code only.",
                   "sem_q": q_t.format(e=e)}
    return segs, gold


def recall_at_k_growing(mc, gold, targets, kind, k):
    hit = 0
    for i in targets:
        q = gold[i]["exact_q"] if kind == "exact" else gold[i]["sem_q"]
        hits = mc.recall(q, k=k)
        if any(h["n"] == i for h in hits):
            hit += 1
    return hit / len(targets)


def recall_at_k_window(gold, targets, n, k):
    # last-k window: gold is "remembered" only if it's in the final k segments
    win = set(range(n - k, n))
    return sum(1 for i in targets if i in win) / len(targets)


def main():
    print(f"embedder: {EMBED_MODEL} | seeds: {SEEDS} | sizes: {SIZES} | "
          f"queries/run: {QUERIES} | top-k: {TOPK}\n")
    embed = sentence_transformer_embed(EMBED_MODEL)

    for n in SIZES:
        ge, gs, gw = [], [], []   # growing-exact, growing-semantic, window
        for seed in SEEDS:
            segs, gold = build(n, seed)
            dbp = f"/tmp/gm_stress_{n}_{seed}.db"
            if os.path.exists(dbp):
                os.remove(dbp)
            mc = MemoryCache(llm=None, embed=embed, db=dbp, namespace="s",
                             max_chars=100000)           # llm=None → raw checkpoints
            for j, s in enumerate(segs):
                mc.add(s, meta={"seg": j})
            rnd = random.Random(1000 + seed)
            targets = rnd.sample(range(n), min(QUERIES, n))
            ge.append(recall_at_k_growing(mc, gold, targets, "exact", TOPK))
            gs.append(recall_at_k_growing(mc, gold, targets, "semantic", TOPK))
            gw.append(recall_at_k_window(gold, targets, n, WIN))
            os.remove(dbp)

        def ms(v): return f"{100*statistics.mean(v):5.1f}% ± {100*statistics.pstdev(v):.1f}"
        ntrials = len(SEEDS) * min(QUERIES, n)
        print(f"=== {n} segments  ({ntrials} trials over {len(SEEDS)} seeds) ===")
        print(f"  growing-memory  exact-ID query : recall@{TOPK} = {ms(ge)}")
        print(f"  growing-memory  SEMANTIC query : recall@{TOPK} = {ms(gs)}   <- the honest test")
        print(f"  fixed-window(K={WIN}) baseline  : recall@{TOPK} = {ms(gw)}")
        print(f"  token cost: top-{TOPK} of {n} segments  = {100*TOPK//n}% of full-context\n")


if __name__ == "__main__":
    main()
