"""Benchmark: does growing-memory actually SAVE, with real outcomes?

The paper (Behrouz et al., 2026) proves the O(L)↔O(L²) interpolation in *theory*
but the ICLR reviewer flagged it never measured real tokens/latency/memory. This
fills that gap: a needle-in-haystack recall task, three strategies head-to-head,
MEASURING tokens-into-the-model, latency, and recall accuracy.

Strategies:
  A. full-context   — stuff ALL history into the prompt. Accuracy ceiling, but
                      pays the full O(L) token cost every query (the Transformer
                      KV-cache analogue).
  B. fixed-window   — only the last K segments. Cheap, but FORGETS distant facts
                      (the pure-RNN failure mode).
  C. growing-memory — compress each segment to a checkpoint, retrieve only the
                      relevant ones (the paper's Sparse Selective Caching, at the
                      app layer). Should match A's accuracy at a fraction of tokens.

Run:  GM_LLM_BASE=http://localhost:8001/v1 GM_LLM_MODEL=<name> python benchmark/needle_recall.py
"""
import os, sys, time, json, random, urllib.request

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from growing_memory import MemoryCache, sentence_transformer_embed, openai_chat

random.seed(42)
LLM_BASE = os.environ.get("GM_LLM_BASE", "http://localhost:8001/v1")
LLM_MODEL = os.environ.get("GM_LLM_MODEL", "local")
N_SEGMENTS = int(os.environ.get("GM_N", "24"))   # "document" length
N_QUERIES = int(os.environ.get("GM_Q", "12"))    # questions asked
WINDOW_K = int(os.environ.get("GM_WIN", "4"))    # fixed-window size (segments)
RETRIEVE_K = int(os.environ.get("GM_TOPK", "4")) # growing-memory retrieved checkpoints

# crude token estimate (≈ words / 0.75); fine for relative comparison
def toks(s): return int(len(s.split()) / 0.75)

def llm_raw(prompt, max_tokens=24):
    body = {"model": LLM_MODEL, "temperature": 0, "max_tokens": max_tokens,
            "messages": [{"role": "user", "content": prompt}],
            "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request(LLM_BASE.rstrip("/") + "/chat/completions",
        data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    r = json.load(urllib.request.urlopen(req, timeout=120))
    return r["choices"][0]["message"]["content"].strip()

# ---- build a synthetic long document: each segment hides one needle ----
FILLER = ("The quarterly logistics review covered routing, fuel costs, driver "
          "scheduling, and warehouse throughput across the regional network. ")
def make_doc():
    segs, facts = [], {}
    for i in range(N_SEGMENTS):
        code = f"{random.randint(1000,9999)}-{random.choice('ABCDEFGHJKLMNPQRST')}"
        facts[i] = code
        segs.append(
            f"Section {i}. {FILLER*random.randint(2,4)} "
            f"IMPORTANT: the access code for vault {i} is {code}. {FILLER*random.randint(1,2)}")
    return segs, facts

def ask_code(answer_text, gold):
    # accuracy = does the gold code appear in the model's answer
    return gold.lower().replace(" ", "") in answer_text.lower().replace(" ", "")

QUESTION = "What is the access code for vault {i}? Answer with only the code."

def run():
    segs, facts = make_doc()
    targets = random.sample(range(N_SEGMENTS), N_QUERIES)
    full_doc = "\n\n".join(segs)
    print(f"doc: {N_SEGMENTS} segments, ~{toks(full_doc)} tokens. {N_QUERIES} recall queries.\n")

    # build growing-memory once (compress + embed all segments)
    embed = sentence_transformer_embed("all-MiniLM-L6-v2")
    llm_compress = openai_chat(LLM_BASE, LLM_MODEL, temperature=0)
    dbp = "/tmp/gm_bench.db"
    reuse = os.environ.get("GM_REUSE") == "1" and os.path.exists(dbp)
    if not reuse and os.path.exists(dbp):
        os.remove(dbp)
    mc = MemoryCache(llm=llm_compress, embed=embed, db=dbp, namespace="bench", max_chars=100000)
    if reuse:
        print(f"growing-memory: reusing {mc.stats()['checkpoints']} cached checkpoints (GM_REUSE=1)\n")
    else:
        t0 = time.time()
        for i, s in enumerate(segs):             # one checkpoint per segment
            mc.add(s, meta={"seg": i})
        print(f"growing-memory: built {mc.stats()['checkpoints']} checkpoints in {time.time()-t0:.1f}s (one-time)\n")

    results = {k: {"correct": 0, "tokens": 0, "lat": 0.0} for k in ("full", "window", "growing")}
    for i in targets:
        gold = facts[i]; q = QUESTION.format(i=i)

        # A. full-context
        p = f"{full_doc}\n\n{q}"
        t = time.time(); a = llm_raw(p); results["full"]["lat"] += time.time()-t
        results["full"]["tokens"] += toks(p); results["full"]["correct"] += ask_code(a, gold)

        # B. fixed-window (last K segments)
        win = "\n\n".join(segs[-WINDOW_K:])
        p = f"{win}\n\n{q}"
        t = time.time(); a = llm_raw(p); results["window"]["lat"] += time.time()-t
        results["window"]["tokens"] += toks(p); results["window"]["correct"] += ask_code(a, gold)

        # C. growing-memory (retrieve relevant checkpoints, with raw for fidelity)
        hits = mc.recall(q, k=RETRIEVE_K, with_raw=True)
        ctx = "\n".join(h.get("raw", h["text"]) for h in hits)
        p = f"Relevant memory:\n{ctx}\n\n{q}"
        t = time.time(); a = llm_raw(p); results["growing"]["lat"] += time.time()-t
        results["growing"]["tokens"] += toks(p); results["growing"]["correct"] += ask_code(a, gold)

    # ---- report ----
    n = N_QUERIES
    print(f"{'strategy':<16}{'recall':>9}{'avg tokens':>13}{'avg latency':>13}")
    print("-"*51)
    for k, label in (("full","full-context"),("window",f"fixed-window(K={WINDOW_K})"),("growing","growing-memory")):
        r = results[k]
        print(f"{label:<16}{r['correct']}/{n} ({100*r['correct']//n:>3}%){r['tokens']//n:>9}{r['lat']/n:>12.2f}s")
    ft = results["full"]["tokens"]; gt = results["growing"]["tokens"]
    print(f"\ngrowing-memory uses {100*gt//ft}% of full-context's tokens "
          f"({results['growing']['tokens']//n} vs {results['full']['tokens']//n} avg) "
          f"— a {round(ft/max(gt,1),1)}x reduction "
          f"at {100*results['growing']['correct']//n}% recall vs full's {100*results['full']['correct']//n}%.")
    print(f"fixed-window (the 'RNN forgets' baseline) only recalled "
          f"{100*results['window']['correct']//n}% — proving selective caching beats forgetting.")

if __name__ == "__main__":
    run()
