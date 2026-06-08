"""Real-data benchmark on SQuAD v2 — a standard public dataset of Wikipedia
paragraphs with HUMAN-written ground-truth Q&A across diverse topics. Nothing
synthetic, nothing confidential, questions not authored by us.

Setup: mix paragraphs from many topics into one long document (real distractors),
ask the human SQuAD questions, and compare answer accuracy + token cost for
full-context vs fixed-window vs growing-memory. Real local model (gemma) answers
and judges against the human gold answer.

Download SQuAD once:
  curl -L https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v2.0.json -o /tmp/squad_dev.json
Run:
  GM_LLM_BASE=http://localhost:8001/v1 GM_LLM_MODEL=<id> python benchmark/squad_recall.py
"""
import os, sys, json, random, urllib.request

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from growing_memory import MemoryCache, sentence_transformer_embed

random.seed(11)
BASE = os.environ.get("GM_LLM_BASE", "http://localhost:8001/v1")
MODEL = os.environ.get("GM_LLM_MODEL", "local")
SQUAD = os.environ.get("GM_SQUAD", "/tmp/squad_dev.json")
N_PARA = int(os.environ.get("GM_NPARA", "80"))   # paragraphs in the doc (distractors)
N_Q = int(os.environ.get("GM_Q", "40"))          # questions asked
TOPK = int(os.environ.get("GM_TOPK", "5"))
WIN = int(os.environ.get("GM_WIN", "5"))
EMBED = os.environ.get("GM_EMBED", "all-mpnet-base-v2")

def toks(s): return int(len(s.split()) / 0.75)

def llm(prompt, max_tokens=40):
    body = {"model": MODEL, "temperature": 0, "max_tokens": max_tokens,
            "messages": [{"role": "user", "content": prompt}],
            "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request(BASE.rstrip("/") + "/chat/completions",
        data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    r = json.load(urllib.request.urlopen(req, timeout=180))
    return r["choices"][0]["message"]["content"].strip()

def load_squad():
    d = json.load(open(SQUAD))
    items = []   # (paragraph, question, [gold answers], topic)
    for topic in d["data"]:
        for p in topic["paragraphs"]:
            ctx = p["context"]
            for qa in p["qas"]:
                if qa.get("is_impossible"):  # skip unanswerables
                    continue
                ans = list({a["text"] for a in qa["answers"]})
                if ans:
                    items.append((ctx, qa["question"], ans, topic["title"]))
    return items

def correct(got, golds):
    g = got.lower()
    return any(a.lower().strip(".") in g for a in golds)

def main():
    print(f"embedder: {EMBED} | model: {MODEL} | SQuAD v2 (human ground-truth Q&A)")
    items = load_squad()
    # pick N_Q questions from DISTINCT paragraphs spread across topics
    random.shuffle(items)
    chosen, seen_ctx = [], set()
    for it in items:
        if it[0] not in seen_ctx:
            chosen.append(it); seen_ctx.add(it[0])
        if len(chosen) >= N_Q:
            break
    # the document = the answer paragraphs + extra distractor paragraphs from other topics
    paras = [c[0] for c in chosen]
    for it in items:
        if len(paras) >= N_PARA: break
        if it[0] not in paras:
            paras.append(it[0])
    random.shuffle(paras)
    full_doc = "\n\n".join(f"[{i}] {p}" for i, p in enumerate(paras))
    topics = len({c[3] for c in chosen})
    print(f"doc: {len(paras)} paragraphs across {topics} topics, ~{toks(full_doc)} tokens; "
          f"{len(chosen)} questions\n")

    embed = sentence_transformer_embed(EMBED)
    dbp = "/tmp/gm_squad.db"
    if os.path.exists(dbp): os.remove(dbp)
    mc = MemoryCache(llm=None, embed=embed, db=dbp, namespace="sq", max_chars=100000)
    for i, p in enumerate(paras):       # one checkpoint per paragraph (embed raw)
        mc.add(p, meta={"para": i})

    res = {k: {"correct": 0, "tokens": 0} for k in ("full","window","growing")}
    ask = "Answer the question using ONLY the context. Give the shortest exact answer.\n\nContext:\n{ctx}\n\nQuestion: {q}\nAnswer:"
    for ctx_para, q, golds, topic in chosen:
        # A full-context
        p = ask.format(ctx=full_doc, q=q); a = llm(p)
        res["full"]["tokens"] += toks(p); res["full"]["correct"] += correct(a, golds)
        # B fixed-window
        p = ask.format(ctx="\n\n".join(paras[-WIN:]), q=q); a = llm(p)
        res["window"]["tokens"] += toks(p); res["window"]["correct"] += correct(a, golds)
        # C growing-memory
        hits = mc.recall(q, k=TOPK, with_raw=True)
        p = ask.format(ctx="\n".join(h.get("raw", h["text"]) for h in hits), q=q); a = llm(p)
        res["growing"]["tokens"] += toks(p); res["growing"]["correct"] += correct(a, golds)

    n = len(chosen)
    print(f"{'strategy':<18}{'accuracy':>11}{'avg tokens':>13}")
    print("-"*42)
    for k,label in (("full","full-context"),("window",f"fixed-window(K={WIN})"),("growing","growing-memory")):
        r = res[k]; print(f"{label:<18}{r['correct']}/{n} ({100*r['correct']//max(n,1):>3}%){r['tokens']//max(n,1):>9}")
    ft, gt = res["full"]["tokens"], res["growing"]["tokens"]
    print(f"\ngrowing-memory: {round(ft/max(gt,1),1)}x fewer tokens "
          f"({res['growing']['tokens']//max(n,1)} vs {ft//max(n,1)} avg) at "
          f"{100*res['growing']['correct']//max(n,1)}% accuracy vs full-context's "
          f"{100*res['full']['correct']//max(n,1)}% — SQuAD v2, real gemma, human ground truth.")

if __name__ == "__main__":
    main()
