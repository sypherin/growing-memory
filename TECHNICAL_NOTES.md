# Technical Notes — Memory Caching (Behrouz et al., 2026)

Careful read of **"Memory Caching: RNNs with Growing Memory"**, arXiv:2602.24281
(Ali Behrouz, Zeman Li, Yuan Deng, Peilin Zhong, Meisam Razaviyayn, Vahab
Mirrokni — Google Research / Cornell / USC). Submitted to ICLR 2026.
This documents what the paper actually says, what's genuinely new, and the gap
this repo fills.

## The problem (precisely stated)
- **Transformer**: attention is an associative memory with capacity that grows
  with context length L → excellent recall, but **O(L²)** time + a KV-cache that
  grows linearly and dominates inference memory.
- **Modern RNNs / SSMs** (Mamba, RWKV, RetNet, linear attention): compress all
  history into a **fixed-size** hidden state → **O(L)**, fast, tiny memory — but
  the fixed state *overwrites* old information, so they lose 10–20 points of
  accuracy vs Transformers on needle-in-haystack and long-context QA.

## The mechanism (Eq. 4–5 in the paper)
Split the sequence into segments S⁽¹⁾…S⁽ᴺ⁾. Run the RNN per segment; at each
segment boundary **cache the final memory state** Mₗ⁽ˢ⁾ (a "checkpoint"). When
producing output for query qₜ, aggregate the **online** memory (current segment)
with the **cached** checkpoints:

    yₜ = Agg( {M⁽¹⁾…M⁽ˢ⁻¹⁾} ; M⁽ˢ⁾ ; qₜ )

So memory grows as **N = L/k** checkpoints (k = segment size), not L. Complexity
is **O(N·L)**, a dial between O(L) (k→∞, pure RNN) and O(L²) (k=1, full
attention). Cache every 32 tokens of a 1024-token context → ~3% of the attention
compute.

## The four aggregation variants (the `Agg` function)
1. **Residual Memory** — add a residual contribution from cached checkpoints to
   the online memory's output.
2. **Gated Residual Memory** — a *context-aware gate* learns how much of each
   cached checkpoint to mix in (don't drown the present in the past).
3. **Memory Soup** — (for non-linear/deep memory modules) *average the
   parameters* of cached memory modules, inspired by weight-souping.
4. **Sparse Selective Caching (SSC)** — a **Mixture-of-Experts-style router**
   picks only the *most relevant* cached checkpoints for the current query, then
   aggregates those. This is the efficient one — selective, not dense.

Validated on Linear Attention, Titans, Sliding-Window Linear Attention, and Deep
Linear Attention backbones.

## What's genuinely new vs prior art (the honest part)
The *idea* of checkpointing compressed memory is **not new** — it descends from:
- **Compressive Transformer** (Rae et al., 2019) — compresses old activations
  into a coarser memory.
- **Transformer-XL** (Dai et al., 2019) — segment-level recurrence with cached
  states.
- **Titans** (Behrouz et al., 2025) — the authors' own test-time memory module.

What MC adds: a clean **interpolation framework** (the k dial), the **learned
gating + MoE router** for *selective* aggregation, and the **nested-learning /
"attentional bias"** lens (cached states = checkpoints of an optimization
process). The ICLR reviewer's verdict was **"weak accept"** — sound idea, but an
early-stage exploration.

## ⚠️ The gap this repo measures
The reviewer's flagged red flag, verbatim: *"the paper doesn't report wall-clock
time or memory usage, only complexity analysis."* The paper **claims** the
O(L)↔O(L²) saving but **never measures real tokens / latency / memory.**

This repo applies the **SSC variant at the application layer** (compress each
segment to a checkpoint, a router/retriever pulls only the relevant ones into the
prompt) and **benchmarks the real, measured outcome** the paper omitted: tokens
sent to the model, latency, and recall accuracy, head-to-head against full-context
and a fixed-window ("RNN forgets") baseline. See `benchmark/` and the README
results table — the claim only stands if the numbers do.
