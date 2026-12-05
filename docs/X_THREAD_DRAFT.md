# X / Twitter Announcement Thread Draft — Ergo-1.0-Compact

> **Status:** Ready to publish (10-shard `207.49 GB` GGUF weights live on Hugging Face; `ergo-compact-lab` public on GitHub).  
> **Charts directory:** `docs/charts/` (`footprint_vs_hardware.png`, `benchmark_comparison_416.png`, `speed_progression.png`)

---

## Tweet 1/5 — The Hook & Footprint Reduction

`[Attach: footprint_vs_hardware.png]`

We compressed **Amazon Ergo 1.0** from **2.2 TB** (BF16) down to **207.49 GB** (10-shard GGUF, **10.68× smaller**) — and got it running **100% lossless at 21.05 tok/s** on a **single 96 GB GPU + 176 GB RAM**.

No cluster. No 512 GB unified-memory rig. Just one RTX PRO 6000 Blackwell workstation.

Here are the real, unvarnished numbers across **416 paired benchmarks** 🧵👇

---

## Tweet 2/5 — Honest Quality Numbers (364 Standard + 52 QA)

`[Attach: benchmark_comparison_416.png]`

We ran **416 1:1 paired tasks** vs. the 2.2 TB BF16 original (`temp=0.0`, `alpha=0.00` lossless):

- **HumanEval (164):** `86.6%` vs `95.7%` (**90.5% retention**)
- **GSM8K (100):** `87.0%` vs `95.0%` (**91.6% retention**)
- **MMLU-Pro (100):** `67.0%` vs `76.0%` (**88.2% retention**)
- **Std-364 Total:** `81.3%` (`296/364`) vs `90.1%` (`328/364`) (**90.2% retention**, `-8.8 pp`)
- **Level-2 QA (52):** `88.5%` (`15/15` Math) vs `90.4%`

Honest tradeoff: `-8.8 pp` on standard benchmarks for **10.68× compression**. (`5/17` HumanEval losses were `<think>` hitting the 3072-token cap; `3/17` were 1-char `IQ2_XXS` typos.)

---

## Tweet 3/5 — How the Compression Works

How do you shrink a 64-layer, 256-expert MoE by **10.68×** without collapsing?

- **REAP + Token Rarity Weighting + SPARE** routing-entropy allocation: non-uniform pruning (`167.5 / 256` experts/layer avg, `10,552` routed experts total).
- **Mixed precision:** `Q8_0` for embeddings, `lm_head`, attention & dense L0; `Q4_K` for shared experts; `IQ2_XXS` + edge `Q2_K` (`L1–4`, `L61–63`) for routed experts.
- **Unquantized** routers (`BF16`/`F32`), norms, and residual gates.

---

## Tweet 4/5 — 0.45 → 21.05 tok/s Lossless CUDA Inference

`[Attach: speed_progression.png]`

Fast compression is useless at 0.45 tok/s. Working with `@antirez`'s `ds4` engine on `1× RTX PRO 6000 Blackwell (96 GB) + 176 GB RAM`:

- `0.45 → 7.90` tok/s: Slabs + Flash-Decoding (`OPT2–4`)
- `→ 13.61` tok/s: GQA 8:1 + 4-way H2D striping (`OPT5–8`)
- `→ 19.26` tok/s: SLRU + **154 GiB L2 pinned RAM** (`0 GB` disk I/O, `OPT9–10.1`)
- **`→ 21.05 tok/s`**: Residual-Lookahead `L+1` (**46.8× speedup, 100% bit-exact**)
- Opt-in `--reuse-gating-alpha 0.12`: **`25.68 tok/s`** (`57.1×`)

---

## Tweet 5/5 — Open Code, Upstream PRs & Weights

Everything is reproducible and open:

- **Weights (207.49 GB, 10-shard GGUF):** https://huggingface.co/Tomd7/Ergo-1.0-Compact-GGUF
- **Compression & Eval Lab (416 tasks):** https://github.com/tedin7/ergo-compact-lab
- **Upstream `ds4` CUDA + L2 cache PR:** https://github.com/antirez/ds4/pull/1390 (`antirez/ds4#1390`)
- **Upstream `llama.cpp` non-uniform MoE PR:** https://github.com/ggml-org/llama.cpp/pull/33735 (`ggml-org/llama.cpp#33735`)

Built in the open, benchmarked head-to-head against BF16.

---

## Opzione Sintesi in Italiano (Single Post / Summary)

Abbiamo compresso **Amazon Ergo 1.0** da **2,2 TB** (BF16) a **207,49 GB** (GGUF in 10 shard, **10,68× più piccolo**), portandolo a **21,05 tok/s 100% lossless bit-exact** su **1× RTX PRO 6000 Blackwell (96 GB VRAM) + 176 GB RAM** (0 GB di I/O su disco, da 0,45 tok/s iniziali = **46,8×**; fino a **25,68 tok/s** opt-in con `--reuse-gating-alpha 0.12`).

Su **416 benchmark appaiati 1:1** contro l'originale BF16 (`temp=0.0`, `alpha=0.00`):
- **364 benchmark pubblici standard** (HumanEval 164, GSM8K 100, MMLU-Pro 100): **81,3%** (`296/364`) vs **90,1%** (`328/364`) → **90,2% di retention** (`-8,8 pp`, compromesso onesto per 10,68× di compressione).
- **52 QA interni Level-2**: **88,5%** (`46/52`, `15/15` Math) vs **90,4%** (`47/52`).

PR upstream: https://github.com/antirez/ds4/pull/1390 e https://github.com/ggml-org/llama.cpp/pull/33735  
Pesi (10 shard GGUF): https://huggingface.co/Tomd7/Ergo-1.0-Compact-GGUF  
Codice e benchmark (416 task): https://github.com/tedin7/ergo-compact-lab
