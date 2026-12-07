# Ergo-1.0-Compact (`207.50 GB`, `10.68x` smaller than `2.2 TB` BF16) + `26.09 tok/s` Steady CUDA Inference on `1× 96 GB GPU + 176 GB RAM` (`96.6×` speedup over naive `0.27 tok/s`)

**`ergo-compact-lab`** is the reproducible compression, CUDA runtime optimization, and evaluation lab behind **Ergo-1.0-Compact v1** (Candidate H-v2) — a non-uniformly pruned and mixed-precision quantized GGUF release derived from [`Amazon-FMR/Ergo`](https://huggingface.co/Amazon-FMR/Ergo) (`2,215.67 GB` BF16, 64 layers, 256 routed experts + 1 shared expert per MoE layer).

It shrinks a `2.2 TB` datacenter-class MoE down to **`207.50 GB` (`193.25 GiB`, `10.68×` smaller)** and runs **`100%` char-exact** (`1142/1142` & `919/919` on 256 tokens) at **`26.09 tok/s` steady decode** (`96.6×` over naive `0.27 tok/s`, `0.00 GiB` steady-state disk I/O) on a **single `96 GB` workstation GPU (`RTX PRO 6000 Blackwell`, `sm_120a`) + `176 GB` system RAM** via stacked `antirez/ds4` PRs [`#1390`](https://github.com/antirez/ds4/pull/1390), [`#1391`](https://github.com/antirez/ds4/pull/1391), [`#1395`](https://github.com/antirez/ds4/pull/1395), and [`#1396`](https://github.com/antirez/ds4/pull/1396).

---

## Links & Upstream Contributions

- **Weights on Hugging Face:** [`Tomd7/Ergo-1.0-Compact-GGUF`](https://huggingface.co/Tomd7/Ergo-1.0-Compact-GGUF) *(Amazon Ergo Open-Weights License)*
- **Upstream PR (`llama.cpp`):** [`ggml-org/llama.cpp#33735`](https://github.com/ggml-org/llama.cpp/pull/33735) *(per-layer `n_expert_arr` for non-uniform pruned MoE models)*
- **Upstream PRs (`antirez/ds4`):** [`#1390`](https://github.com/antirez/ds4/pull/1390), [`#1391`](https://github.com/antirez/ds4/pull/1391), [`#1395`](https://github.com/antirez/ds4/pull/1395), [`#1396`](https://github.com/antirez/ds4/pull/1396) *(stacked compact Ergo format, discrete-CUDA slab/L2 host cache, Blackwell kernels & lookahead speculation — `26.09 tok/s` steady)*

---

## Footprint vs. Hardware

| Model | On-Disk Size | Compression | Target Hardware |
|---|---:|---:|---|
| `Amazon-FMR/Ergo` (BF16) | `2,215.67 GB` | `1.00×` | `32× 80 GB` datacenter GPUs (`~2.56 TB` VRAM) |
| `antirez/ergo-gguf` (`Q3`/`Q4`) | `368.14 GB` | `6.02×` | `512 GB` unified memory system |
| **`Ergo-1.0-Compact` v1 (H-v2)** | **`207.50 GB` (`193.25 GiB`)** | **`10.68×`** | **`1× 96 GB` GPU + `176 GB` RAM (`26.09 tok/s` steady, `0` disk I/O)** |

![Model Footprint vs Hardware](docs/charts/footprint_vs_hardware.png)

---

## 416-Task Paired Head-to-Head Evaluation

All `416` tasks (`364` standard public benchmarks + `52` Level-2 internal QA tasks) were evaluated **1:1 paired head-to-head** against `amazon/ergo-1.0` BF16 (`2.2 TB`) at **`temperature=0.0`** and **`alpha=0.00` (100% lossless bit-exact decode)**:

| Benchmark | Tasks (`N`) | Amazon Ergo 1.0 BF16 (`2.2 TB`) | **Ergo-1.0-Compact (`207.50 GB`)** | Delta (`pp`) | Retention (`Compact / BF16`) | Agreement |
|---|---:|---:|---:|---:|---:|---:|
| **HumanEval** (`pass@1`, Python exec) | `164` | `95.7%` (`157/164`) | **`86.6%` (`142/164`)** | `-9.1 pp` | **`90.5%`** | `88.4%` |
| **GSM8K** (exact numeric) | `100` | `95.0%` (`95/100`) | **`87.0%` (`87/100`)** | `-8.0 pp` | **`91.6%`** | `88.0%` |
| **MMLU-Pro** (`10`-option, `14` subjects) | `100` | `76.0%` (`76/100`) | **`67.0%` (`67/100`)** | `-9.0 pp` | **`88.2%`** | `85.0%` |
| **Standard-364 Total** | **`364`** | **`90.1%` (`328/364`)** | **`81.3%` (`296/364`)** | **`-8.8 pp`** | **`90.2%`** | **`87.4%`** |
| **Level-2 QA** (`qa/eval_suite.py`) | **`52`** | **`90.4%` (`47/52`, `14/15` Math)** | **`88.5%` (`46/52`, `15/15` Math)** | **`-1.9 pp`** | **`97.9%`** | — |

![416 Paired Head-to-Head Benchmarks](docs/charts/benchmark_comparison_416.png)

> **Honest Tradeoff, Limits & Error Notes:**
> - **High-concurrency serving (`>4` streams):** PCIe Gen5 host-to-device bandwidth saturates under multi-stream concurrency; use multi-GPU B200/GB300 nodes if you need high-concurrency serving.
> - **Uniform sub-2-bit quantization:** Aggressive uniform sub-2-bit quantization breaks tool calling and multi-step coding loops; keeping embeddings, attention, `L0`, shared experts (`Q8_0`/`Q4_K`), and edge `down_proj` (`Q2_K`) at higher precision is mandatory.
> - Compressing a `2.2 TB` BF16 MoE by **`10.68×`** (`~1.6–2.0 bpw` effective across routed experts) trades **`-8.8 pp`** on Standard-364 (`90.2%` capability retention).
> - In HumanEval (`17` paired losses where BF16 passed and Compact failed): `5/17` hit the `3,072`-token generation cap inside `<think>` before emitting code, `3/17` were single-character `IQ2_XXS` punctuation typos, and `9/17` were genuine reasoning/edge-case losses.
> - On Level-2 QA (`52/52`), Compact H-v2 achieves **`15/15` (`100%`) Math** (exceeding BF16 `14/15`), `18/20` Coding, `15/15` `<think>` closure, `10/10` strict JSON, `2/2` NIAH (`1,650` & `3,212` tok), and **`45/47` (`95.7%`) non-Italian 1:1 parity** with BF16 (with `0` baseline regressions; the `1/5` Italian automated score reflects strict literal keyword checks on fluent Italian outputs).

---

## Compression Recipe (Candidate H-v2)

1. **Non-Uniform MoE Pruning (`10,552` routed experts across `63` MoE layers, mean `167.5 / 256` per layer):**
   - Sequential **REAP** saliency pruning combined with **Token Rarity Weighting** and **SPARE** routing-entropy budget allocation (`assembler/phase4_gpu_assembler.py`, `assembler/candidate_h_recipe.py`).
2. **Mixed-Precision Quantization (`1,149` tensors, `207,502,737,408` bytes):**
   - **Embeddings, LM head, attention (`QKV`, `O`), dense `L0` (`ffn_up`, `ffn_down`):** `Q8_0`
   - **Shared experts (`ffn_up_shexp`, `ffn_down_shexp`):** `Q4_K`
   - **Edge MoE down-projections (`L1`–`L4` & `L61`–`L63`):** `Q2_K`
   - **Remaining routed experts (`L5`–`L60` down, `L1`–`L63` up):** `IQ2_XXS`
   - **Routers, norms, residual scales:** unquantized (`BF16` / `F32`)

---

## CUDA Runtime Optimizations (`antirez/ds4` PRs `#1390`, `#1391`, `#1395`, `#1396`)

Measured on **`1× NVIDIA RTX PRO 6000 Blackwell (96 GB VRAM) + 176 GB RAM`** (`sm_120a`, PCIe Gen5 x16 `56.6 GB/s` H2D, L2 pinned host-RAM cache, `0.00 GiB` disk I/O):

| Stage | Key Optimization | Decode (`tok/s`) | Parity |
|---|---|---:|---|
| **Baseline** | Naive discrete-CUDA offload | `0.27` | Reference |
| **`OPT2`–`OPT4`** | Device VRAM slabs, shared `IQ2_XXS` grid + `__popc`, Split-K Flash-Decoding, `float4` `ergo_rows` | `7.90` | `100%` lossless |
| **`OPT5`–`OPT7`** | 2-tier exact VRAM slabs, GQA 8:1 shared-KV Split-K, O(1) LRU, batched `b=1` `ERGO_ROUTE`, fused `MIX_NORM` | `9.61` | `100%` lossless |
| **`OPT8`** | Sub-expert 4-way parallel H2D striping across 12 reader workers (`ERGO_IO_WORKERS=12`) | `13.61` | `100%` lossless |
| **`OPT9`–`OPT10.1`** | SLRU + expert-weighted Tier1, `MULTI_B1` kernels, L2 pinned host-RAM expert cache (`154 GiB` preloaded) | `19.26` | `100%` lossless |
| **`OPT11` / Stacked PRs (`#1390`, `#1391`, `#1395`, `#1396`)** | Residual-lookahead `L+1` router speculation + stacked `antirez/ds4` CUDA/PCIe Gen5 optimizations | **`26.09` steady** (`96.6×`) | **`100%` char-exact** (256 tokens: `1142/1142` & `919/919`) |

![Lossless CUDA Speed Progression](docs/charts/speed_progression.png)

---

## Quick Start

### Option 1: `antirez/ds4` (Recommended — `26.09 tok/s` steady on `1× 96 GB GPU + 176 GB RAM`)

Apply the stacked `antirez/ds4` PRs ([`#1390`](https://github.com/antirez/ds4/pull/1390), [`#1391`](https://github.com/antirez/ds4/pull/1391), [`#1395`](https://github.com/antirez/ds4/pull/1395), [`#1396`](https://github.com/antirez/ds4/pull/1396)) or patches from [`patches/`](patches/README.md) on top of `antirez/ds4`:

```bash
# 1. Inspect GGUF metadata and per-layer expert counts
./ds4 --model ergo-compact-h-v2.gguf --inspect

# 2. Run server with L2 pinned host-RAM cache (154 GiB) + OPT11 lookahead
DS4_ERGO_HOST_CACHE_GB=160 \
DS4_ERGO_PIN_RESERVE_GB=28 \
DS4_ERGO_HOST_PRELOAD=1 \
DS4_ERGO_NO_PREFETCH=1 \
./ds4-server --model ergo-compact-h-v2.gguf --host 127.0.0.1 --port 8080
```

### Option 2: `llama.cpp` (with [`ggml-org/llama.cpp#33735`](https://github.com/ggml-org/llama.cpp/pull/33735))

Because `Ergo-1.0-Compact` uses non-uniform per-layer expert counts, build `llama.cpp` with [`ggml-org/llama.cpp#33735`](https://github.com/ggml-org/llama.cpp/pull/33735) (`n_expert_arr` support). Convert the GGUF header in streaming constant-RAM (rewrites metadata/tensor names and pre-fuses the `8 MiB` residual-gate vectors without touching the `207.49 GB` quantized payload):

```bash
python3 assembler/convert_gguf_for_llamacpp.py \
  --input ergo-compact-h-v2.gguf \
  --output ergo-compact-h-v2-llamacpp.gguf

./llama-cli -m ergo-compact-h-v2-llamacpp.gguf -ngl 99 -p "Solve x^2 - 7x + 6 = 0"
```

---

## Repository Map

- [`docs/`](docs/) — Hugging Face Model Card ([`HF_MODEL_CARD.md`](docs/HF_MODEL_CARD.md)), upstream PR bodies ([`PR_BODY_DS4_1.md`](docs/PR_BODY_DS4_1.md), [`PR_BODY_LLAMACPP.md`](docs/PR_BODY_LLAMACPP.md), [`PR_PLAN.md`](docs/PR_PLAN.md)), and chart generator ([`docs/charts/generate_charts.py`](docs/charts/generate_charts.py)).
- [`patches/`](patches/) — Textual runtime patches `0001`–`0011` + [`patches/README.md`](patches/README.md) (`antirez/ds4`) and [`llamacpp-0001-per-layer-expert-count.patch`](patches/llamacpp-0001-per-layer-expert-count.patch) (`llama.cpp`).
- [`assembler/`](assembler/) — Streaming pruning & GGUF packing pipeline ([`phase4_gpu_assembler.py`](assembler/phase4_gpu_assembler.py), [`candidate_h_recipe.py`](assembler/candidate_h_recipe.py), [`build_compact_gguf.py`](assembler/build_compact_gguf.py), [`convert_gguf_for_llamacpp.py`](assembler/convert_gguf_for_llamacpp.py)) and unit tests.
- [`qa/`](qa/) — Paired 364-task benchmark runner ([`run_standard_benchmarks.py`](qa/run_standard_benchmarks.py)), 52-task Level-2 QA suite ([`eval_suite.py`](qa/eval_suite.py)), and raw JSON results (`std364_*.json`, `candh_v2_full52_qa.json`, `opt11_sweep_results.json`).
- [`tournament/`](tournament/) — Phase 2 layer-wise quantization & pruning tournament ([`a100_tournament.py`](tournament/a100_tournament.py), [`quant_sim.py`](tournament/quant_sim.py), [`c_fast_quants.c`](tournament/c_fast_quants.c)).
- [`REPORT_FINALE.md`](REPORT_FINALE.md), [`STATE.md`](STATE.md), [`DECISIONS.md`](DECISIONS.md), [`RULES.md`](RULES.md) — Project log, architectural decisions, and operating constraints.

*(No model weights or compiled binaries are stored in this repository.)*

---

## License

- **Code, scripts, and patches in this repository:** MIT / Apache-2.0 compatible (upstream `ds4` and `llama.cpp` patches follow their respective repository licenses).
- **Model weights (`Ergo-1.0-Compact`):** Derived from `Amazon-FMR/Ergo` and governed by the **Amazon Ergo Open-Weights License** and **Acceptable Use Policy**.

---
**Consulting / Contact:** Available for 48h single-GPU / MoE inference profiling audits — [Cal.com](https://cal.com/tommaso-de-rosa-qz04uf/ai-audit-60min) | [Contra](https://contra.com/s/7EvQW2Ps-48h-ai-and-mo-e-inference-cost-cut-sprint) | `tommasoderosa94@gmail.com`
