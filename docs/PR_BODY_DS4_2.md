# Lossless Discrete-CUDA Engine for Compact Ergo (`OPT2`–`OPT11`: `0.45 → 21.05 tok/s` Lossless, `25.68 tok/s` w/ Reuse-Gating)

> **Series Note (Part 2/2, stacked on `#1390`):**
> This PR (`base: antirez:ergo`, `head: tedin7:feat/ergo-cuda-lossless-engine`, tip `2a0a545`) is **Part 2/2** stacked cleanly on top of `#1390`. Once `#1390` merges, this branch cleanly rebases to **only the 10 atomic CUDA performance commits** (`06bb5f1..2a0a545`, `OPT2`–`OPT11`), keeping each optimization stage atomic and bisectable — or maintainers can cherry-pick individual stages.

## Summary

Delivers a `46.8×` lossless decode speedup (`0.45 → 21.05 tok/s` avg, `22.35 tok/s` peak chunk, `100%` char-for-char bit-exact output parity vs `#1390`) for `207.50 GB` `Ergo-1.0-Compact` on a single `96 GB` discrete CUDA GPU (`1× NVIDIA RTX PRO 6000 Blackwell`, `PCIe Gen5 x16`, `176 GB` host RAM), and `25.68 tok/s` avg (`57.1×`) with opt-in `--reuse-gating-alpha 0.12`.

- **Discrete-CUDA Memory & Cache Hierarchy (`OPT2`, `OPT6`, `OPT7`, `OPT8`, `OPT9`, `OPT10.1`):** Replaces `cudaMallocManaged` thrashing on discrete GPUs (`!ds4_gpu_device_is_spark()`) with 2-tier exact-size VRAM expert slabs (`16.50 MiB` `IQ2_XXS` / `18.75 MiB` `Q2_K`), O(1) doubly-linked SLRU with expert-weighted Tier 1 pinning, 4-way sub-expert parallel H2D striping (12–16 IO workers), and an L2 pinned host-RAM cache (`154.00 GiB` / `9,110` slots, `0.00 GiB` steady-state disk I/O) with zero-CPU-wait PCIe Gen5 DMA (`56.62 GB/s`).
- **Lossless Blackwell/CUDA Compute Kernels (`OPT3`, `OPT4`, `OPT5`, `OPT6`, `OPT7`, `OPT9`):** Adds 2 KB `__shared__` `IQ2_XXS` grid + `__popc` parity signs, `float4` `ergo_rows` (`17×`), Split-K Flash-Decoding (`65×`) + GQA 8:1 shared-KV `float4` attention (`104×` @ `ctx=3072`), 4-row/warp `b=1` matvec, `MULTI_B1` (`2.00×` `IQ2_XXS` / `2.31×` `Q2_K`), fused `up+ReLU²` and `SUM_MIX_NORM_B1`, and batched `b=1` `ERGO_ROUTE`.
- **Residual-Lookahead `L+1` Router Speculation (`OPT11`):** Speculatively prefetches likely next-layer routed experts (`spec_k=6, max_dma=2`) into non-polluting scratch DMA buffers with GDDR7 D2D promotion on hit.

## Stage-by-Stage Progression (`OPT2`–`OPT11`)

Measured on **`1× NVIDIA RTX PRO 6000 Blackwell (96 GB VRAM) + 176 GB RAM, PCIe Gen5 x16`** running [`Tomd7/Ergo-1.0-Compact-GGUF`](https://huggingface.co/Tomd7/Ergo-1.0-Compact-GGUF) (`207.50 GB`, `IQ2_XXS`/`Q2_K`/`Q4_K`/`Q8_0`):

| Stage | Commit | Key Optimization | Measured Lossless Throughput |
|---|---|---|---|
| **Baseline** | `#1390` | `cudaMallocManaged` baseline (Part 1/2) | `0.11–0.45 tok/s` |
| **OPT2** | `06bb5f1` | Discrete CUDA VRAM slabs, pinned async H2D uploader, page-cache pinning | — |
| **OPT3** | `05d70b0` | Shared `IQ2_XXS` grid + `__popc`, vectorized `Q8`/`Q4K`/`Q2K`/`IQ2` kernels, 8-worker mmap H2D | — |
| **OPT4** | `b423b56` | Split-K Flash-Decoding (`65×`), parallel `float4` `ergo_rows` (`17×`), skip `b=1` gather, 8-warp proj | **`7.9–10.1 tok/s`** (`OPT2`–`OPT4`) |
| **OPT5** | `b15a6ef` | Adaptive 4-row/warp matvec, fused `up+ReLU²`, pinned router & slab margin | — |
| **OPT6** | `da2f397` | 2-tier exact VRAM slabs, GQA 8:1 shared-KV attn, fused `mix+norm`, overlapped shared+router | — |
| **OPT7** | `0432098` | O(1) LRU, batched `b=1` `ERGO_ROUTE` (`8×`), `float4` GQA KV loads (`104×` @ `ctx=3072`), fast `ERGO_PREP` | **`9.61 tok/s`** (`ctx=3,496`) |
| **OPT8** | `6dfa820` | 4-way sub-expert parallel H2D striping (12 IO workers, `2.77×` faster miss latency) | **`13.51–14.21 tok/s`** (`15.46` QA avg, `18.03` peak) |
| **OPT9** | `10351b9` | O(1) SLRU, expert-weighted Tier 1, 16-worker striping, `MULTI_B1` (`2.00×` `IQ2_XXS` / `2.31×` `Q2_K`), `SUM_MIX_NORM_B1` | — |
| **OPT10.1** | `61743ca` | L2 pinned host-RAM cache (`154.00 GiB` / `9,110` slots, `0.00 GiB` disk I/O), zero-CPU-wait PCIe Gen5 DMA (`56.62 GB/s`) | **`19.26–20.76 tok/s`** (`ctx=3,525`: `19.86 tok/s`) |
| **OPT11** | `2a0a545` | Residual-lookahead `L+1` router speculation into non-polluting scratch DMA buffers + GDDR7 D2D promotion (`spec_k=6, max_dma=2`) | **`21.05 tok/s` avg** (`20.56` code, `21.53` IT, `22.35` chunk peak, **`46.8×`** vs baseline, `100%` char-for-char parity) |
| **Opt-in** | `--reuse-gating-alpha 0.12` | Optional controlled expert-reuse gating (`alpha=0.12`) | **`25.68 tok/s` avg** (`25.46` code, `25.89` IT, **`57.1×`**) |

## Changed Files (`06bb5f1..2a0a545`)

- `ds4_ergo_gpu.h` (`+56`)
- `ds4_ergo_gpu_impl.h` (`+1077`)
- `ds4_ergo_graph.inc` (`+2076`)
- `metal/ergo.metal` (`+1044`)

## Verification (`CONTRIBUTING.md`)

- **Machine / Backends tested:**
  - `CUDA sm_120`: `1x NVIDIA RTX PRO 6000 Blackwell 96 GB (CUDA sm_120)` + `176 GB RAM`, `PCIe Gen5 x16`
  - `CPU`: `x86_64` Linux CPU build (`DS4_NO_GPU`)
- **Model Quant:** [`Tomd7/Ergo-1.0-Compact-GGUF`](https://huggingface.co/Tomd7/Ergo-1.0-Compact-GGUF) (`207.50 GB`, `IQ2_XXS`/`Q2_K`/`Q4_K`/`Q8_0`)
- **Commands Run:**
  ```sh
  make -j16 CUDA_ARCH=sm_120
  make cpu
  ./tests/test_ergo_gpu
  ./ds4_test --server
  make cuda-regression
  ```
- **Results:**
  - `make -j16 CUDA_ARCH=sm_120`: `0` warnings
  - `make cpu`: `0` warnings across all 5 binaries
  - `./tests/test_ergo_gpu`: `35/35 PASS`
  - `./ds4_test --server`: `OK`
  - `make cuda-regression`: `cuda long-context regression: OK`
  - **Kernel & End-to-End Lossless Parity:** `0.000e+00` bit-exact kernel parity + `3/3` / `5/5` char-for-char end-to-end output parity across `OPT8`, `OPT10.1`, and `OPT11`.
  - *Note on `ds4-bench`:* The standard `ds4-bench` CSV sweep on `promessi_sposi.txt` was interrupted at the 24h VM cap and can be attached on request.

## Links & Evaluation

- **Model Weights:** [`Tomd7/Ergo-1.0-Compact-GGUF`](https://huggingface.co/Tomd7/Ergo-1.0-Compact-GGUF)
- **Compression & 416-Task Paired Evaluation vs BF16:** [`tedin7/ergo-compact-lab`](https://github.com/tedin7/ergo-compact-lab)
