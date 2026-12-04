# Upstream Contribution & Release PR Plan (`ds4` + `llama.cpp`)

**Status:** Local preparation only — **NO public PRs opened, NO pushes to public repos.**  
**Target Model:** `Ergo-1.0-Compact` (Candidate H-v2, `207,502,737,408` bytes / `207.50 GB` / `193.25 GiB`)  
**Runtime Branch (`ds4`):** `exp/ergo-compact-support` (`2a0a545`, branched from `origin/ergo` `7d40ef8`)  
**Runtime Branch (`llama.cpp`):** `feat/per-layer-expert-count` (local `/tmp/llama-cpp-ergo`)

---

## 1. Lossless Speedup Progression (`ds4` on `1× NVIDIA RTX PRO 6000 Blackwell 96 GB + 176 GB RAM`)

All runtime optimizations from Patch `0002` through Patch `0011` (`OPT11`, `2a0a545`) are **100% lossless** with **bit-exact / char-for-char parity**:

| Stage / Patch | Commit | Key Optimization | Sustained Decode (`tok/s`) | Peak Chunk (`tok/s`) | Parity |
|---|---|---|---:|---:|---|
| Baseline (`origin/ergo` + `0001`, `cudaMallocManaged`) | `7b98e6c` | Initial compact GGUF support | `0.11–0.45` | `~0.45` | Reference |
| `OPT2`–`OPT4` (`0002`–`0004`) | `06bb5f1`..`b423b56` | Discrete CUDA slabs, pinned H2D, shared `IQ2_XXS` grid + `__popc`, Split-K Flash-Decoding (`65×`), `float4` `ergo_rows` (`17×`) | `7.9–9.2` (up to `10.1`) | `11.94` | `max_abs_err <= 3.8e-6`, `ERGO_SUM 0.000` |
| `OPT5`–`OPT7` (`0005`–`0007`) | `b15a6ef`..`0432098` | 4-row/warp matvec, fused `up+ReLU²`, 2-tier exact VRAM slabs, GQA 8:1 shared-KV (`104×` @ `ctx=3072`), O(1) LRU, batched `b=1` `ERGO_ROUTE` | `9.61` (`ctx=3,496`) | `10.00` | `0.000e+00` bit-exact (`up+ReLU²`, `MIX_NORM`, `ROUTE_BATCH`) |
| `OPT8` (`0008`) | `6dfa820` | Sub-expert 4-way parallel H2D striping (12 IO workers, `2.77×` miss latency) | `13.51–14.21` (QA avg `15.46`) | `18.03` | `100%` char-for-char parity |
| `OPT9` + `OPT10.1` (`0009`–`0010`) | `10351b9`..`61743ca` | SLRU cache, `MULTI_B1`, L2 pinned host-RAM cache (`154.00 GiB` / `9,110` slots, `0.00 GiB` disk I/O), zero-CPU-wait PCIe Gen5 DMA (`56.62 GB/s`) | `19.26` (sweep avg) / `19.28–20.76` | `22.08` | `5/5` exact char match (`5,730` chars) |
| **`OPT11` (`0011`, default `spec_k=6, max_dma=2`)** | **`2a0a545`** | **Residual-lookahead `L+1` router speculation with non-polluting scratch DMA & D2D promotion** | **`20.40` avg** (`20.95` IT @ `spec_k=5, max_dma=1`) | **`21.77`** | **`3/3` (`100%`) char-for-char parity** |

Summary progression: **`0.45 -> 7.9 -> 9.61 -> 13.61 -> 19.26 -> 20.40–20.95 tok/s` sustained (`21.77 tok/s` peak chunk), `100%` char-for-char parity.**

---

## 2. Roadmap: 4 Clean Micro-PRs to `antirez/ds4`

Following `CONTRIBUTING.md`, the `exp/ergo-compact-support` diff (`11` files, `5,541 insertions(+), 271 deletions(-)`) is split into **4 independent, reviewable Micro-PRs**. Each PR must pass the full `CONTRIBUTING.md` gate before submission:

```sh
make clean && make
make cpu
make test
make cuda-regression
./ds4-bench -m <model.gguf> --prompt-file speed-bench/promessi_sposi.txt \
  --ctx-start 2048 --ctx-max 65536 --step-incr 2048 --gen-tokens 128 --csv /tmp/bench_before_after.csv
```

### Micro-PR 1: Compact Ergo Format & Mixed-Quant Support (`Q8_0`/`Q4_K` + Variable Per-Layer Experts)
- **Scope:** Enables loading and running non-uniformly pruned, mixed-precision Ergo GGUFs (`ergo.layer_expert_counts`, `ergo.expert_preload_order`, per-layer `IQ2_XXS`/`Q2_K` routed experts, `Q8_0`/`Q4_K` non-routed weights, `CUBLAS_COMPUTE_32F_PEDANTIC` fix on `sm_80`, lossless SP-MoE async prefetch, opt-in `--reuse-gating`).
- **Source Patch:** `patches/0001-Ergo-compact-runtime-support-for-Candidate-G-Q8_0-Q4.patch` (`7b98e6c`)
- **Files:**
  - `ds4.h`
  - `ds4.c`
  - `ds4_cli.c`
  - `ds4_server.c`
  - `ds4_help.c`
  - `ds4_ergo_graph.inc`
  - `ds4_ergo_gpu_impl.h`
  - `metal/ergo.metal`
  - `tests/test_ergo_gpu.c`
  - `tests/test_ergo_compact.c`
- **Verification:** `make test-ergo-gpu` (`35/35 PASS` on `sm_80` and `sm_120a`), `compute-sanitizer --tool memcheck` (0 errors across 5 suites), NumPy GGUF oracle (`min_cosine = 0.99993205`), `make cpu` (0 warnings).

### Micro-PR 2: Discrete-CUDA VRAM Slab Pool, 2-Tier Exact Slabs & L2 Pinned Host-RAM Cache
- **Scope:** Eliminates `cudaMallocManaged` thrashing on discrete GPUs (`!ds4_gpu_device_is_spark()`): pure `cudaMalloc` 2-tier exact-size VRAM expert slabs (`16.50 MiB` `IQ2_XXS` vs `18.75 MiB` `Q2_K`), O(1) doubly-linked SLRU cache + expert-weighted Tier1 pinning, `POSIX_FADV_DONTNEED` + `O_DIRECT` auto-suppression, L2 pinned host-RAM expert cache (`DS4_ERGO_HOST_CACHE_GB`, `DS4_ERGO_HOST_PRELOAD`), and non-blocking sub-expert striped async H2D DMA (`56.62 GB/s` PCIe Gen5 x16).
- **Source Patches:** `0002`, `0006` (slab pool), `0007` (O(1) LRU), `0008` (4-way striping), `0009` (SLRU), `0010` (L2 pinned host-RAM cache)
- **Files:**
  - `ds4_ergo_gpu.h`
  - `ds4_ergo_gpu_impl.h`
  - `ds4_ergo_graph.inc`
- **Verification:** `0.00 GiB` disk I/O during steady decode, `VmRSS` reduced `93 GiB -> 0.41 GiB` (without L2) or controlled `154.00 GiB` pinned L2 (`9,110` slots), `5/5` exact char parity vs baseline.

### Micro-PR 3: Lossless Blackwell/CUDA Compute Kernels (Split-K GQA Flash-Decoding, Shared `IQ2_XXS`, Fused Projections)
- **Scope:** Pure compute-kernel optimizations (100% lossless): 2 KB `__shared__` `IQ2_XXS` grid + `__popc` parity signs, compile-time `<TYPE>` specialized `float4` projections + 4-row/warp `b=1` matvec + `MULTI_B1`, fused `up+ReLU²`, fused `MIX_NORM`/`SUM_MIX_NORM_B1`, batched `b=1` `ERGO_ROUTE`, and GQA 8:1 shared-KV `float4` Split-K Flash-Decoding (`104.3×` speedup @ `ctx=3072`).
- **Source Patches:** `0003`, `0004`, `0005`, `0006` (GQA + `MIX_NORM`), `0007` (`ROUTE_BATCH` + `float4` GQA + `ERGO_PREP_B1`), `0009` (`MULTI_B1` + `SUM_MIX_NORM_B1`)
- **Files:**
  - `metal/ergo.metal`
  - `ds4_ergo_gpu.h`
  - `ds4_ergo_gpu_impl.h`
  - `ds4_ergo_graph.inc`
  - `tests/test_ergo_gpu.c`
- **Verification:** `make test-ergo-gpu` (`35/35 PASS`), `0.000e+00` bit-exact parity on `up+ReLU²`, `MIX_NORM`, `ROUTE_BATCH`, `MULTI_B1`; `<= 3.8e-6` max error on Split-K Flash-Decoding including KV ring wrap.

### Micro-PR 4: Residual-Lookahead `L+1` Router Speculation (`OPT11`)
- **Scope:** Speculatively pre-fetches `L+1` routed experts using residual lookahead into non-polluting scratch DMA buffers with D2D promotion (`spec_k=6, max_dma=2` default), achieving `+5.9%` avg decode speedup (`19.26 -> 20.40 tok/s` avg, `20.95 tok/s` IT, `21.77 tok/s` peak chunk) with `64.9%–71.9%` `L+1` precision and `100%` exact char parity.
- **Source Patch:** `patches/0011-ergo-cuda-OPT11-residual-lookahead-L-1-router-specul.patch` (`2a0a545`)
- **Files:**
  - `ds4_ergo_gpu.h`
  - `ds4_ergo_gpu_impl.h`
  - `ds4_ergo_graph.inc` (`411 insertions(+), 42 deletions(-)`)
- **Verification:** `3/3` exact char parity across `code_512`, `it_400`, `code2_512`.

### `CONTRIBUTING.md` Verification Status on `OPT11` (`2a0a545`)
- **Already PASSED on `OPT11` (`2a0a545`):**
  - `make cpu`: **0 warnings**
  - CUDA build (`sm_120a`): **0 warnings**
  - `make test-ergo-gpu`: **35/35 PASS**
  - `ds4_test --server`: **OK**
  - `cuda_long_context_smoke`: **OK**
- **Pending before opening public `antirez/ds4` PRs:**
  - Split `exp/ergo-compact-support` into the 4 clean micro-PR branches above.
  - Run full `make test` (`ds4_test --all`), `make cuda-regression`, and `ds4-bench` before/after CSVs on each micro-PR branch.

---

## 3. Roadmap: 1 Clean Micro-PR to `ggml-org/llama.cpp`

- **Branch:** `feat/per-layer-expert-count` (local `/tmp/llama-cpp-ergo`)
- **Goal:** Enable variable per-layer `n_expert` in `llama.cpp` via standard `ml.get_key_or_arr(LLM_KV_EXPERT_COUNT, hparams.n_expert_arr, hparams.n_layer_all, false)` (matching `n_ff_exp_arr` / `n_expert_used_arr`), unlocking Ergo and all non-uniformly pruned MoE models with 100% backwards compatibility for scalar `*.expert_count`.
- **Files:**
  - `src/llama-hparams.h` (`n_expert_arr`, `n_expert_layer(uint32_t il)`, `n_expert_max()`)
  - `src/llama-hparams.cpp` (if helpers live out-of-line)
  - `src/llama-model.cpp` (`ml.get_key_or_arr(LLM_KV_EXPERT_COUNT, ...)` + per-layer assertions)
  - `src/models/ergo.cpp` (`hparams.n_expert_layer(i)` in `load_arch_tensors` and `hparams.n_expert_layer(il)` in `build_arch_graph`)
- **Verification:** CMake CPU build (`0` warnings on modified files) + `ctest` (`test-gguf`, `test-quantize`, `test-tokenizer`, `test-arg-parser`).

---

## 4. Exact 7-Tensor GGUF Header Mapping (`ds4` <-> `llama.cpp`)

**ALL `207.49 GB` of quantized weight bytes are 100% identical** between the `ds4` Ergo GGUF and the `llama.cpp` Ergo GGUF. Only the GGUF header (7 per-layer tensor names + `ergo.*` / `tokenizer.ggml.*` KV metadata) and the tiny `8 MiB` of per-layer F32 residual-gate vectors (`post_attn_norm` / `attn_residual` / `post_ffn_norm` / `ffn_residual`, pre-fused in-place at constant payload size) differ:

| # | `ds4` Ergo GGUF Tensor Name | `llama.cpp` `LLM_ARCH_ERGO` Tensor Name | `llama-arch.cpp` Constant |
|---:|---|---|---|
| 1 | `blk.{i}.post_attn_norm.weight` | `blk.{i}.post_attention_norm.weight` (`norm * sigmoid(w)`) | `LLM_TENSOR_ATTN_POST_NORM` |
| 2 | `blk.{i}.attn_residual.weight` | `blk.{i}.attn_resid_scale.weight` (`sqrt(1+sigmoid(w)) * exp(-0.5*softplus(w))`) | `LLM_TENSOR_ATTN_RESID_SCALE` |
| 3 | `blk.{i}.post_ffn_norm.weight` | `blk.{i}.post_ffw_norm.weight` (`ffn_norm * sigmoid(w)`) | `LLM_TENSOR_FFN_POST_NORM` |
| 4 | `blk.{i}.ffn_residual.weight` | `blk.{i}.ffn_resid_scale.weight` (`sqrt(1+sigmoid(w)) * exp(-0.5*softplus(w))`) | `LLM_TENSOR_FFN_RESID_SCALE` |
| 5 | `blk.{i}.exp_probs_b.weight` | `blk.{i}.exp_probs_b.bias` | `LLM_TENSOR_FFN_EXP_PROBS_B` |
| 6 | `blk.{i}.ffn_exp_norm.weight` | `blk.{i}.ffn_post_exp_norm.weight` | `LLM_TENSOR_FFN_POST_EXP_NORM` |
| 7 | `blk.{i}.ffn_shexp_norm.weight` | `blk.{i}.ffn_post_shexp_norm.weight` | `LLM_TENSOR_FFN_POST_SHEXP_NORM` |

Metadata KV & F32 pre-fusion handled by `assembler/convert_gguf_for_llamacpp.py` (constant-RAM streaming):
- **Residual-gate F32 pre-fusion (~8 MiB across 64 layers):** Reads only the paired F32 `[n_embd]` vectors into memory, computes `branch_scale = sigmoid(w)` and `resid_scale = sqrt(1 + branch_scale) * exp(-0.5 * softplus(w))` in `float64` -> `float32`, and patches those exact offsets during 16 MiB chunked streaming.
- **Ergo KV metadata:**
  - `ergo.expert_count`: scalar `UINT32` -> `ARRAY[UINT32]` populated from `ergo.layer_expert_counts` (for `LLM_KV_EXPERT_COUNT` via `get_key_or_arr`).
  - Required `llama.cpp` `ergo.*` keys added if absent (preserving existing values): `ergo.expert_gating_func = 2` (`UINT32`), `ergo.expert_weights_scale = 1.0` (`FLOAT32`), `ergo.expert_weights_norm = true` (`BOOL`), `ergo.expert_shared_count = 1` (`UINT32`), `ergo.attention.sliding_window = 512` (`UINT32`), `ergo.leading_dense_block_count = 1` (`UINT32`), `ergo.attention.layer_norm_rms_epsilon = 1e-6` (`FLOAT32`), and `ergo.attention.sliding_window_pattern` (`ARRAY[BOOL]`, `[(il + 1) % global_period != 0 for il in range(block_count)]`).
- **Tokenizer metadata (`bpe`/`ergo` -> `llama` SPM):**
  - Optional `--tokenizer-model PATH` loads SentencePiece `tokenizer.model` (`tokens`, `scores`, `token_type`, `add_space_prefix`) and sets `tokenizer.ggml.model = "llama"` while removing `tokenizer.ggml.pre` and `tokenizer.ggml.merges`.
  - Without `--tokenizer-model`, when `tokenizer.ggml.model == "bpe"` and `tokenizer.ggml.pre == "ergo"`, converts `tokenizer.ggml.model` -> `"llama"`, removes `tokenizer.ggml.pre` and `tokenizer.ggml.merges`, adds `tokenizer.ggml.scores` (`0.0` for special/byte tokens, `-float(idx)` for normal tokens) and `tokenizer.ggml.add_space_prefix = false` if absent.
