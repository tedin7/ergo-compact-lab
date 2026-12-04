# Phase 3 & Discrete-CUDA Runtime Patches (`ds4` — `exp/ergo-compact-support`)

## Patch Artifacts
- `0001-Ergo-compact-runtime-support-for-Candidate-G-Q8_0-Q4.patch` (`git format-patch` from `origin/ergo`, commit `7b98e6c`)
- `0002-Ergo-discrete-CUDA-device-VRAM-slabs-async-pinned-H2.patch` (commit `06bb5f1`: discrete-CUDA device VRAM slabs, async pinned H2D uploader, `O_DIRECT` auto-suppression, `POSIX_FADV_DONTNEED` + L1..L4 pinning)
- `0003-Ergo-CUDA-shared-IQ2-grid-popc-signs-vectorized-Q8-Q.patch` (commit `05d70b0`: shared `IQ2_XXS` grid + `__popc` parity signs, compile-time `<TYPE>` specialized `float4` projections, 8-worker H2D + double-buffered pinned DMA, native `sm_120`)
- `0004-Ergo-CUDA-Split-K-Flash-Decoding-65x-parallel-float4.patch` (commit `b423b56`: Split-K Flash-Decoding for `ERGO_ATTN`, multi-warp/multi-block `float4` `ergo_rows`, `ERGO_GATHER` skip at `b=1`, 8-warp `kernel_ergo_project_t`, zero per-layer `malloc/free`, decode-only SP-MoE prefetch)
- `0005-Ergo-CUDA-adaptive-4-row-matvec-fused-up-ReLU2-pinne.patch` (commit `b15a6ef`: shape-adaptive 4-row/warp & 8-row/block projections, fused `up+ReLU²`, pinned host router buffers + `cudaMemcpyAsync`, skip 63 redundant `ergo_fence()` calls on CUDA, `2.5 GiB` slab headroom)
- `0006-Ergo-CUDA-2-tier-exact-VRAM-slabs-GQA-shared-KV-attn.patch` (commit `da2f397`: 2-tier exact-size VRAM slabs, GQA 8:1 shared-KV Split-K Flash-Decoding, fused `ds4_gpu_ergo_mix_norm`, overlapped `ergo_shared` with non-blocking `ds4_gpu_ergo_read_async` + CPU routing)
- `0007-Ergo-CUDA-O-1-LRU-batched-b-1-ERGO_ROUTE-8x-float4-G.patch` (commit `0432098`: O(1) doubly-linked LRU per tier, batched `b=1` `ds4_gpu_ergo_route_batch_b1`, `float4` KV tile loads + 1-warp/head `kernel_ergo_prep_b1_fast`, configurable `ergo_host_pin_reserve`)
- `0008-Ergo-CUDA-sub-expert-parallel-H2D-striping-12-.patch` (commit `6dfa820`: sub-expert 4-way parallel H2D striping across 12 reader workers `ERGO_IO_WORKERS=12`)
- `0009-ergo-cuda-OPT9-SLRU-cache-expert-weighted-Tier1-16-w.patch` (commit `10351b9`: OPT9 SLRU cache, expert-weighted Tier1, 16-worker adaptive striping, `MULTI_B1` `2.00–2.31x`, `SUM_MIX_NORM_B1`)
- `0010-ergo-cuda-OPT10-L2-pinned-host-RAM-expert-cache-zero.patch` (commit `61743ca`: OPT10.1 L2 pinned host-RAM expert cache, zero-CPU-wait PCIe Gen5 DMA, prefill L2 + startup preload)
- `0011-ergo-cuda-OPT11-residual-lookahead-L-1-router-specul.patch` (commit `2a0a545`: OPT11 residual-lookahead L+1 router speculation with non-polluting scratch DMA and D2D promotion, `spec_k=6, max_dma=2` default)
- `exp-ergo-compact-support.diff` (combined diff from `7d40ef8` through `06bb5f1`)

## Git Lineage (`/tmp/ds4-runtime`)
- **Branch:** `exp/ergo-compact-support` (isolated from `feat/ergo-dspark`; zero pushes to `antirez/ds4`)
- **Base commit:** `7d40ef8` (`origin/ergo`)
- **Head commit:** `2a0a545` (`7b98e6c` Patch 0001 + `06bb5f1` Patch 0002 + `05d70b0` Patch 0003 + `b423b56` Patch 0004 + `b15a6ef` Patch 0005 + `da2f397` Patch 0006 + `0432098` Patch 0007 + `6dfa820` Patch 0008 + `10351b9` Patch 0009 + `61743ca` Patch 0010 + `2a0a545` Patch 0011)
- **Patch 0001 diff stat:** `10 files changed, 1504 insertions(+), 167 deletions(-)`

## Touched Files & Scope
- `metal/ergo.metal`, `ds4_ergo_gpu_impl.h`: added `Q8_0` (`type 8`) and `Q4_K` (`type 12`) GPU projection kernels/dispatch (CUDA/HIP/Metal) and `CUBLAS_COMPUTE_32F_PEDANTIC` fix for `ergo_bf16_matmul_cuda` on A100 `sm_80`.
- `ds4_ergo_graph.inc`: non-routed `Q8_0`/`Q4_K` + `token_embd` row dequantization (`F32`/`Q8_0`/`Q4_K`), per-layer routed `IQ2_XXS`/`Q2_K`, non-uniform `ergo.layer_expert_counts` + flat `ergo.expert_preload_order` mapping, exact-byte `all_resident` allocation, lossless SP-MoE async next-layer prefetch (`--ssd-streaming`), and opt-in `--reuse-gating`.
- `ds4.h`, `ds4.c`, `ds4_cli.c`, `ds4_server.c`, `ds4_help.c`: `reuse_gating_alpha` option/CLI/server plumbing (forced OFF at `--temp 0` and in `ds4_engine_generate_argmax`) and `config_validate_ergo` updates.
- `tests/test_ergo_gpu.c`: added `Q8_0` (`W=768`, `W=288`) and `Q4_K` kernel tests.
- `tests/test_ergo_compact.c`: pure-C Phase 3 QA & benchmark harness (`--oracle`, `--parity`, `--bench`).
- **Patch 0002 (`06bb5f1` — `ds4_ergo_gpu.h`, `ds4_ergo_gpu_impl.h`, `ds4_ergo_graph.inc`):**
  1. Pure device `cudaMalloc` (`ds4_gpu_tensor_alloc`) for non-Spark discrete CUDA (`!ds4_gpu_device_is_spark()`, overridable via `DS4_ERGO_FORCE_MANAGED`) + two contiguous device slabs (`slot_up_slab`, `slot_down_slab`) sliced with `ds4_gpu_tensor_view` (eliminating ~12.5 GiB of 2 MiB VMM alignment waste and lazy inference-time `cudaMalloc` calls) + 4 GiB discrete-CUDA VRAM headroom in `ergo_memory_budget`.
  2. Non-blocking per-thread async pinned H2D uploader (`ds4_ergo_uploader`: `cudaStreamNonBlocking` + `cudaMallocHost` 16 MiB staging with `posix_memalign`/`malloc` fallback) so expert uploads overlap stream 0 compute without synchronizing stream 0.
  3. Automatic `O_DIRECT` suppression on discrete CUDA when `host_bytes + budget >= model.size` (overridable via `DS4_ERGO_FORCE_DIRECT`) so large prefills use the Linux OS page cache instead of bypassing it to disk.
  4. `POSIX_FADV_DONTNEED` eviction of VRAM-resident weights (`~17.5 GiB`, excluding mmap'd `E_BIAS`) after `ergo_model_load`, plus automatic VRAM pinning of leading MoE layers (`L1..L4`, 1,024 expert pairs = `18.75 GiB`, `age = UINT64_MAX`, evicted from page cache) so the remaining `155.23 GiB` of experts fit 100% inside the `173 GiB` Linux OS page cache (`+17.8 GiB` headroom).
- **Patch 0003 (`05d70b0` — 100%-lossless `IQ2_XXS` / vectorized projections / H2D pipeline):**
  1. Eliminated 32-way `__constant__` serialization in `metal/ergo.metal` `IQ2_XXS` via 2 KB split `__shared__` (`s_grid_lo[256]`, `s_grid_hi[256]`) + 1-cycle `__popc` parity signs (128/128 bit-identical to `cuda_ksigns_iq2xs`).
  2. Added compile-time `<TYPE>` specialized `kernel_ergo_project_t` / `kernel_ergo_project4_t`, `float4` (`LDG.128`) activation loads for `IQ2_XXS`/`Q2_K`/`Q4_K`/`Q8_0`, and 8-block unrolled `Q8_0`.
  3. Upgraded H2D uploader to 8 reader workers (`ERGO_IO_WORKERS=8`) + double-buffered overlapped `up`/`down` pinned DMA (`buf[2]`, single `cudaStreamSynchronize`); optional `DS4_ERGO_MMAP_COPY=1` (`pread` kept default because cold `MAP_PRIVATE` page faults serialize on `mmap_lock`).
  4. Built natively with `CUDA_ARCH=sm_120` (`-gencode arch=compute_120a,code=sm_120a`).
- **Patch 0004 (`b423b56` — 100%-lossless Split-K Flash-Decoding, `float4` `ergo_rows`, 8-warp projections, zero-alloc decode):**
  1. **Split-K Flash-Decoding for `ERGO_ATTN`** (`b=1`, `len >= 64`, up to 32 splits -> up to 2,048 blocks, exact FP32 online-softmax reduction).
  2. **Multi-warp 512-thread `float4` `kernel_ergo_rows_reduce_fast` & multi-block `float4` `kernel_ergo_rows_elem_fast`**, plus skipping redundant `ERGO_GATHER` when `rows==1 && map[0]==0`.
  3. **8-warp (`256` threads/block) `kernel_ergo_project_t`** for higher GDDR7 & `LDG.128` saturation.
  4. **Zero per-layer `malloc/free`** (`router_ids`, `router_cursor`, `map_row_views[64]`) + **decode-only (`b==1`) SP-MoE prefetch** so prefill does not trip the `<25%` prefetch circuit breaker.
- **Patch `0005` (`b15a6ef` — 100%-lossless adaptive 4-row matvec, fused `up+ReLU²`, pinned router, `2.5 GiB` headroom):**
  1. Shape-adaptive `kernel_ergo_project_b1_4r<TYPE, RELU2>` (4 rows/warp, 32 rows/block for `rows >= 8192`) + `kernel_ergo_project_t_act<TYPE, RELU2>` (8 rows/block for `rows < 8192` to saturate 188 Blackwell SMs).
  2. Fused `ds4_gpu_ergo_project_relu2` (eliminates 567 kernel launches + VRAM round-trips/tok).
  3. Pinned host router buffers (`cudaHostAlloc`) + `cudaMemcpyAsync` for `map`/`prob`, skipping 63 redundant `ergo_fence()` calls on CUDA, and reducing VRAM slab headroom to `2.5 GiB` (`+82` VRAM slots).
- **Patch `0006` (`da2f397` — 100%-lossless 2-tier exact VRAM slabs, GQA 8:1 shared-KV, fused `MIX_NORM`, async D2H):**
  1. 2-tier exact-size VRAM dynamic expert slab pool (`16.50 MiB` `IQ2_XXS` vs `18.75 MiB` `Q2_K`, eliminating `~6.4 GiB` padding -> `4,295`–`4,299` VRAM slots, `+445` slots vs `OPT4`'s `3,850`).
  2. GQA 8:1 shared-KV Split-K Flash-Decoding (`kernel_ergo_attn_split_gqa`, 8 Q-heads/block sharing 4-token KV tiles in `__shared__`).
  3. Fused `ds4_gpu_ergo_mix_norm` (`kernel_ergo_mix_norm_fast`, register-cached `saved[4]`, eliminating 127 launches/tok).
  4. Overlapped `ergo_shared` with non-blocking `ds4_gpu_ergo_read_async` (`scores` D2H on dedicated stream) + CPU routing (`b==1` CUDA).
- **Patch `0007` (`0432098` — 100%-lossless O(1) LRU, batched `b=1` `ERGO_ROUTE`, `float4` GQA, `ERGO_PREP_B1`):**
  1. O(1) doubly-linked LRU per dynamic tier (eliminating linear scan of 3,000+ slots per miss).
  2. Batched `b=1` `ds4_gpu_ergo_route_batch_b1` (`<<<8, 512>>>`, `down_proj` writes directly to `s->routes[slot]`, eliminating 441 launches + `s->expert_y` round-trip/tok).
  3. `float4` cooperative KV tile loads in `kernel_ergo_attn_split_gqa` + 1-warp-per-head `kernel_ergo_prep_b1_fast`.
  4. Configurable host page-cache reserve `ergo_host_pin_reserve` (`DS4_ERGO_PIN_RESERVE_GB`).
- **Patch `0008` (`6dfa820` — 100%-lossless sub-expert 4-way parallel H2D striping):**
  1. Sub-expert 4-way parallel H2D striping across 12 reader workers (`ERGO_IO_WORKERS=12`): dynamically splits each miss's `up` & `down` into 4096-byte aligned half-slices when `missing <= 3` (4 sub-jobs/miss) or 2 slices when `missing <= 6`, addressing the measured single-thread `pread` bottleneck (`15.44 GB/s` / `1.121 ms/pair` -> `42.82 GB/s` / `0.404 ms/pair` at 4 threads = `2.77x` faster miss latency).
- **Patch `0009` (`10351b9` — `OPT9`: 100%-lossless SLRU cache, expert-weighted Tier1, 16-worker adaptive striping, `MULTI_B1`, `SUM_MIX_NORM_B1`):**
  1. Segmented LRU (SLRU) expert cache + expert-weighted Tier1 VRAM pinning, 16-worker adaptive H2D striping, fused `SUM_MIX_NORM_B1`, and multi-expert `b=1` (`MULTI_B1`) projection kernels.
- **Patch `0010` (`61743ca` — `OPT10.1`: 100%-lossless L2 pinned host-RAM expert cache, zero-CPU-wait PCIe Gen5 DMA, prefill L2 + startup preload):**
  1. L2 pinned host-RAM expert cache (`DS4_ERGO_HOST_CACHE_GB=160`, `DS4_ERGO_PIN_RESERVE_GB=28` -> `154.00 GiB` / `9,110` slots 100% preloaded via `DS4_ERGO_HOST_PRELOAD=1`), zero-CPU-wait PCIe Gen5 DMA (`56.62 GB/s` H2D, `DS4_ERGO_NO_PREFETCH=1`), and prefill L2 + startup preload.
- **Patch `0011` (`2a0a545` — `OPT11`: 100%-lossless residual-lookahead `L+1` router speculation with non-polluting scratch DMA and D2D promotion):**
  1. Residual-lookahead `L+1` router speculation (`ds4_ergo_gpu.h`, `ds4_ergo_gpu_impl.h`, `ds4_ergo_graph.inc`; `411 insertions(+), 42 deletions(-)`), using non-polluting scratch DMA and D2D promotion (`spec_k=6, max_dma=2` default).

## Verification Summary (Patch 0001 — Colab `NVIDIA A100-SXM4-40GB`, `sm_80`, CUDA 13.0)
- **Compilation:** 0 errors, 0 new warnings (`ds4`, `ds4_cpu.o`, `libds4quants.so`, `test_ergo_gpu`, `test_ergo_session`, `test_ergo_cli`, `test_ergo_compact`).
- **Test suites:** `make test-ergo-quant` PASS; `make test-ergo-gpu` **35/35 PASS**; `tests/test_ergo_session` PASS; `tests/test_ergo_cli` PASS.
- **`compute-sanitizer --tool memcheck` (5 suites):** **0 errors** across `test_ergo_gpu`, `test_ergo_compact --oracle`, `test_ergo_compact --parity`, `test_ergo_session`, and `./ds4 --ssd-streaming`.
- **Oracle & Parity:** 6L Candidato G Compact vs pure-NumPy GGUF oracle `min_cosine = 0.99993205`, `top1 = 8/8`, `0 NaN/Inf`, 5/5 streaming/prefetch `memcmp == 0`, `./ds4 --temp 0` vs `--temp 0 --reuse-gating 0.25` byte-identical stdout.
- **8L Mini-Ergo 3-run median benchmarks:** resident `+25.4%` prefill (`5376.8 -> 6745.0` tok/s) / `+4.1%` decode (`431.9 -> 449.6` tok/s), `-44.2%` file size (`40.00 -> 22.31 MiB`), `-44.8%` GPU weights (`36.85 -> 20.36 MiB`); tight `--ssd-streaming` (`cache=16`) prefetch ON `+26.9%` decode (`70.6 -> 89.6` tok/s); `--reuse-gating 0.25` `+8.3%` decode (`89.6 -> 97.0` tok/s).

## Verification Summary (Patch 0002 — Colab G4 `NVIDIA RTX PRO 6000 Blackwell Server Edition`, `sm_120`, CUDA 13.0, 95.6 GiB VRAM, 176 GiB RAM)
- **Test suite:** `make test-ergo-gpu` **35/35 PASS**.
- **Host RAM (`ds4-server` `VmHWM`/`VmRSS`):** **`93 GiB` -> `0.41 GiB`** (`-99.5%`, `+90 GiB` reclaimed for Linux OS page cache -> `173 GiB` available).
- **VRAM usage:** **`93,299 / 97,887 MiB`** (`4.5 GiB` clean headroom; `3,850` expert pairs = `70.50 GiB`, of which `1,024` pairs / `18.75 GiB` pinned for `L1..L4`).
- **Prefill (61 tok):** **`0.17 tok/s` (`424.7s`) -> `8.10–10.58 tok/s` (`5.77–7.53s`)** (**`48×–62×` faster**).
- **Warm decode:** **`0.11–0.13 tok/s` -> `1.89–2.17 tok/s` avg (`2.94 tok/s` peak chunk)** (**`15×–23×` faster**).
- **Level 2 QA:** Full 52/52 suite (`--think-mode default --max-tokens 2048`) running on `ergo-fast-g4` (`phase4_g4_full52_qa.json`).

## Verification Summary (Patches 0003 & 0004 — 2026-12-04, `NVIDIA RTX PRO 6000 Blackwell`, `sm_120`, CUDA 13.0)
- **Test suite:** `make test-ergo-gpu` **35/35 PASS** (`~2e-6` max error); `IQ2_XXS` `__popc` parity signs 128/128 bit-identical to `cuda_ksigns_iq2xs`.
- **Root cause (per-kernel micro-benchmark on Blackwell `sm_120`):** `ERGO_ATTN` (16 blocks on 188 SMs, serial loop over KV sequence: `142.28 ms/tok` at `pos=1024`, `546.19 ms/tok` at `pos=3072`) and 1-warp `ergo_rows` (`151.11 ms/tok`, including `41.35 ms/tok` for redundant `ERGO_GATHER` at `b=1`) together accounted for **83% of total decode time**.
- **Split-K Flash-Decoding (`ERGO_ATTN`, `b=1`):**
  - `pos=128`: `15.03 ms -> 2.37 ms` (**`6.3×` faster**)
  - `pos=1024`: `142.28 ms -> 3.57 ms` (**`39.9×` faster**)
  - `pos=3072`: `546.19 ms -> 8.40 ms` (**`65.0×` faster**)
  - Exact CPU-vs-GPU parity: `max_abs_err = 1.9e-6 .. 3.8e-6` PASS (including KV ring wrap `pos=300, cap=256`).
- **`ergo_rows` (`b=1`):**
  - `TOTAL ergo_rows`: **`151.11 ms -> 8.67 ms` (`17.4×` faster)** (`ERGO_GATHER` `41.35 ms -> 0 ms`, `ERGO_ROUTE` `51.81 -> 4.36 ms`, `ERGO_RELU2` `23.01 -> 1.50 ms`, `ERGO_MIX` `14.29 -> 1.34 ms`, `ERGO_NORM` `12.58 -> 1.20 ms`, `ERGO_SUM` `8.06 -> 0.28 ms`).
  - Exact CPU-vs-GPU parity: `ERGO_MIX max_abs_err = 3.58e-7` PASS, `ERGO_SUM max_abs_err = 0.000e+00` PASS.
- **8-warp (`256` threads/block) `kernel_ergo_project_t` & H2D bandwidth:**
  - `Q8_0 head`: **`1,418.5 GB/s`** (79% of Blackwell `1,792 GB/s` GDDR7 peak)
  - `Q4_K shared`: **`1,060.3 GB/s`**; `Q8_0 QKV`: **`922.6 GB/s`**
  - `IQ2_XXS down`: `0.059 -> 0.046 ms` (**+28%**)
  - `Pinned H2D`: **`54.1 GB/s`** (PCIe Gen5)

## Verification Summary (Patches `0005`–`0008` — `NVIDIA RTX PRO 6000 Blackwell`, `sm_120a`)
- **Patch `0005` (`b15a6ef`):**
  - Build & tests: `0` warnings (`sm_120a`), `make test-ergo-gpu` **35/35 PASS**, fused `up+ReLU²` **`0.000e+00` BIT-EXACT PASS**.
  - Micro-bench: `IQ2_XXS down` `0.046 -> 0.019 ms` (`2.42x`), `Q2_K down` `0.046 -> 0.021 ms` (`2.19x`), `Q8_0 QKV` `0.090 -> 0.029 ms` (`3.10x`, `2,877.7 GB/s` L2), `Q8_0 O` `0.078 -> 0.029 ms` (`2.69x`); total GPU compute roofline `~35 ms/tok` (`~28.5 tok/s`).
- **Patch `0006` (`da2f397`):**
  - Build & tests: `make cpu` `0` warnings, `sm_120a` `0` warnings, `make test-ergo-gpu` **35/35 PASS**.
  - Parity & micro-bench: `MIX_NORM` `0.000e+00` BIT-EXACT (`1.310 -> 0.787 ms/tok`, `1.67x`), `ASYNC_D2H` `0.000e+00` BIT-EXACT, `GQA ERGO_ATTN` parity `1.19e-7` (`0.000e+00` on KV ring wrap), `ctx=128`: `1.82 ms`, `ctx=1024`: `2.59 ms` (`54.9x` vs upstream), `ctx=3072`: `5.57 ms` (`98.0x` vs upstream).
- **Patch `0007` (`0432098`):**
  - Build & tests: `make cpu` `0` warnings, `sm_120a` `0` warnings, `make test-ergo-gpu` **35/35 PASS**.
  - Parity & micro-bench: `ROUTE_BATCH` `0.000e+00` BIT-EXACT (`2.065 -> 0.258 ms/tok`, `8.00x`), `GQA float4 ERGO_ATTN` `ctx=128`: `1.70 ms`, `ctx=1024`: `2.46 ms` (`57.8x`), `ctx=3072`: `5.24 ms` (**`104.3x`** vs upstream `546.2 ms`), `ERGO_PREP_B1`: `0.132 ms/tok`.
  - Live G4 end-to-end `OPT7`: prefill **`148.10 tok/s`** (`2,048` chunk, `+10.9%` vs `OPT4`, **`871x`** vs baseline), `ctx=3,496` decode **`9.61 tok/s`** (`10.00 tok/s` chunk).
- **Patch `0008` (`6dfa820`):**
  - Build: `make cpu` `0` warnings, `sm_120a` `0` warnings.
  - Live G4 warm-RAM `OPT8` on **Candidate H-v2** (`207,502,737,408` bytes / `193.252 GiB`, `qa/opt8_warm_clean_bench.json`):
    - Clean warm-RAM: **`13.51–14.21 tok/s`** decode (`opt8_warm_code_512`: `13.51 tok/s`, `0.78 MB` disk; `opt8_warm_code2_512`: `13.61 tok/s`, `0.47 MB` disk; `opt8_warm_niah_3.4k`: `14.21 tok/s`, `34.89 MB` disk, prefill `136.87 tok/s`).
    - Sustained QA telemetry: **`15.46 tok/s`** sustained avg decode, **`18.03 tok/s`** peak chunk, prefill **`149.70 tok/s`**.

## Verification Summary (Patches `0009`–`0010` — `NVIDIA RTX PRO 6000 Blackwell`, `sm_120a`)
- **Build & tests (`OPT9` + `OPT10.1`):** `make cpu` `0` warnings, `sm_120a` `0` warnings, `make test-ergo-gpu` **35/35 PASS**.
- **Patch `0009` (`10351b9`, `OPT9` micro-bench):**
  - `MULTI_B1`: `IQ2_XXS` **`2.00x`** (`13.79 -> 6.90 ms`), `Q2_K` **`2.31x`** (`20.85 -> 9.01 ms`), **`0.000e+00`** bit-exact parity.
- **Patch `0010` (`61743ca`, `OPT10.1` live G4 on Candidate H-v2 `207,502,737,408` bytes, `qa/opt10_1_bench_results.json`):**
  - **Config:** `4,295` VRAM slots (`71.98 GiB`) + `9,110` L2 pinned host-RAM slots (`154.00 GiB`, 100% preloaded), PCIe Gen5 x16 (`56.62 GB/s` H2D), `DS4_ERGO_NO_PREFETCH=1`.
  - **Parity vs `OPT8`:** **`5/5` PASS**, **`5/5` exact char match (`5,730` total chars matched)** across `py_01_two_sum`, `math_04`, `math_14`, `json_01`, `niah_1024`.
  - **Live throughput:** **`19.28–20.76 tok/s`** sustained decode (`opt10_code_512`: `19.28 tok/s`, `opt10_code2_512`: `19.64 tok/s` / `21.55 tok/s` peak chunk, `opt10_italian_400`: **`20.76 tok/s`** / **`22.08 tok/s` peak chunk**), **`19.86 tok/s`** @ `ctx=3525` (`opt10_niah_3.4k`, prefill `137.02 tok/s`), `0.00–0.03 GB` `rchar`.

## Verification Summary (Patch `0011` — `OPT11` Apples-to-Apples Live Sweep on `ergo-fast-g4`, `NVIDIA RTX PRO 6000 Blackwell sm_120a`)
- **Config (`qa/opt11_sweep_results.json`):** Candidate H-v2 (`207.50 GB`), `1x RTX PRO 6000 Blackwell 96 GiB`, `4,268` VRAM slots + `9,110` L2 pinned slots (`154 GiB`), `0.00 GiB` disk I/O.
- **Apples-to-apples sweep:**
  - `G_slru_base` (`OPT10.1`, `spec=0`): `code_512=18.99`, `it_400=19.94`, `code2_512=18.85`, **`avg=19.26 tok/s`**.
  - `H_slru_spec1_k5` (`spec_k=5, max_dma=1`): `code_512=20.08`, `it_400=20.95`, `code2_512=20.10`, **`avg=20.38 tok/s`** (`+5.8%`, exact char parity `3/3`, `L+1` spec precision `71.9%` = `34,397/47,850`).
  - `I_slru_spec2_k6` (`spec_k=6, max_dma=2`, default in Patch `0011`): `code_512=20.16`, `it_400=20.94`, `code2_512=20.09`, **`avg=20.40 tok/s`** (`+5.9%`, peak chunk **`21.77 tok/s`**, exact char parity `3/3`, `L+1` spec precision `64.9%` = `53,135/81,909`).
  - `K_slru_spec2_k8` (`spec_k=8, max_dma=2`): `avg=20.20 tok/s`, parity `3/3`.
  - `J_slru_spec3_k7` (`spec_k=7, max_dma=3`): `avg=19.70 tok/s`, parity `3/3`.
  - `L_slru_spec4_k8` (`spec_k=8, max_dma=4`): `avg=18.82 tok/s` (HOL blocking), parity `3/3`.
- **Rejected experiments (dropped cleanly before committing Patch `0011`):** `LFU-bypass` (`-5.2%` to `-6.9%` vs pure SLRU) and `N-gram b=4` (`14.7 tok/s`, lost exact parity).
- **Physics analysis:** At `20.4–20.95 tok/s` (`~48 ms/tok`), decode spends `~20 ms` in GPU compute + `~28 ms` in PCIe Gen5 x16 DMA at `56.6 GB/s` (`90%` of the Gen5 x16 physical ceiling).
