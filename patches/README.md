# Phase 3 & Discrete-CUDA Runtime Patches (`ds4` — `exp/ergo-compact-support`)

## Patch Artifacts
- `0001-Ergo-compact-runtime-support-for-Candidate-G-Q8_0-Q4.patch` (`git format-patch` from `origin/ergo`, commit `7b98e6c`)
- `0002-Ergo-discrete-CUDA-device-VRAM-slabs-async-pinned-H2.patch` (commit `06bb5f1`: discrete-CUDA device VRAM slabs, async pinned H2D uploader, `O_DIRECT` auto-suppression, `POSIX_FADV_DONTNEED` + L1..L4 pinning)
- `0003-Ergo-CUDA-shared-IQ2-grid-popc-signs-vectorized-Q8-Q.patch` (commit `05d70b0`: shared `IQ2_XXS` grid + `__popc` parity signs, compile-time `<TYPE>` specialized `float4` projections, 8-worker H2D + double-buffered pinned DMA, native `sm_120`)
- `0004-Ergo-CUDA-Split-K-Flash-Decoding-65x-parallel-float4.patch` (commit `b423b56`: Split-K Flash-Decoding for `ERGO_ATTN`, multi-warp/multi-block `float4` `ergo_rows`, `ERGO_GATHER` skip at `b=1`, 8-warp `kernel_ergo_project_t`, zero per-layer `malloc/free`, decode-only SP-MoE prefetch)
- `exp-ergo-compact-support.diff` (combined diff from `7d40ef8` through `06bb5f1`)

## Git Lineage (`/tmp/ds4-runtime`)
- **Branch:** `exp/ergo-compact-support` (isolated from `feat/ergo-dspark`; zero pushes to `antirez/ds4`)
- **Base commit:** `7d40ef8` (`origin/ergo`)
- **Head commit:** `b423b56` (`7b98e6c` Patch 0001 + `06bb5f1` Patch 0002 + `05d70b0` Patch 0003 + `b423b56` Patch 0004)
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
