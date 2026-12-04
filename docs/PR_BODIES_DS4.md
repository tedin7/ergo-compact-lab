# `antirez/ds4` Micro-PR Bodies (Local Preparation)

Target branch base: `origin/ergo` (`7d40ef8`)  
Machine: `1x NVIDIA RTX PRO 6000 Blackwell 96 GB + 176 GB RAM, PCIe Gen5 x16`  
Backend: `CUDA sm_120`  
Model quant: `Ergo-1.0-Compact 207.50 GB, IQ2_XXS/Q2_K/Q4_K/Q8_0`  

---

## Micro-PR 1: Compact Ergo Format & Mixed-Quant Support

### Summary
Adds runtime support for non-uniformly pruned, mixed-precision Ergo compact GGUF models (`ergo.layer_expert_counts`, `ergo.expert_preload_order`, per-layer `IQ2_XXS`/`Q2_K` routed experts, and `Q8_0`/`Q4_K` non-routed weights). Also fixes `CUBLAS_COMPUTE_32F_PEDANTIC` handling on `sm_80`, adds lossless SP-MoE async prefetch, and adds opt-in `--reuse-gating`.

### Files
- `ds4.h`, `ds4.c`, `ds4_cli.c`, `ds4_server.c`, `ds4_help.c`
- `ds4_ergo_graph.inc`, `ds4_ergo_gpu_impl.h`, `metal/ergo.metal`
- `tests/test_ergo_gpu.c`, `tests/test_ergo_compact.c`

### Verification
- **Machine / Backend:** `1x NVIDIA RTX PRO 6000 Blackwell 96 GB + 176 GB RAM, PCIe Gen5 x16` / `CUDA sm_120` (also verified `sm_80`)
- **Model Quant:** `Ergo-1.0-Compact 207.50 GB, IQ2_XXS/Q2_K/Q4_K/Q8_0`
- **Commands Run:**
  ```sh
  make clean && make
  make cpu
  make test-ergo-gpu
  ./ds4_test --server
  make cuda-regression
  ```
- **Results:**
  - `make cpu`: 0 warnings
  - `make test-ergo-gpu`: `35/35 PASS`
  - `ds4_test --server`: PASS
  - `compute-sanitizer --tool memcheck`: 0 errors across 5 suites
  - NumPy GGUF oracle: `min_cosine = 0.99993205`
  - Lossless parity: `100%` char-for-char match (reference baseline)
- **Speed (`ds4-bench`):** `[PENDING: ds4-bench before/after CSV]`

---

## Micro-PR 2: Discrete-CUDA 2-Tier VRAM Slabs, SLRU & L2 Pinned Host-RAM Cache

### Summary
Replaces `cudaMallocManaged` thrashing on discrete CUDA GPUs (`!ds4_gpu_device_is_spark()`) with pure `cudaMalloc` 2-tier exact-size VRAM expert slabs (`16.50 MiB` `IQ2_XXS` / `18.75 MiB` `Q2_K`), an O(1) doubly-linked SLRU cache with expert-weighted Tier 1 pinning, `POSIX_FADV_DONTNEED` + `O_DIRECT` auto-suppression, an L2 pinned host-RAM expert cache (`DS4_ERGO_HOST_CACHE_GB`, `DS4_ERGO_HOST_PRELOAD`), and non-blocking sub-expert striped async H2D DMA over PCIe Gen5 x16 (`56.62 GB/s`).

### Files
- `ds4_ergo_gpu.h`, `ds4_ergo_gpu_impl.h`, `ds4_ergo_graph.inc`

### Verification
- **Machine / Backend:** `1x NVIDIA RTX PRO 6000 Blackwell 96 GB + 176 GB RAM, PCIe Gen5 x16` / `CUDA sm_120`
- **Model Quant:** `Ergo-1.0-Compact 207.50 GB, IQ2_XXS/Q2_K/Q4_K/Q8_0`
- **Commands Run:**
  ```sh
  make clean && make
  make cpu
  make test-ergo-gpu
  ./ds4_test --server
  make cuda-regression
  ```
- **Results:**
  - `make cpu` and CUDA `sm_120` build: 0 warnings
  - `make test-ergo-gpu`: `35/35 PASS`, `ds4_test --server`: PASS
  - Steady-state decode disk I/O reduced to `0.00 GiB` with L2 pinned host-RAM cache (`154.00 GiB` / `9,110` slots)
  - Lossless parity: `100%` char-for-char match (`5/5` prompts, `5,730` chars)
- **Speed (`ds4-bench`):** `[PENDING: ds4-bench before/after CSV]`

---

## Micro-PR 3: Lossless Blackwell/CUDA Compute Kernels

### Summary
Adds lossless CUDA compute kernel optimizations for Ergo decode: 2 KB `__shared__` `IQ2_XXS` grid + `__popc` parity signs, compile-time `<TYPE>` specialized `float4` projections, 4-row/warp `b=1` matvec + `MULTI_B1`, fused `up+ReLU^2`, fused `MIX_NORM` / `SUM_MIX_NORM_B1`, batched `b=1` `ERGO_ROUTE`, and GQA 8:1 shared-KV `float4` Split-K Flash-Decoding.

### Files
- `metal/ergo.metal`, `ds4_ergo_gpu.h`, `ds4_ergo_gpu_impl.h`, `ds4_ergo_graph.inc`, `tests/test_ergo_gpu.c`

### Verification
- **Machine / Backend:** `1x NVIDIA RTX PRO 6000 Blackwell 96 GB + 176 GB RAM, PCIe Gen5 x16` / `CUDA sm_120`
- **Model Quant:** `Ergo-1.0-Compact 207.50 GB, IQ2_XXS/Q2_K/Q4_K/Q8_0`
- **Commands Run:**
  ```sh
  make clean && make
  make cpu
  make test-ergo-gpu
  ./ds4_test --server
  make cuda-regression
  ```
- **Results:**
  - `make cpu` and CUDA `sm_120` build: 0 warnings
  - `make test-ergo-gpu`: `35/35 PASS`, `ds4_test --server`: PASS
  - Kernel parity: `0.000e+00` bit-exact on `up+ReLU^2`, `MIX_NORM`, `ROUTE_BATCH`, and `MULTI_B1`; `<= 3.8e-6` max abs error on Split-K Flash-Decoding (including KV ring wrap)
  - Lossless parity: `100%` char-for-char match
- **Speed (`ds4-bench`):** `[PENDING: ds4-bench before/after CSV]`

---

## Micro-PR 4: Residual-Lookahead `L+1` Router Speculation (`OPT11`)

### Summary
Adds residual-lookahead `L+1` router speculation (`OPT11`, default `spec_k=6, max_dma=2`) to prefetch likely next-layer routed experts into non-polluting scratch DMA buffers with D2D promotion on hit.

### Files
- `ds4_ergo_gpu.h`, `ds4_ergo_gpu_impl.h`, `ds4_ergo_graph.inc`

### Verification
- **Machine / Backend:** `1x NVIDIA RTX PRO 6000 Blackwell 96 GB + 176 GB RAM, PCIe Gen5 x16` / `CUDA sm_120`
- **Model Quant:** `Ergo-1.0-Compact 207.50 GB, IQ2_XXS/Q2_K/Q4_K/Q8_0`
- **Commands Run:**
  ```sh
  make clean && make
  make cpu
  make test-ergo-gpu
  ./ds4_test --server
  make cuda-regression
  ```
- **Results:**
  - `make cpu` and CUDA `sm_120` build: 0 warnings
  - `make test-ergo-gpu`: `35/35 PASS`, `ds4_test --server`: PASS, `cuda_long_context_smoke`: PASS
  - `L+1` speculation precision: `64.9%-71.9%`, sustained decode `20.40 tok/s` avg (`20.95 tok/s` IT, `21.77 tok/s` peak chunk)
  - Lossless parity: `100%` char-for-char match (`3/3` prompts: `code_512`, `it_400`, `code2_512`)
- **Speed (`ds4-bench`):** `[PENDING: ds4-bench before/after CSV]`
