# Compact Ergo Format & Mixed-Quant Runtime Support (Micro-PR 1 of 4)

> **Series note:** This is **Micro-PR 1 of 4** targeting `antirez/ds4:ergo`. It adds pure GGUF format/runtime support with zero regression on existing models. Subsequent PRs in this series will add:
> 2. Discrete-CUDA 2-tier VRAM slabs, SLRU, and L2 pinned host-RAM cache
> 3. Lossless Blackwell/CUDA compute kernels
> 4. Residual-lookahead `L+1` router speculation (`OPT11`)

## Summary

- **Non-uniform per-layer routed expert counts & preload order:** Reads `ergo.layer_expert_counts` and `ergo.expert_preload_order` from GGUF metadata so layers can carry heterogeneous routed expert counts and explicit preload priorities.
- **Mixed-quant tensor support:** Supports per-layer `IQ2_XXS` / `Q2_K` routed experts alongside `Q8_0` / `Q4_K` non-routed weights (`blk.*.ffn_down_exps`, shared experts, attention projections) across CPU, CUDA, and Metal (`metal/ergo.metal`).
- **Lossless SP-MoE async prefetch & opt-in `--reuse-gating`:** Adds lossless SP-MoE expert prefetch and opt-in `--reuse-gating` CLI/server flag (`ds4_cli.c`, `ds4_server.c`, `ds4_help.c`).
- **`sm_80` cuBLAS fix:** Fixes `CUBLAS_COMPUTE_32F_PEDANTIC` handling on `CUDA sm_80`.
- **Tests:** Expands `tests/test_ergo_gpu.c` and adds `tests/test_ergo_compact.c` (`--oracle`, `--parity`, `--bench`).

## Changed Files

- `ds4.h`, `ds4.c`, `ds4_cli.c`, `ds4_server.c`, `ds4_help.c`
- `ds4_ergo_graph.inc`, `ds4_ergo_gpu_impl.h`, `metal/ergo.metal`
- `tests/test_ergo_gpu.c`, `tests/test_ergo_compact.c`

## Verification (`CONTRIBUTING.md`)

- **Machine / Backends tested:**
  - `CPU` (`x86_64` Linux, `DS4_NO_GPU`)
  - `CUDA sm_80`
  - `CUDA sm_120a` (`1x NVIDIA RTX PRO 6000 Blackwell 96 GB + 176 GB RAM, PCIe Gen5 x16`)
- **Model quant:** `Ergo-1.0-Compact` (`207.50 GB`, `IQ2_XXS` / `Q2_K` / `Q4_K` / `Q8_0`)
- **Commands run:**
  ```sh
  # CPU portability & server regression (CPU host)
  make clean && make cpu
  ./ds4_test --server   # (built with -DDS4_NO_GPU on CPU-only host)

  # CUDA build & regression (sm_80 & sm_120a)
  make clean && make
  make test-ergo-gpu
  ./ds4_test --server
  compute-sanitizer --tool memcheck ./tests/test_ergo_gpu
  ./tests/test_ergo_compact --oracle ...
  ```
- **Results:**
  - `make cpu`: `0` compiler warnings (`-Wall -Wextra -std=c99`)
  - `ds4_test --server`: `server: OK` / `ds4 tests: ok`
  - `test_ergo_gpu`: `35/35 PASS`
  - `compute-sanitizer --tool memcheck`: `0` errors
  - NumPy GGUF oracle (`test_ergo_compact --oracle`): `min_cosine = 0.999932`
  - `tests/test_ergo_compact.c`: compiles cleanly with `0` warnings under `-Wall -Wextra -std=c99 -DDS4_NO_GPU`
