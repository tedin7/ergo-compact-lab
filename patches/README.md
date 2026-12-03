# Phase 3 Runtime Patches (`ds4` — `exp/ergo-compact-support`)

## Patch Artifacts
- `0001-Ergo-compact-runtime-support-for-Candidate-G-Q8_0-Q4.patch` (`git format-patch` from `origin/ergo`)
- `exp-ergo-compact-support.diff` (`git diff 7d40ef8..7b98e6c`)

## Git Lineage (`/tmp/ds4-runtime`)
- **Branch:** `exp/ergo-compact-support` (isolated from `feat/ergo-dspark`)
- **Base commit:** `7d40ef8` (`origin/ergo`)
- **Head commit:** `7b98e6c`
- **Diff stat:** `10 files changed, 1504 insertions(+), 167 deletions(-)`

## Touched Files & Scope
- `metal/ergo.metal`, `ds4_ergo_gpu_impl.h`: added `Q8_0` (`type 8`) and `Q4_K` (`type 12`) GPU projection kernels/dispatch (CUDA/HIP/Metal) and `CUBLAS_COMPUTE_32F_PEDANTIC` fix for `ergo_bf16_matmul_cuda` on A100 `sm_80`.
- `ds4_ergo_graph.inc`: non-routed `Q8_0`/`Q4_K` + `token_embd` row dequantization (`F32`/`Q8_0`/`Q4_K`), per-layer routed `IQ2_XXS`/`Q2_K`, non-uniform `ergo.layer_expert_counts` + flat `ergo.expert_preload_order` mapping, exact-byte `all_resident` allocation, lossless SP-MoE async next-layer prefetch (`--ssd-streaming`), and opt-in `--reuse-gating`.
- `ds4.h`, `ds4.c`, `ds4_cli.c`, `ds4_server.c`, `ds4_help.c`: `reuse_gating_alpha` option/CLI/server plumbing (forced OFF at `--temp 0` and in `ds4_engine_generate_argmax`) and `config_validate_ergo` updates.
- `tests/test_ergo_gpu.c`: added `Q8_0` (`W=768`, `W=288`) and `Q4_K` kernel tests.
- `tests/test_ergo_compact.c`: pure-C Phase 3 QA & benchmark harness (`--oracle`, `--parity`, `--bench`).

## Verification Summary (Colab `NVIDIA A100-SXM4-40GB`, `sm_80`, CUDA 13.0)
- **Compilation:** 0 errors, 0 new warnings (`ds4`, `ds4_cpu.o`, `libds4quants.so`, `test_ergo_gpu`, `test_ergo_session`, `test_ergo_cli`, `test_ergo_compact`).
- **Test suites:** `make test-ergo-quant` PASS; `make test-ergo-gpu` **35/35 PASS**; `tests/test_ergo_session` PASS; `tests/test_ergo_cli` PASS.
- **`compute-sanitizer --tool memcheck` (5 suites):** **0 errors** across `test_ergo_gpu`, `test_ergo_compact --oracle`, `test_ergo_compact --parity`, `test_ergo_session`, and `./ds4 --ssd-streaming`.
- **Oracle & Parity:** 6L Candidato G Compact vs pure-NumPy GGUF oracle `min_cosine = 0.99993205`, `top1 = 8/8`, `0 NaN/Inf`, 5/5 streaming/prefetch `memcmp == 0`, `./ds4 --temp 0` vs `--temp 0 --reuse-gating 0.25` byte-identical stdout.
- **8L Mini-Ergo 3-run median benchmarks:** resident `+25.4%` prefill (`5376.8 -> 6745.0` tok/s) / `+4.1%` decode (`431.9 -> 449.6` tok/s), `-44.2%` file size (`40.00 -> 22.31 MiB`), `-44.8%` GPU weights (`36.85 -> 20.36 MiB`); tight `--ssd-streaming` (`cache=16`) prefetch ON `+26.9%` decode (`70.6 -> 89.6` tok/s); `--reuse-gating 0.25` `+8.3%` decode (`89.6 -> 97.0` tok/s).
