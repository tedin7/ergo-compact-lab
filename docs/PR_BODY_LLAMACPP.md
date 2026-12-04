## Overview

This PR adds per-layer routed expert count support (`n_expert_arr`) to `llama_hparams` and wires it into the `ergo` model loader and graph builder. This enables non-uniformly pruned MoE GGUF models where each layer has a different number of routed experts (such as Ergo 1.0 Compact, 207.50 GB, 10,552 routed experts across 63 MoE layers).

## Additional information

`llama_model_base::load_hparams` now reads `LLM_KV_EXPERT_COUNT` via `ml.get_key_or_arr(LLM_KV_EXPERT_COUNT, hparams.n_expert_arr, hparams.n_layer_all, false)`, matching the existing `n_ff_exp_arr` and `n_expert_used_arr` pattern. Scalar `*.expert_count` metadata continues to broadcast uniformly to all layers, keeping 100% backwards compatibility with existing GGUF models while `hparams.n_expert` stores `n_expert_max()`.

Per-layer bounds checks validate `n_expert_layer(il) <= LLAMA_MAX_EXPERTS` and `n_expert_used(il) <= n_expert_layer(il)` for layers with routed experts. `ergo` uses `hparams.n_expert_layer(i)` when creating per-layer MoE tensors and `hparams.n_expert_layer(il)` when building the MoE graph, and `inkling2-loop` copies `n_expert_arr` across looped layers.

<details>
<summary>Test commands and output</summary>

CPU Release build: 0 compiler warnings on modified files (`src/llama-hparams.cpp`, `src/llama-hparams.h`, `src/llama-model.cpp`, `src/models/ergo.cpp`, `src/models/inkling2-loop.cpp`).

```sh
ctest --test-dir build -R "^(test-gguf|test-arg-parser)$"
# 2/2 PASS
```

End-to-end `llama-cli` forward pass and token generation on a 3-layer Ergo GGUF with `ergo.expert_count = [0, 8, 12]`: exited with code 0.

</details>

## Requirements

- I have read and agree with the [contributing guidelines](https://github.com/ggml-org/llama.cpp/blob/master/CONTRIBUTING.md)
- AI usage disclosure: YES - Antigravity was used to assist with implementing the `n_expert_arr` changes, running local build/test verification, and drafting this PR description; all changes were reviewed and verified by the author.

_Written with Antigravity_
