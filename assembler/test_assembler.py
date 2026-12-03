"""Unit tests for FASE 4 resumable 1-layer-at-a-time streaming GGUF assembler."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from assembler.build_compact_gguf import (
    ALIGNMENT,
    DEFAULT_CONFIG_PATH,
    GGUF_VERSION,
    QTYPE_BF16,
    QTYPE_F32,
    QTYPE_IQ2_XXS,
    QTYPE_Q2_K,
    QTYPE_Q4_K,
    QTYPE_Q8_0,
    AssembleConfig,
    QuantsEncoder,
    align,
    assemble_compact_gguf,
    build_layout,
    load_recipe,
    make_mini_ergo,
    make_mini_ergo_candidate_g,
    parse_gguf_file,
)


def _mini_test_config() -> dict:
    return {
        "architectures": ["ErgoForCausalLM"],
        "bos_token_id": 2,
        "eos_token_id": 1,
        "pad_token_id": 0,
        "first_dense_intermediate_size": 512,
        "global_attention_every_n_layers": 4,
        "global_attention_scale": None,
        "head_dim": 64,
        "hidden_size": 256,
        "intermediate_size": 256,
        "local_attention_window": 512,
        "max_position_embeddings": 2048,
        "model_flavor": "mini",
        "model_type": "ergo",
        "moe_expert_output_rms_norm": True,
        "moe_intermediate_size": 256,
        "moe_latent_size": 0,
        "moe_load_balance_strategy": "deepseek",
        "moe_routed_scaling_factor": 2.8284271247461903,
        "moe_routing_method": "sigmoid_topk",
        "num_attention_heads": 4,
        "num_dense_blocks": 1,
        "num_experts": 16,
        "num_experts_per_tok": 4,
        "num_hidden_layers": 4,
        "num_key_value_heads": 2,
        "rms_norm_eps": 1e-12,
        "rope_theta": 1000000.0,
        "shared_intermediate_size": 256,
        "tie_word_embeddings": False,
        "torch_dtype": "bfloat16",
        "vocab_size": 512,
    }


class TestAssembler(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = Path(tempfile.mkdtemp(prefix="test_ergo_asm_"))

    def tearDown(self) -> None:
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def test_quants_c_encoder_sizes(self) -> None:
        enc = QuantsEncoder()
        w = np.random.default_rng(0).standard_normal((16, 256), dtype=np.float32)
        imp = np.ones(256, dtype=np.float32)
        self.assertEqual(len(enc.encode_2d(w, QTYPE_F32)), 16 * 256 * 4)
        self.assertEqual(len(enc.encode_2d(w, QTYPE_BF16)), 16 * 256 * 2)
        self.assertEqual(len(enc.encode_2d(w, QTYPE_Q8_0)), 16 * (256 // 32) * 34)
        self.assertEqual(len(enc.encode_2d(w, QTYPE_Q4_K)), 16 * 144)
        self.assertEqual(len(enc.encode_2d(w, QTYPE_Q2_K)), 16 * 84)
        self.assertEqual(len(enc.encode_2d(w, QTYPE_IQ2_XXS, imatrix=imp)), 16 * 66)

    def test_recipe_edge_central_and_overrides_64_layers(self) -> None:
        full_cfg = json.loads(DEFAULT_CONFIG_PATH.read_text(encoding="utf-8"))
        results_json = {
            "decision": {
                "status": "PASS_WITHIN_BUDGET",
                "winner": {
                    "non_routed_policy": "hybrid_q4k_q80",
                    "edge": {"method": "REAP", "keep_k_256": 192, "up_qtype": "IQ2_XXS", "down_qtype": "Q2_K"},
                    "central": {"method": "REAM", "keep_k_256": 144, "up_qtype": "IQ2_XXS", "down_qtype": "Q2_K"},
                },
            },
            "layer_overrides": {
                "20": {"num_experts": 176, "method": "reap"},
            },
        }
        rpath = self.tmpdir / "results.json"
        rpath.write_text(json.dumps(results_json), encoding="utf-8")

        recipe = load_recipe(rpath, full_cfg)
        self.assertEqual(recipe.token_embd_qtype, "Q8_0")
        self.assertEqual(recipe.output_qtype, "Q8_0")
        self.assertEqual(recipe.attn_qkv_qtype, "Q4_K")
        self.assertEqual(recipe.ffn_up_qtype, "Q8_0")
        self.assertEqual(recipe.ffn_up_shexp_qtype, "Q4_K")

        self.assertTrue(recipe.layer_specs[0].is_dense)
        for l_edge in (1, 2, 3, 4, 60, 61, 62, 63):
            self.assertEqual(recipe.layer_specs[l_edge].num_experts, 192)
            self.assertEqual(recipe.layer_specs[l_edge].method, "reap")
        self.assertEqual(recipe.layer_specs[5].num_experts, 144)
        self.assertEqual(recipe.layer_specs[5].method, "ream")
        self.assertEqual(recipe.layer_specs[20].num_experts, 176)
        self.assertEqual(recipe.layer_specs[20].method, "reap")
        self.assertEqual(recipe.layer_specs[59].num_experts, 144)

        plan = build_layout(full_cfg, recipe)
        # Resident tensors first, routed experts last
        first_expert_idx = next(i for i, t in enumerate(plan) if t.is_expert)
        self.assertTrue(all(not t.is_expert for t in plan[:first_expert_idx]))
        self.assertTrue(all(t.is_expert for t in plan[first_expert_idx:]))
        # Router always BF16, norms always F32
        by_name = {t.name: t for t in plan}
        self.assertEqual(by_name["blk.1.ffn_gate_inp.weight"].qtype, QTYPE_BF16)
        self.assertEqual(by_name["blk.1.ffn_exp_norm.weight"].qtype, QTYPE_F32)
        self.assertEqual(by_name["blk.1.exp_probs_b.weight"].qtype, QTYPE_F32)
        self.assertEqual(by_name["blk.20.ffn_up_exps.weight"].shape, (8192, 4096, 176))

    def test_make_mini_ergo_cli_and_gguf_layout(self) -> None:
        out_gguf = self.tmpdir / "mini-ergo.gguf"
        cmd = [
            sys.executable,
            "-m",
            "assembler.build_compact_gguf",
            "--make-mini-ergo",
            str(out_gguf),
            "--threads",
            "2",
        ]
        res = subprocess.run(cmd, cwd="/tmp/ergo-compact-lab", capture_output=True, text=True)
        self.assertEqual(res.returncode, 0, msg=res.stderr)
        self.assertTrue(out_gguf.is_file())

        parsed = parse_gguf_file(out_gguf)
        self.assertEqual(parsed["version"], GGUF_VERSION)
        self.assertEqual(parsed["alignment"], ALIGNMENT)
        self.assertEqual(parsed["data_offset"] % ALIGNMENT, 0)

        kv = parsed["kv"]
        self.assertEqual(kv["general.architecture"], "ergo")
        self.assertEqual(kv["ergo.block_count"], 4)
        self.assertEqual(kv["ergo.embedding_length"], 256)
        self.assertEqual(kv["ergo.attention.head_count"], 4)
        self.assertEqual(kv["ergo.attention.head_count_kv"], 2)
        self.assertEqual(kv["ergo.attention.key_length"], 64)
        self.assertEqual(kv["ergo.leading_dense_block_count"], 1)
        self.assertEqual(kv["ergo.expert_count"], 16)
        self.assertEqual(kv["ergo.layer_expert_counts"], [0, 16, 12, 16])
        self.assertEqual(len(kv["ergo.calibration.sha256"]), 64)
        self.assertEqual(kv["tokenizer.ggml.model"], "bpe")
        self.assertEqual(kv["tokenizer.ggml.pre"], "ergo")
        self.assertEqual(len(kv["tokenizer.ggml.tokens"]), 512)
        self.assertGreater(len(kv["tokenizer.ggml.merges"]), 0)
        self.assertEqual(len(kv["tokenizer.ggml.token_type"]), 512)
        self.assertIn("ergo.expert_preload_order", kv)

        tensors = parsed["tensors"]
        by_name = {t["name"]: t for t in tensors}
        # Alignment check on every tensor
        for t in tensors:
            self.assertEqual(t["offset"] % ALIGNMENT, 0)
        last = tensors[-1]
        self.assertEqual(parsed["file_size"], parsed["data_offset"] + last["offset"] + align(last["nbytes"], ALIGNMENT))

        # Resident tensors before routed experts
        first_exp = next(i for i, t in enumerate(tensors) if "exps.weight" in t["name"])
        self.assertTrue(all("exps.weight" not in t["name"] for t in tensors[:first_exp]))
        self.assertTrue(all("exps.weight" in t["name"] for t in tensors[first_exp:]))

        # Exact shapes & qtypes matching ds4_ergo_graph.inc
        self.assertEqual(by_name["token_embd.weight"]["shape"], (256, 512))
        self.assertEqual(by_name["token_embd.weight"]["qtype"], QTYPE_Q8_0)
        self.assertEqual(by_name["output.weight"]["qtype"], QTYPE_Q8_0)
        self.assertEqual(by_name["output_norm.weight"]["qtype"], QTYPE_F32)
        self.assertEqual(by_name["blk.0.ffn_up.weight"]["shape"], (256, 512))
        self.assertEqual(by_name["blk.0.ffn_up.weight"]["qtype"], QTYPE_Q8_0)
        self.assertEqual(by_name["blk.1.attn_qkv.weight"]["qtype"], QTYPE_Q4_K)
        self.assertEqual(by_name["blk.1.ffn_gate_inp.weight"]["qtype"], QTYPE_BF16)
        self.assertEqual(by_name["blk.1.ffn_gate_inp.weight"]["shape"], (256, 16))
        self.assertEqual(by_name["blk.2.ffn_gate_inp.weight"]["shape"], (256, 12))
        self.assertEqual(by_name["blk.2.ffn_up_exps.weight"]["shape"], (256, 256, 12))
        self.assertEqual(by_name["blk.2.ffn_up_exps.weight"]["qtype"], QTYPE_IQ2_XXS)
        self.assertEqual(by_name["blk.2.ffn_down_exps.weight"]["shape"], (256, 256, 12))
        self.assertEqual(by_name["blk.2.ffn_down_exps.weight"]["qtype"], QTYPE_Q2_K)

    def test_synthetic_interrupt_and_resume_byte_identical(self) -> None:
        mini_cfg = _mini_test_config()
        recipe = load_recipe(
            None,
            mini_cfg,
            cli_overrides={
                "non_routed_policy": "hybrid_q4k_q80",
                "edge_experts": 16,
                "central_experts": 12,
                "edge_method": "reap",
                "central_method": "ream",
                "up_qtype": "IQ2_XXS",
                "down_qtype": "Q2_K",
            },
        )

        # 1. Full uninterrupted run
        out_full = self.tmpdir / "full.gguf"
        ckpt_full = self.tmpdir / "ckpt_full"
        assemble_compact_gguf(
            AssembleConfig(
                output_path=out_full,
                checkpoint_dir=ckpt_full,
                recipe=recipe,
                config=mini_cfg,
                mode="synthetic",
                threads=2,
                seed=777,
                cal_batch=2,
                cal_seq_len=8,
            )
        )
        full_sha = hashlib.sha256(out_full.read_bytes()).hexdigest()

        # 2. Interrupted run after layer 1
        out_resumed = self.tmpdir / "resumed.gguf"
        ckpt_resumed = self.tmpdir / "ckpt_resumed"
        partial = assemble_compact_gguf(
            AssembleConfig(
                output_path=out_resumed,
                checkpoint_dir=ckpt_resumed,
                recipe=recipe,
                config=mini_cfg,
                mode="synthetic",
                threads=2,
                seed=777,
                cal_batch=2,
                cal_seq_len=8,
                simulate_interrupt_after_layer=1,
            )
        )
        self.assertTrue(partial.exists())
        self.assertFalse(out_resumed.exists())
        ckpt_data = json.loads((ckpt_resumed / "checkpoint.json").read_text(encoding="utf-8"))
        self.assertEqual(ckpt_data["last_completed_layer"], 1)
        self.assertTrue((ckpt_resumed / "activations_layer_1.npy").is_file())

        # 3. Resume from checkpoint -> should complete layers 2..3 and match full_sha byte-for-byte
        assemble_compact_gguf(
            AssembleConfig(
                output_path=out_resumed,
                checkpoint_dir=ckpt_resumed,
                recipe=recipe,
                config=mini_cfg,
                mode="synthetic",
                threads=2,
                seed=777,
                cal_batch=2,
                cal_seq_len=8,
                simulate_interrupt_after_layer=None,
            )
        )
        self.assertTrue(out_resumed.is_file())
        resumed_sha = hashlib.sha256(out_resumed.read_bytes()).hexdigest()
        self.assertEqual(resumed_sha, full_sha)

        # Verify layer_metrics.jsonl has exactly 5 entries (emb + layers 0..3), no duplicates
        metric_lines = (ckpt_resumed / "layer_metrics.jsonl").read_text(encoding="utf-8").strip().splitlines()
        self.assertEqual(len(metric_lines), 5)
        layers_logged = [json.loads(line)["layer"] for line in metric_lines]
        self.assertEqual(layers_logged, [-1, 0, 1, 2, 3])

    def test_candidate_g_layout_and_non_colliding_preload_keys(self) -> None:
        out_gguf = self.tmpdir / "mini-ergo-cand-g.gguf"
        make_mini_ergo_candidate_g(out_gguf, threads=2, seed=42)
        parsed = parse_gguf_file(out_gguf)
        kv = parsed["kv"]

        max_experts = kv["ergo.expert_count"]
        layer_counts = kv["ergo.layer_expert_counts"]
        self.assertEqual(max_experts, 16)
        self.assertEqual(layer_counts, [0, 16, 10, 16])

        preload_keys = [k for k in kv["ergo.expert_preload_order"] if k != 0xFFFFFFFF]
        self.assertGreater(len(preload_keys), 0)
        self.assertEqual(len(preload_keys), len(set(preload_keys)))
        for key in preload_keys:
            layer = key // max_experts
            expert = key % max_experts
            self.assertGreaterEqual(layer, 1)
            self.assertLess(layer, len(layer_counts))
            self.assertLess(expert, layer_counts[layer])

        by_name = {t["name"]: t for t in parsed["tensors"]}
        self.assertEqual(by_name["token_embd.weight"]["qtype"], QTYPE_Q8_0)
        self.assertEqual(by_name["output.weight"]["qtype"], QTYPE_Q8_0)
        self.assertEqual(by_name["blk.0.ffn_up.weight"]["qtype"], QTYPE_Q8_0)
        self.assertEqual(by_name["blk.0.ffn_down.weight"]["qtype"], QTYPE_Q8_0)
        self.assertEqual(by_name["blk.1.attn_qkv.weight"]["qtype"], QTYPE_Q8_0)
        self.assertEqual(by_name["blk.1.attn_output.weight"]["qtype"], QTYPE_Q8_0)
        self.assertEqual(by_name["blk.1.ffn_up_shexp.weight"]["qtype"], QTYPE_Q4_K)
        self.assertEqual(by_name["blk.1.ffn_down_shexp.weight"]["qtype"], QTYPE_Q4_K)
        self.assertEqual(by_name["blk.1.ffn_up_exps.weight"]["qtype"], QTYPE_IQ2_XXS)
        self.assertEqual(by_name["blk.1.ffn_down_exps.weight"]["qtype"], QTYPE_Q2_K)
        self.assertEqual(by_name["blk.2.ffn_up_exps.weight"]["shape"], (256, 256, 10))
        self.assertEqual(by_name["blk.2.ffn_up_exps.weight"]["qtype"], QTYPE_IQ2_XXS)
        self.assertEqual(by_name["blk.2.ffn_down_exps.weight"]["shape"], (256, 256, 10))
        self.assertEqual(by_name["blk.2.ffn_down_exps.weight"]["qtype"], QTYPE_IQ2_XXS)
        self.assertEqual(by_name["blk.3.ffn_down_exps.weight"]["qtype"], QTYPE_Q2_K)


if __name__ == "__main__":
    unittest.main()
