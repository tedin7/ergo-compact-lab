"""Unit tests for FASE 2 Ergo-55B compression tournament framework."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import tempfile
import unittest

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np

from tournament.compressors import (
    apply_relu2_gauge_fixing,
    compress_ream,
    compress_reap,
    compress_slbf,
    cosine_similarity,
    dense_ffn_forward,
    eval_ream_moe_forward,
    eval_slbf_moe_forward,
    measure_relu2_sparsity,
    moe_ffn_forward,
    relu2,
)
from tournament.quant_sim import (
    load_quants_c_lib,
    quantize_dequantize,
    quantize_with_outlier_split,
    quantized_nbytes,
)
from tournament.run_tournament import evaluate_emb_lm_head, run_tournament


class TestQuantSim(unittest.TestCase):
    def test_exact_byte_counts(self) -> None:
        self.assertEqual(quantized_nbytes((4, 256), "Q8_0"), 4 * 8 * 34)
        self.assertEqual(quantized_nbytes((4, 256), "Q4_K"), 4 * 144)
        self.assertEqual(quantized_nbytes((4, 256), "Q2_K"), 4 * 84)
        self.assertEqual(quantized_nbytes((4, 256), "IQ2_XXS"), 4 * 66)

    def test_quantize_dequantize_formats(self) -> None:
        rng = np.random.default_rng(0)
        w = rng.normal(0.0, 0.5, size=(16, 512)).astype(np.float32)
        imp = np.linspace(0.5, 2.0, 512, dtype=np.float32)

        for qtype, min_cos in (("Q8_0", 0.999), ("Q4_K", 0.99), ("Q2_K", 0.88), ("IQ2_XXS", 0.85)):
            wq, nb = quantize_dequantize(w, qtype, imatrix=imp if qtype in ("Q2_K", "IQ2_XXS") else None, return_nbytes=True)
            self.assertEqual(wq.shape, w.shape)
            self.assertEqual(nb, quantized_nbytes(w.shape, qtype))
            self.assertGreater(cosine_similarity(w, wq), min_cos, msg=f"{qtype} cosine too low")

    def test_outlier_split_improves_accuracy(self) -> None:
        rng = np.random.default_rng(1)
        w = rng.normal(0.0, 0.1, size=(100, 256)).astype(np.float32)
        w[0] *= 50.0  # strong outlier row

        base_q = quantize_dequantize(w, "Q4_K")
        out_res = quantize_with_outlier_split(w, "Q4_K", outlier_frac=0.01, svd_rank=4)
        self.assertGreater(out_res.outlier_nbytes, 0)
        self.assertGreater(out_res.svd_nbytes, 0)
        self.assertGreater(cosine_similarity(w, out_res.weight), cosine_similarity(w, base_q))

    def test_quants_c_ctypes_loader(self) -> None:
        lib = load_quants_c_lib()
        if lib is not None:
            self.assertEqual(lib.ds4q_row_size(10, 256), 84)   # Q2_K
            self.assertEqual(lib.ds4q_row_size(16, 256), 66)   # IQ2_XXS
            self.assertEqual(lib.ds4q_row_size(12, 256), 144)  # Q4_K
            self.assertEqual(lib.ds4q_row_size(8, 256), 272)   # Q8_0


class TestCompressors(unittest.TestCase):
    def test_relu2_bilinear_gauge_invariance(self) -> None:
        rng = np.random.default_rng(2)
        x = rng.normal(0.0, 1.0, size=(12, 64)).astype(np.float32)
        up = rng.normal(0.0, 0.5, size=(32, 64)).astype(np.float32)
        down = rng.normal(0.0, 0.5, size=(64, 32)).astype(np.float32)
        # Skew norms deliberately
        up[0] *= 100.0
        down[:, 0] *= 0.01

        y_orig = relu2(x @ up.T) @ down.T
        up_g, down_g, _ = apply_relu2_gauge_fixing(up, down)
        y_gauge = relu2(x @ up_g.T) @ down_g.T
        np.testing.assert_allclose(y_orig, y_gauge, rtol=1e-4, atol=1e-4)

    def test_dynamic_shape_orientation(self) -> None:
        rng = np.random.default_rng(3)
        x = rng.normal(0.0, 1.0, size=(8, 32)).astype(np.float32)
        up = rng.normal(0.0, 0.2, size=(64, 32)).astype(np.float32)
        down = rng.normal(0.0, 0.2, size=(32, 64)).astype(np.float32)
        y1 = dense_ffn_forward(x, up, down)
        y2 = dense_ffn_forward(x, up.T, down.T)
        np.testing.assert_allclose(y1, y2, rtol=1e-5, atol=1e-5)

    def test_relu2_sparsity_stats(self) -> None:
        act = np.zeros((4, 64), dtype=np.float32)
        act[:, :32] = 0.5  # first 32-block active, second 32-block all zero
        act[0, 0] = 1e-5   # < 1e-4
        sp = measure_relu2_sparsity(act, block_size=32)
        self.assertAlmostEqual(sp["frac_zero"], 0.5, places=5)
        self.assertAlmostEqual(sp["block_sparsity_32"], 0.5, places=5)
        self.assertAlmostEqual(sp["estimated_zero_skip_speedup_block32"], 2.0, places=5)
        self.assertGreater(sp["frac_lt_1e4"], 0.5)

    def test_reap_ream_slbf_candidates(self) -> None:
        rng = np.random.default_rng(4)
        t, dim, mid, exp, top_k = 24, 32, 16, 8, 2
        x = rng.normal(0.0, 1.0, size=(t, dim)).astype(np.float32)
        up = rng.normal(0.0, 0.2, size=(exp, mid, dim)).astype(np.float32)
        down = rng.normal(0.0, 0.2, size=(exp, dim, mid)).astype(np.float32)
        gate = rng.normal(0.0, 0.2, size=(exp, dim)).astype(np.float32)
        bias = np.zeros((exp,), dtype=np.float32)
        exp_norm = np.ones((exp, dim), dtype=np.float32)

        y_ref = moe_ffn_forward(x, up, down, gate, bias, exp_norm, top_k=top_k)

        reap = compress_reap(x, up, down, gate, bias, exp_norm, keep_k=6, top_k=top_k)
        self.assertEqual(reap["up_proj"].shape[0], 6)
        y_reap = moe_ffn_forward(
            x, reap["up_proj"], reap["down_proj"], reap["gate_kernel"], reap["router_bias"], reap["expert_output_norm"], top_k=top_k
        )
        self.assertEqual(y_reap.shape, y_ref.shape)

        ream = compress_ream(x, up, down, gate, bias, exp_norm, keep_k=6, top_k=top_k, align_neurons=True)
        self.assertEqual(ream["up_proj"].shape[0], 6)
        y_ream = moe_ffn_forward(
            x, ream["up_proj"], ream["down_proj"], ream["gate_kernel"], ream["router_bias"], ream["expert_output_norm"], top_k=top_k
        )
        self.assertEqual(y_ream.shape, y_ref.shape)

        # Shared-subspace experts for SLBF test
        shared_u = rng.normal(0.0, 0.25, size=(16, dim)).astype(np.float32)
        shared_d = rng.normal(0.0, 0.25, size=(dim, 16)).astype(np.float32)
        up_slbf = np.einsum("emr,rh->emh", rng.normal(0.0, 0.3, size=(exp, mid, 16)).astype(np.float32), shared_u)
        down_slbf = np.einsum("hr,erm->ehm", shared_d, rng.normal(0.0, 0.3, size=(exp, 16, mid)).astype(np.float32))
        y_slbf_ref = moe_ffn_forward(x, up_slbf, down_slbf, gate, bias, exp_norm, top_k=top_k)

        for mode in ("up_only", "up_down"):
            slbf = compress_slbf(up_slbf, down_slbf, hidden_size=dim, rank_up=16, rank_down=16, mode=mode)
            y_slbf = moe_ffn_forward(x, slbf["up_proj"], slbf["down_proj"], gate, bias, exp_norm, top_k=top_k)
            self.assertGreater(cosine_similarity(y_slbf_ref, y_slbf), 0.99)

    def test_streaming_matches_non_chunked(self) -> None:
        rng = np.random.default_rng(7)
        t, dim, mid, exp, top_k = 16, 64, 32, 8, 2
        x_np = rng.normal(0.0, 1.0, size=(t, dim)).astype(np.float32)
        up_np = rng.normal(0.0, 0.2, size=(exp, mid, dim)).astype(np.float32)
        down_np = rng.normal(0.0, 0.2, size=(exp, dim, mid)).astype(np.float32)
        gate_np = rng.normal(0.0, 0.2, size=(exp, dim)).astype(np.float32)
        bias_np = np.linspace(0.2, -0.2, exp, dtype=np.float32)
        exp_norm_np = np.ones((exp, dim), dtype=np.float32)

        try:
            import torch
        except ImportError:
            torch = None  # type: ignore

        if torch is not None:
            dev = "cuda" if torch.cuda.is_available() else "cpu"
            x = torch.as_tensor(x_np, device=dev, dtype=torch.float32)
            up_bf16 = torch.as_tensor(up_np, device="cpu", dtype=torch.bfloat16)
            down_bf16 = torch.as_tensor(down_np, device="cpu", dtype=torch.bfloat16)
            gate = torch.as_tensor(gate_np, device=dev, dtype=torch.float32)
            bias = torch.as_tensor(bias_np, device=dev, dtype=torch.float32)
            exp_norm = torch.as_tensor(exp_norm_np, device=dev, dtype=torch.float32)

            # 1. Streaming quantized MoE forward vs full materialized quantized MoE forward
            down_full_q = quantize_dequantize(down_bf16.to(device=dev, dtype=torch.float32), "Q4_K")
            y_full = moe_ffn_forward(x, up_bf16.to(device=dev, dtype=torch.float32), down_full_q, gate, bias, exp_norm, top_k=top_k)
            y_stream = moe_ffn_forward(x, up_bf16, down_bf16, gate, bias, exp_norm, top_k=top_k, down_qtype="Q4_K")
            self.assertLess((y_full - y_stream).abs().max().item(), 1e-5)

            # 2. Streaming REAP vs materialized REAP
            reap_mat = compress_reap(x, up_bf16, down_bf16, gate, bias, exp_norm, keep_k=6, top_k=top_k, materialize=True)
            reap_nomat = compress_reap(x, up_bf16, down_bf16, gate, bias, exp_norm, keep_k=6, top_k=top_k, materialize=False)
            y_reap_mat = moe_ffn_forward(
                x, reap_mat["up_proj"], reap_mat["down_proj"], reap_mat["gate_kernel"],
                reap_mat["router_bias"], reap_mat["expert_output_norm"], top_k=top_k, down_qtype="Q2_K",
            )
            y_reap_nomat = moe_ffn_forward(
                x, up_bf16, down_bf16, reap_nomat["gate_kernel"],
                reap_nomat["router_bias"], reap_nomat["expert_output_norm"], top_k=top_k,
                down_qtype="Q2_K", expert_indices=reap_nomat["kept_indices"],
            )
            self.assertLess((y_reap_mat - y_reap_nomat).abs().max().item(), 1e-5)

            # 3. Streaming REAM vs materialized REAM
            ream_mat = compress_ream(x, up_bf16, down_bf16, gate, bias, exp_norm, keep_k=6, top_k=top_k, materialize=True)
            ream_nomat = compress_ream(x, up_bf16, down_bf16, gate, bias, exp_norm, keep_k=6, top_k=top_k, materialize=False)
            y_ream_mat = moe_ffn_forward(
                x, ream_mat["up_proj"], ream_mat["down_proj"], ream_mat["gate_kernel"],
                ream_mat["router_bias"], ream_mat["expert_output_norm"], top_k=top_k, down_qtype="Q2_K",
            )
            y_ream_nomat = eval_ream_moe_forward(
                x, up_bf16, down_bf16, ream_nomat, top_k=top_k, down_qtype="Q2_K",
            )
            self.assertLess((y_ream_mat - y_ream_nomat).abs().max().item(), 1e-5)

            # 4. Streaming SLBF vs materialized SLBF
            for mode in ("up_only", "up_down"):
                for fq in ("BF16", "Q8_0", "Q4_K"):
                    slbf_mat = compress_slbf(
                        up_bf16, down_bf16, hidden_size=dim, rank_up=16, rank_down=16,
                        mode=mode, factor_qtype=fq, device=dev, materialize_recon=True,
                    )
                    slbf_nomat = compress_slbf(
                        up_bf16, down_bf16, hidden_size=dim, rank_up=16, rank_down=16,
                        mode=mode, factor_qtype=fq, device=dev, materialize_recon=False,
                    )
                    y_slbf_mat = moe_ffn_forward(
                        x, slbf_mat["up_proj"], slbf_mat["down_proj"], gate, bias, exp_norm, top_k=top_k,
                    )
                    y_slbf_nomat = eval_slbf_moe_forward(
                        x, up_bf16, down_bf16, slbf_nomat, gate, bias, exp_norm, top_k=top_k,
                    )
                    self.assertLess((y_slbf_mat - y_slbf_nomat).abs().max().item(), 1e-5)

        # 5. Chunked emb/lm_head vs non-chunked emb/lm_head
        vocab = 1024
        tok_w = rng.normal(0.0, 0.05, size=(vocab, dim)).astype(np.float32)
        lm_w = rng.normal(0.0, 0.02, size=(vocab, dim)).astype(np.float32)
        lm_w[0] *= 10.0
        tensors = {"tok_embeddings.weight": tok_w, "output.weight": lm_w}
        cal_ids = np.arange(0, 16, dtype=np.int64)
        hold_ids = np.arange(16, 24, dtype=np.int64)
        cfg = {"hidden_size": dim, "vocab_size": vocab}
        res_full, xc_f, xh_f = evaluate_emb_lm_head(tensors, cal_ids, hold_ids, cfg, None, lm_chunk_rows=vocab)
        res_chunk, xc_c, xh_c = evaluate_emb_lm_head(tensors, cal_ids, hold_ids, cfg, None, lm_chunk_rows=256)
        np.testing.assert_allclose(xc_f, xc_c, rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(xh_f, xh_c, rtol=1e-6, atol=1e-6)
        self.assertEqual(res_full["axis1_tok_emb"], res_chunk["axis1_tok_emb"])
        for label in ("Q8_0", "Q4_K", "Q4_K+outlier1pct"):
            self.assertEqual(res_full["axis1"][label]["passes_gate"], res_chunk["axis1"][label]["passes_gate"])
            for k in ("cos_cal", "cos_holdout", "rel_l2_err", "sqnr_db", "outlier_p999_rel_err"):
                self.assertAlmostEqual(
                    res_full["axis1"][label][k], res_chunk["axis1"][label][k], delta=1e-3,
                    msg=f"Mismatch on {label}.{k}",
                )


class TestRunTournamentSynthetic(unittest.TestCase):
    def test_synthetic_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            args = argparse.Namespace(
                mode="synthetic",
                config="/tmp/ergo-compact-lab/audit/config.json",
                output_dir=tmpdir,
                cache_dir=tmpdir,
                budget_gb=195.0,
            )
            report = run_tournament(args)
            self.assertEqual(report["mode"], "synthetic")
            self.assertEqual(len(report["shards"]), 6)
            self.assertTrue((Path(tmpdir) / "results.json").is_file())
            self.assertTrue((Path(tmpdir) / "summary.md").is_file())
            loaded = json.loads((Path(tmpdir) / "results.json").read_text())
            self.assertIn("decision", loaded)
            self.assertEqual(loaded["decision"]["edge_layers"], 8)
            self.assertEqual(loaded["decision"]["central_layers"], 55)
            winner = loaded["decision"]["winner"]
            self.assertIsNotNone(winner)
            self.assertIn("projected_gb", winner)
            self.assertIn("projected_gib", winner)
            self.assertLess(winner["projected_gib"], winner["projected_gb"])
            moe_shard = loaded["shards"][2]
            self.assertIn("axis1_attention", moe_shard)
            self.assertIn("axis1_shared", moe_shard)
            self.assertIn("sqnr_db", moe_shard["axis2"][0])
            self.assertIn("outlier_p999_rel_err", moe_shard["axis2"][0])


if __name__ == "__main__":
    unittest.main()
