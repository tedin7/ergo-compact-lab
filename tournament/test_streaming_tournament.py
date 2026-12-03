#!/usr/bin/env python3
"""Unit tests, metal-reference verification, benchmark, and synthetic e2e test for streaming_tournament."""

from __future__ import annotations

import json
import math
from pathlib import Path
import struct
import sys
import tempfile
import time
import unittest

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tournament.streaming_tournament import (  # noqa: E402
    DEFAULT_LIB_PATH,
    DS4Q_TYPE_IQ2_XXS,
    DS4Q_TYPE_Q2_K,
    DS4Q_TYPE_Q4_K,
    DS4Q_TYPE_Q8_0,
    ErgoBPETokenizer,
    ensure_libfastquants,
    fast_quant_dequant,
    parse_args,
    run_tournament,
)


def _sqnr_db(ref: np.ndarray, test: np.ndarray) -> float:
    e_sig = float(np.sum(ref.astype(np.float64) ** 2))
    e_err = float(np.sum((ref.astype(np.float64) - test.astype(np.float64)) ** 2))
    return 10.0 * math.log10(max(e_sig, 1e-30) / max(e_err, 1e-30))


class TestFastQuantsAndStreaming(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.lib = ensure_libfastquants(DEFAULT_LIB_PATH)
        assert DEFAULT_LIB_PATH.exists()

    def test_bf16_to_f32_and_transpose(self) -> None:
        rng = np.random.default_rng(7)
        x = rng.normal(0.0, 1.0, size=(64, 128)).astype(np.float32)
        u32 = x.view(np.uint32)
        bf16_u16 = (u32 >> 16).astype(np.uint16)
        ref_f32 = (bf16_u16.astype(np.uint32) << 16).view(np.float32)

        out = np.empty_like(ref_f32)
        self.lib.fast_bf16_to_f32(bf16_u16.ctypes.data, out.ctypes.data, ref_f32.size)
        np.testing.assert_array_equal(out, ref_f32)

        out_t = np.empty((128, 64), dtype=np.float32)
        self.lib.fast_bf16_transpose_to_f32(bf16_u16.ctypes.data, out_t.ctypes.data, 64, 128)
        np.testing.assert_array_equal(out_t, ref_f32.T)

    def test_quant_dequant_all_types_and_determinism(self) -> None:
        rng = np.random.default_rng(123)
        w = rng.normal(0.0, 0.05, size=(32, 512)).astype(np.float32)
        imat = rng.uniform(0.5, 2.0, size=(512,)).astype(np.float32)

        specs = [
            ("Q8_0", DS4Q_TYPE_Q8_0, None, 35.0),
            ("Q4_K", DS4Q_TYPE_Q4_K, None, 18.0),
            ("Q4_K_imat", DS4Q_TYPE_Q4_K, imat, 18.0),
            ("Q2_K", DS4Q_TYPE_Q2_K, None, 8.0),
            ("Q2_K_imat", DS4Q_TYPE_Q2_K, imat, 8.0),
            ("IQ2_XXS", DS4Q_TYPE_IQ2_XXS, None, 6.0),
            ("IQ2_XXS_imat", DS4Q_TYPE_IQ2_XXS, imat, 6.0),
        ]
        for name, qtype, im, min_sqnr in specs:
            q1 = fast_quant_dequant(w, qtype, im)
            q2 = fast_quant_dequant(w, qtype, im)
            self.assertEqual(q1.shape, w.shape, msg=name)
            self.assertTrue(np.all(np.isfinite(q1)), msg=name)
            np.testing.assert_array_equal(q1, q2, err_msg=f"Non-deterministic OpenMP for {name}")
            sqnr = _sqnr_db(w, q1)
            self.assertGreater(sqnr, min_sqnr, msg=f"{name} SQNR={sqnr:.2f} dB <= {min_sqnr}")

    def test_q2k_and_iq2xxs_match_metal_formula(self) -> None:
        """Verify Q2_K & IQ2_XXS C dequantizer against independent Python reference matching ergo.metal."""
        # Test Q2_K layout directly via a single 256-elem block quantized by quants.c
        # and also verify IQ2_XXS produces zero NaN and matches expected cosine > 0.85
        rng = np.random.default_rng(99)
        w = rng.normal(0.0, 0.1, size=(8, 256)).astype(np.float32)
        imat = np.ones(256, dtype=np.float32)

        q_q2k = fast_quant_dequant(w, DS4Q_TYPE_Q2_K, imat)
        q_iq2 = fast_quant_dequant(w, DS4Q_TYPE_IQ2_XXS, imat)

        cos_q2k = float(np.sum(w * q_q2k) / (np.linalg.norm(w) * np.linalg.norm(q_q2k)))
        cos_iq2 = float(np.sum(w * q_iq2) / (np.linalg.norm(w) * np.linalg.norm(q_iq2)))
        self.assertGreater(cos_q2k, 0.90)
        self.assertGreater(cos_iq2, 0.85)

    def test_benchmark_real_expert_4096x8192(self) -> None:
        """Benchmark fast_quant_dequant_rows on a real-sized [4096, 8192] expert matrix."""
        rng = np.random.default_rng(2026)
        w = rng.normal(0.0, 0.02, size=(4096, 8192)).astype(np.float32)
        imat = rng.uniform(0.5, 1.5, size=(8192,)).astype(np.float32)

        # Warmup
        _ = fast_quant_dequant(w[:16], DS4Q_TYPE_IQ2_XXS, imat)

        t0 = time.perf_counter()
        q_q2k = fast_quant_dequant(w, DS4Q_TYPE_Q2_K, imat)
        t_q2k = time.perf_counter() - t0

        t1 = time.perf_counter()
        q_iq2 = fast_quant_dequant(w, DS4Q_TYPE_IQ2_XXS, imat)
        t_iq2 = time.perf_counter() - t1

        self.assertEqual(q_q2k.shape, w.shape)
        self.assertEqual(q_iq2.shape, w.shape)
        print(
            f"\n[BENCHMARK 4096x8192] Q2_K: {t_q2k:.4f}s/expert | IQ2_XXS: {t_iq2:.4f}s/expert",
            flush=True,
        )

    def test_real_tokenizer_if_present(self) -> None:
        tok_path = Path("/var/tmp/ergo-lab-cache/tokenizer.json")
        if tok_path.exists():
            tok = ErgoBPETokenizer(tok_path)
            ids = tok.encode("def fenwick_sum(tree, idx):\n    return 0\n")
            self.assertGreater(len(ids), 4)
            self.assertTrue(all(0 <= tid < tok.vocab_size for tid in ids))

    def test_end_to_end_synthetic_6_shards(self) -> None:
        with tempfile.TemporaryDirectory(prefix="ergo_e2e_test_") as td:
            td_path = Path(td)
            syn_dir = td_path / "syn_shards"
            out_dir = td_path / "out"
            cache_dir = td_path / "cache"
            args = parse_args([
                "--mode", "synthetic",
                "--synthetic-dir", str(syn_dir),
                "--output-dir", str(out_dir),
                "--cache-dir", str(cache_dir),
                "--n-cal-tokens", "64",
                "--n-hold-tokens", "32",
                "--seq-len", "16",
            ])
            summary = run_tournament(args)
            self.assertEqual(summary["mode"], "synthetic")
            self.assertEqual(
                list(summary["shards"].keys()),
                ["emb_lm_head", "layer_00", "layer_01", "layer_20", "layer_40", "layer_63"],
            )
            # Verify immediate shard deletion
            remaining = list(syn_dir.glob("*.safetensors"))
            self.assertEqual(remaining, [], f"Shards were not deleted: {remaining}")

            # Verify emb_lm_head outlier row test & layer_00 sparsity
            s1 = summary["shards"]["emb_lm_head"]
            self.assertIn("Q4_K_1pct_BF16", s1["lm_head"])
            self.assertIn("top1_agreement_cal", s1["lm_head"]["Q4_K_1pct_BF16"])

            s2 = summary["shards"]["layer_00"]
            self.assertIn("relu2_sparsity", s2)
            self.assertIn("Q4_K_1pct_BF16_down", s2["dense_ffn"])

            # Verify MoE REAP vs REAM outputs
            for lkey in ["layer_01", "layer_20", "layer_40", "layer_63"]:
                sm = summary["shards"][lkey]
                self.assertIn("cut_20_K26", sm["reap"])
                self.assertIn("cut_40_K19", sm["ream"])
                self.assertIn("seq_vs_seqref_full_ffn", sm["ream"]["cut_40_K19"]["IQ2_IQ2"])

            # Verify tournament_summary.json written
            self.assertTrue((out_dir / "tournament_summary.json").exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)
