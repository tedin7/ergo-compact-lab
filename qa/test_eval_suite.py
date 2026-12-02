"""Unit tests for Ergo Compact Lab QA calibration & evaluation suite."""

from __future__ import annotations

import json
import os
import tempfile
import unittest

import numpy as np

from qa.calibration_data import (
    build_token_batches,
    get_calibration_texts,
    get_holdout_texts,
)
from qa.eval_suite import (
    _build_coding_tasks,
    _build_italian_tasks,
    _build_json_tasks,
    _build_niah_tasks,
    _eval_coding_task,
    _eval_italian_task,
    _eval_json_task,
    _eval_niah_task,
    _extract_math_answer,
    detect_collapse,
    evaluate_layer_outputs,
    main as eval_main,
    run_level2_eval,
)


class _FakeTorchTensor:
    """Minimal duck-typed tensor to verify torch-like support without torch."""

    def __init__(self, arr: np.ndarray) -> None:
        self._arr = arr

    def detach(self) -> _FakeTorchTensor:
        return self

    def cpu(self) -> _FakeTorchTensor:
        return self

    def numpy(self) -> np.ndarray:
        return self._arr


class TestCalibrationData(unittest.TestCase):
    def test_corpus_balance_and_batches(self) -> None:
        cal = get_calibration_texts()
        hold = get_holdout_texts()
        self.assertEqual(len(cal), 100)
        self.assertGreaterEqual(len(hold), 10)
        # Verify 70% coding / 30% math-reasoning composition
        coding_count = sum(1 for t in cal if ("def " in t or "#include" in t or "__global__" in t))
        self.assertEqual(coding_count, 70)

        b1 = build_token_batches(seq_len=128, n_cal=16, n_holdout=4)
        b2 = build_token_batches(seq_len=128, n_cal=16, n_holdout=4)
        self.assertEqual(b1["calibration"].shape, (16, 128))
        self.assertEqual(b1["holdout"].shape, (4, 128))
        self.assertEqual(b1["tokenizer_backend"], "fallback")
        np.testing.assert_array_equal(b1["calibration"], b2["calibration"])
        np.testing.assert_array_equal(b1["holdout"], b2["holdout"])


class TestLevel1Eval(unittest.TestCase):
    def setUp(self) -> None:
        self.rng = np.random.default_rng(42)
        self.h_orig = self.rng.normal(size=(4, 16, 64))

    def test_non_routed_pass_and_fail(self) -> None:
        # Small noise -> cosine > 0.995 -> PASS
        h_good = self.h_orig + 0.02 * self.rng.normal(size=self.h_orig.shape)
        res_pass = evaluate_layer_outputs(
            _FakeTorchTensor(self.h_orig),
            _FakeTorchTensor(h_good),
            layer_type="non_routed",
        )
        self.assertTrue(res_pass["passed"], res_pass["failures"])
        self.assertGreaterEqual(res_pass["metrics"]["mean_cosine_similarity"], 0.995)

        # Moderate noise -> cosine ~0.990 (< 0.995) -> FAIL for non_routed, PASS for moe
        h_mid = self.h_orig + 0.14 * self.rng.normal(size=self.h_orig.shape)
        res_nr_fail = evaluate_layer_outputs(self.h_orig, h_mid, layer_type="non_routed")
        self.assertFalse(res_nr_fail["passed"])
        self.assertTrue(any("cosine_below_threshold" in f for f in res_nr_fail["failures"]))

        res_moe_pass = evaluate_layer_outputs(self.h_orig, h_mid, layer_type="moe")
        self.assertTrue(res_moe_pass["passed"], res_moe_pass["failures"])

    def test_moe_fail_threshold(self) -> None:
        h_bad = self.h_orig + 0.30 * self.rng.normal(size=self.h_orig.shape)
        res = evaluate_layer_outputs(self.h_orig, h_bad, layer_type="moe")
        self.assertFalse(res["passed"])
        self.assertLess(res["metrics"]["mean_cosine_similarity"], 0.985)

    def test_nan_rejection(self) -> None:
        h_nan = self.h_orig.copy()
        h_nan[0, 0, 0] = np.nan
        res = evaluate_layer_outputs(self.h_orig, h_nan, layer_type="non_routed")
        self.assertFalse(res["passed"])
        self.assertGreater(res["metrics"]["nan_inf_count"], 0)
        self.assertTrue(any("nan_inf_detected" in f for f in res["failures"]))

    def test_router_drift_and_sparsity(self) -> None:
        logits_orig = self.rng.normal(size=(8, 16, 32))
        logits_good = logits_orig + 0.01 * self.rng.normal(size=logits_orig.shape)
        logits_bad = -logits_orig  # completely flipped top-8

        inter = np.zeros((8, 16, 128))
        inter[:, :, :32] = 0.5  # 75% exact zero sparsity

        res_ok = evaluate_layer_outputs(
            self.h_orig,
            self.h_orig,
            layer_type="moe",
            router_logits_orig=logits_orig,
            router_logits_comp=logits_good,
            intermediate_orig=inter,
            intermediate_comp=inter,
        )
        self.assertTrue(res_ok["passed"], res_ok["failures"])
        self.assertGreaterEqual(res_ok["metrics"]["router_overlap_at_8"], 0.90)
        self.assertAlmostEqual(res_ok["metrics"]["sparsity_eq_0"], 0.75, places=5)

        res_drift = evaluate_layer_outputs(
            self.h_orig,
            self.h_orig,
            layer_type="moe",
            router_logits_orig=logits_orig,
            router_logits_comp=logits_bad,
        )
        self.assertFalse(res_drift["passed"])
        self.assertTrue(any("router_overlap_below_threshold" in f for f in res_drift["failures"]))

    def test_holdout_overfit_check(self) -> None:
        h_hold_orig = self.rng.normal(size=(4, 16, 64))
        h_hold_bad = h_hold_orig + 0.25 * self.rng.normal(size=h_hold_orig.shape)
        res = evaluate_layer_outputs(
            self.h_orig,
            self.h_orig,
            layer_type="non_routed",
            h_holdout_orig=h_hold_orig,
            h_holdout_comp=h_hold_bad,
        )
        self.assertFalse(res["passed"])
        self.assertTrue(any("calibration_overfit" in f for f in res["failures"]))


class TestLevel2Eval(unittest.TestCase):
    def test_sandbox_python_and_c_execution(self) -> None:
        tasks = _build_coding_tasks()
        py_task = next(t for t in tasks if t.lang == "python")
        c_task = next(t for t in tasks if t.lang == "c")

        self.assertTrue(_eval_coding_task(py_task, f"```python\n{py_task.pass_solution}```"))
        self.assertFalse(_eval_coding_task(py_task, f"```python\n{py_task.bad_solution}```"))
        self.assertTrue(_eval_coding_task(c_task, f"```c\n{c_task.pass_solution}```"))
        self.assertFalse(_eval_coding_task(c_task, f"```c\n{c_task.bad_solution}```"))

    def test_mock_pass(self) -> None:
        report = run_level2_eval(backend="mock", mock_mode="pass")
        self.assertTrue(report["passed"], report["failures"])
        self.assertEqual(report["counts"]["coding"], "20/20")
        self.assertEqual(report["counts"]["math"], "15/15")
        self.assertEqual(report["counts"]["json"], "10/10")
        self.assertEqual(report["counts"]["italian"], "5/5")
        self.assertEqual(report["counts"]["niah"], "2/2")
        self.assertEqual(report["counts"]["collapses"], 0)

    def test_mock_degraded_fails(self) -> None:
        report = run_level2_eval(backend="mock", mock_mode="degraded")
        self.assertFalse(report["passed"])
        self.assertGreater(len(report["failures"]), 0)

    def test_mock_loop_collapse_fails(self) -> None:
        report = run_level2_eval(backend="mock", mock_mode="loop")
        self.assertFalse(report["passed"])
        self.assertGreater(report["counts"]["collapses"], 0)
        self.assertTrue(any("collapse_gate" in f for f in report["failures"]))

    def test_detect_collapse_20char_repeat(self) -> None:
        txt = ("ABCDEFGHIJ0123456789" * 9)
        res = detect_collapse(txt)
        self.assertTrue(res["collapsed"])

    def test_baseline_regression_fails(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base_path = os.path.join(tmpdir, "baseline.json")
            with open(base_path, "w", encoding="utf-8") as f:
                # Pretend baseline scored 1.00 while a slightly degraded run wouldn't,
                # or test against degraded mock
                json.dump({"scores": {"coding": 1.0, "math": 1.0, "overall": 1.0}}, f)
            report = run_level2_eval(backend="mock", mock_mode="degraded", baseline_json=base_path)
            self.assertFalse(report["passed"])
            self.assertTrue(any("baseline_regression_coding" in x for x in report["failures"]))

    def test_cli_level2_pass_writes_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = os.path.join(tmpdir, "report.json")
            rc = eval_main([
                "--level", "2",
                "--backend", "mock",
                "--mock-mode", "pass",
                "--output", out_path,
            ])
            self.assertEqual(rc, 0)
            self.assertTrue(os.path.exists(out_path))
            with open(out_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            self.assertTrue(data["passed"])

    def test_strip_think_across_evaluators(self) -> None:
        py_task = next(t for t in _build_coding_tasks() if t.lang == "python")
        json_task = _build_json_tasks()[0]
        it_task = _build_italian_tasks()[0]
        niah_task = _build_niah_tasks()[0]

        # Even if <think> contains misleading fences/keywords/needle, only post-</think> is evaluated
        think = "<think>Planning ```python\nbad``` and {invalid json} and wrong text.</think>\n"
        self.assertTrue(_eval_coding_task(py_task, think + f"```python\n{py_task.pass_solution}```"))
        self.assertTrue(_eval_json_task(json_task, think + json.dumps(json_task.pass_json)))
        self.assertTrue(_eval_italian_task(it_task, think + it_task.pass_text))
        self.assertTrue(_eval_niah_task(niah_task, think + niah_task.needle))
        self.assertFalse(_eval_niah_task(niah_task, f"<think>{niah_task.needle}</think>\nUNKNOWN"))

    def test_extract_math_answer_nested_boxed_and_equations(self) -> None:
        self.assertEqual(
            _extract_math_answer("<think>work</think>\\boxed{\\text{Minimum } = 6}"),
            "6",
        )
        self.assertEqual(
            _extract_math_answer("<think>work</think>\\boxed{\\gcd(252,105)=21}"),
            "21",
        )
        self.assertEqual(
            _extract_math_answer("<think>work</think>\\boxed{x = 6}"),
            "6",
        )
        self.assertEqual(
            _extract_math_answer("<think>work</think>Therefore x \\equiv 23 \\pmod{105}."),
            "23",
        )
        self.assertEqual(
            _extract_math_answer("<think>work</think>\\boxed{x \\equiv 23 \\pmod{105}}"),
            "23",
        )


if __name__ == "__main__":
    unittest.main()
