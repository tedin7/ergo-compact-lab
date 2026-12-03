"""Two-level QA evaluation suite for Ergo Compact Lab."""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import shlex
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from collections import Counter
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np


# ---------------------------------------------------------------------------
# Helpers: array conversion & collapse detection
# ---------------------------------------------------------------------------

def _to_numpy(arr: Any) -> np.ndarray | None:
    """Convert NumPy array, PyTorch tensor, or sequence to float64 ndarray."""
    if arr is None:
        return None
    if isinstance(arr, np.ndarray):
        return arr.astype(np.float64, copy=False)
    if hasattr(arr, "detach") and hasattr(arr, "cpu") and hasattr(arr, "numpy"):
        return arr.detach().cpu().numpy().astype(np.float64, copy=False)
    return np.asarray(arr, dtype=np.float64)


def detect_collapse(text: str) -> dict[str, Any]:
    """Detect NaN/Inf markers or repetitive n-gram / character loops in output."""
    if not text or not text.strip():
        return {"collapsed": True, "reasons": ["empty_output"]}

    reasons: list[str] = []

    # 1. NaN / Inf markers (standalone tokens)
    nan_inf_matches = re.findall(
        r"(?<![A-Za-z0-9_])(?:NaN|nan|INF|Infinity|-?inf)(?![A-Za-z0-9_])",
        text,
    )
    if nan_inf_matches:
        reasons.append(f"nan_inf_marker:{nan_inf_matches[0]}")

    # 2. 8-gram word loop repeated >= 5 times
    words = text.split()
    if len(words) >= 8:
        ngrams = [tuple(words[i : i + 8]) for i in range(len(words) - 7)]
        counts = Counter(ngrams)
        top_ngram, top_count = counts.most_common(1)[0]
        if top_count >= 5:
            reasons.append(f"8gram_loop:{top_count}x:{' '.join(top_ngram[:4])}...")

    # 3. 20-char pattern repeated >= 8 times
    # Check both contiguous repeats and high-frequency 20-char windows
    if re.search(r"(.{20,}?)\1{7,}", text, re.DOTALL):
        reasons.append("20char_contiguous_loop")
    elif len(text) >= 160:
        step = 10
        win_counts: Counter[str] = Counter()
        for i in range(0, len(text) - 20 + 1, step):
            sub = text[i : i + 20]
            if sub.strip():
                win_counts[sub] += 1
        if win_counts:
            pat, cnt = win_counts.most_common(1)[0]
            if cnt >= 8:
                reasons.append(f"20char_repeat:{cnt}x:{pat[:16]!r}")

    return {"collapsed": len(reasons) > 0, "reasons": reasons}


# ---------------------------------------------------------------------------
# LIVELLO 1: Layer-wise mathematical & structural gate
# ---------------------------------------------------------------------------

def _cosine_and_l2(orig: np.ndarray, comp: np.ndarray) -> dict[str, float]:
    o2 = orig.reshape(-1, orig.shape[-1]) if orig.ndim >= 2 else orig.reshape(1, -1)
    c2 = comp.reshape(-1, comp.shape[-1]) if comp.ndim >= 2 else comp.reshape(1, -1)

    o_norm = np.linalg.norm(o2, axis=-1)
    c_norm = np.linalg.norm(c2, axis=-1)
    dots = np.sum(o2 * c2, axis=-1)
    denom = o_norm * c_norm
    cos = np.where(denom > 1e-12, dots / np.maximum(denom, 1e-12), np.where((o_norm == 0) & (c_norm == 0), 1.0, 0.0))
    mean_cos = float(np.mean(cos))

    delta = c2 - o2
    orig_energy = float(np.sum(o2 * o2))
    err_energy = float(np.sum(delta * delta))
    rel_l2 = err_energy / max(orig_energy, 1e-30)
    sqnr_db = 10.0 * math.log10(max(orig_energy, 1e-30) / max(err_energy, 1e-30))

    rel_elem = np.abs(delta) / (np.abs(o2) + 1e-6)
    p999_rel_err = float(np.percentile(rel_elem, 99.9))
    max_abs_err = float(np.max(np.abs(delta)))

    return {
        "mean_cosine_similarity": mean_cos,
        "relative_l2_error": rel_l2,
        "sqnr_db": sqnr_db,
        "p999_rel_err": p999_rel_err,
        "max_abs_err": max_abs_err,
    }


def _count_nonfinite(*arrays: np.ndarray | None) -> int:
    total = 0
    for a in arrays:
        if a is not None:
            total += int(np.size(a) - np.sum(np.isfinite(a)))
    return total


def evaluate_layer_outputs(
    h_orig: Any,
    h_comp: Any,
    layer_type: str = "non_routed",
    router_logits_orig: Any = None,
    router_logits_comp: Any = None,
    intermediate_orig: Any = None,
    intermediate_comp: Any = None,
    h_holdout_orig: Any = None,
    h_holdout_comp: Any = None,
    top_k: int = 8,
) -> dict[str, Any]:
    """Evaluate Level 1 layer-wise compression fidelity."""
    if layer_type not in ("non_routed", "moe"):
        raise ValueError(f"Unsupported layer_type: {layer_type!r}")

    ho = _to_numpy(h_orig)
    hc = _to_numpy(h_comp)
    rlo = _to_numpy(router_logits_orig)
    rlc = _to_numpy(router_logits_comp)
    io = _to_numpy(intermediate_orig)
    ic = _to_numpy(intermediate_comp)
    hho = _to_numpy(h_holdout_orig)
    hhc = _to_numpy(h_holdout_comp)

    assert ho is not None and hc is not None
    if ho.shape != hc.shape:
        raise ValueError(f"Shape mismatch: h_orig={ho.shape} vs h_comp={hc.shape}")

    cos_threshold = 0.995 if layer_type == "non_routed" else 0.985
    router_overlap_threshold = 0.90
    overfit_delta_threshold = 0.01

    nan_inf_count = _count_nonfinite(hc, rlc, ic, hhc)
    failures: list[str] = []

    if nan_inf_count > 0:
        failures.append(f"nan_inf_detected: {nan_inf_count} non-finite values")

    if nan_inf_count == 0:
        core = _cosine_and_l2(ho, hc)
    else:
        core = {
            "mean_cosine_similarity": float("nan"),
            "relative_l2_error": float("nan"),
            "sqnr_db": float("nan"),
            "p999_rel_err": float("nan"),
            "max_abs_err": float("nan"),
        }

    metrics: dict[str, Any] = dict(core)
    metrics["nan_inf_count"] = nan_inf_count

    if not math.isfinite(core["mean_cosine_similarity"]) or core["mean_cosine_similarity"] < cos_threshold:
        failures.append(
            f"cosine_below_threshold: {core['mean_cosine_similarity']:.6f} < {cos_threshold:.3f}"
        )

    # Top-8 router preservation
    if rlo is not None and rlc is not None:
        if rlo.shape != rlc.shape:
            raise ValueError(f"Router logits shape mismatch: {rlo.shape} vs {rlc.shape}")
        rlo2 = rlo.reshape(-1, rlo.shape[-1])
        rlc2 = rlc.reshape(-1, rlc.shape[-1])
        k = min(top_k, rlo2.shape[-1])
        orig_topk = np.argsort(rlo2, axis=-1)[:, -k:]
        comp_topk = np.argsort(rlc2, axis=-1)[:, -k:]

        overlaps = []
        exact_matches = 0
        for a, b in zip(orig_topk, comp_topk):
            sa, sb = set(a.tolist()), set(b.tolist())
            overlaps.append(len(sa & sb) / float(k))
            if sa == sb:
                exact_matches += 1
        overlap_mean = float(np.mean(overlaps)) if overlaps else 1.0
        exact_rate = exact_matches / float(len(overlaps)) if overlaps else 1.0
        metrics["router_overlap_at_8"] = overlap_mean
        metrics["router_exact_set_match"] = exact_rate
        if overlap_mean < router_overlap_threshold:
            failures.append(
                f"router_overlap_below_threshold: {overlap_mean:.4f} < {router_overlap_threshold:.2f}"
            )

    # Intra-expert ReLU^2 sparsity
    if ic is not None:
        abs_ic = np.abs(ic)
        metrics["sparsity_eq_0"] = float(np.mean(ic == 0.0))
        metrics["sparsity_lt_1e4"] = float(np.mean(abs_ic < 1e-4))
        metrics["sparsity_lt_1e2"] = float(np.mean(abs_ic < 1e-2))
        if io is not None:
            abs_io = np.abs(io)
            metrics["orig_sparsity_eq_0"] = float(np.mean(io == 0.0))
            metrics["orig_sparsity_lt_1e4"] = float(np.mean(abs_io < 1e-4))
            metrics["orig_sparsity_lt_1e2"] = float(np.mean(abs_io < 1e-2))

    # Calibration vs hold-out overfitting delta
    if hho is not None and hhc is not None:
        if hho.shape != hhc.shape:
            raise ValueError(f"Holdout shape mismatch: {hho.shape} vs {hhc.shape}")
        if _count_nonfinite(hhc) == 0:
            holdout_m = _cosine_and_l2(hho, hhc)
            overfit_cos_delta = core["mean_cosine_similarity"] - holdout_m["mean_cosine_similarity"]
            overfit_l2_delta = holdout_m["relative_l2_error"] - core["relative_l2_error"]
            metrics["holdout_mean_cosine_similarity"] = holdout_m["mean_cosine_similarity"]
            metrics["holdout_relative_l2_error"] = holdout_m["relative_l2_error"]
            metrics["overfit_cosine_delta"] = overfit_cos_delta
            metrics["overfit_rel_l2_delta"] = overfit_l2_delta
            if overfit_cos_delta > overfit_delta_threshold:
                failures.append(
                    f"calibration_overfit: cosine drop {overfit_cos_delta:.6f} > {overfit_delta_threshold:.3f}"
                )
            if holdout_m["mean_cosine_similarity"] < cos_threshold:
                failures.append(
                    f"holdout_cosine_below_threshold: {holdout_m['mean_cosine_similarity']:.6f} < {cos_threshold:.3f}"
                )

    return {
        "passed": len(failures) == 0,
        "layer_type": layer_type,
        "metrics": metrics,
        "thresholds": {
            "mean_cosine_similarity": cos_threshold,
            "nan_inf_count": 0,
            "router_overlap_at_8": router_overlap_threshold,
            "overfit_cosine_delta": overfit_delta_threshold,
        },
        "failures": failures,
    }


# ---------------------------------------------------------------------------
# LIVELLO 2: Task definitions (52 total tasks)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class CodingTask:
    task_id: str
    lang: str  # "python" | "c"
    prompt: str
    harness: str
    pass_solution: str
    bad_solution: str


@dataclass(frozen=True)
class MathTask:
    task_id: str
    prompt: str
    expected: str


@dataclass(frozen=True)
class JsonTask:
    task_id: str
    prompt: str
    validator: Callable[[Any], bool]
    pass_json: dict[str, Any]


@dataclass(frozen=True)
class ItalianTask:
    task_id: str
    prompt: str
    required_keywords: tuple[str, ...]
    min_words: int
    pass_text: str


@dataclass(frozen=True)
class NiahTask:
    task_id: str
    prompt: str
    needle: str
    token_approx: int


def _build_coding_tasks() -> list[CodingTask]:
    py_tasks = [
        CodingTask(
            task_id="py_01_two_sum",
            lang="python",
            prompt="Write Python function `two_sum(nums, target)` returning indices `(i, j)` with `i < j` such that `nums[i] + nums[j] == target`.",
            harness=(
                "from solution import two_sum\n"
                "assert two_sum([2, 7, 11, 15], 9) == (0, 1)\n"
                "assert two_sum([3, 2, 4], 6) == (1, 2)\n"
                "assert two_sum([-1, 0, 1, 2], 1) == (0, 3) or two_sum([-1, 0, 1, 2], 1) == (1, 2)\n"
            ),
            pass_solution=(
                "def two_sum(nums, target):\n"
                "    seen = {}\n"
                "    for i, v in enumerate(nums):\n"
                "        if target - v in seen:\n"
                "            return (seen[target - v], i)\n"
                "        seen[v] = i\n"
                "    raise ValueError('none')\n"
            ),
            bad_solution="def two_sum(nums, target):\n    return (0, 0)\n",
        ),
        CodingTask(
            task_id="py_02_lis",
            lang="python",
            prompt="Write Python function `lis_length(nums)` returning the length of the longest strictly increasing subsequence.",
            harness=(
                "from solution import lis_length\n"
                "assert lis_length([10, 9, 2, 5, 3, 7, 101, 18]) == 4\n"
                "assert lis_length([0, 1, 0, 3, 2, 3]) == 4\n"
                "assert lis_length([7, 7, 7]) == 1\n"
                "assert lis_length([]) == 0\n"
            ),
            pass_solution=(
                "from bisect import bisect_left\n"
                "def lis_length(nums):\n"
                "    tails = []\n"
                "    for x in nums:\n"
                "        i = bisect_left(tails, x)\n"
                "        if i == len(tails): tails.append(x)\n"
                "        else: tails[i] = x\n"
                "    return len(tails)\n"
            ),
            bad_solution="def lis_length(nums):\n    return len(nums)\n",
        ),
        CodingTask(
            task_id="py_03_valid_parens",
            lang="python",
            prompt="Write Python function `is_valid_brackets(s)` checking balanced `()[]{}` brackets.",
            harness=(
                "from solution import is_valid_brackets\n"
                "assert is_valid_brackets('()[]{}') is True\n"
                "assert is_valid_brackets('([{}])') is True\n"
                "assert is_valid_brackets('(]') is False\n"
                "assert is_valid_brackets('([)]') is False\n"
                "assert is_valid_brackets('') is True\n"
            ),
            pass_solution=(
                "def is_valid_brackets(s):\n"
                "    pairs = {')': '(', ']': '[', '}': '{'}\n"
                "    st = []\n"
                "    for ch in s:\n"
                "        if ch in '([{': st.append(ch)\n"
                "        elif ch in pairs:\n"
                "            if not st or st.pop() != pairs[ch]: return False\n"
                "    return not st\n"
            ),
            bad_solution="def is_valid_brackets(s):\n    return True\n",
        ),
        CodingTask(
            task_id="py_04_merge_intervals",
            lang="python",
            prompt="Write Python function `merge_intervals(intervals)` merging overlapping `[start, end]` intervals sorted by start.",
            harness=(
                "from solution import merge_intervals\n"
                "assert merge_intervals([[1,3],[2,6],[8,10],[15,18]]) == [[1,6],[8,10],[15,18]]\n"
                "assert merge_intervals([[1,4],[4,5]]) == [[1,5]]\n"
                "assert merge_intervals([]) == []\n"
            ),
            pass_solution=(
                "def merge_intervals(intervals):\n"
                "    res = []\n"
                "    for s, e in sorted(intervals):\n"
                "        if not res or res[-1][1] < s: res.append([s, e])\n"
                "        else: res[-1][1] = max(res[-1][1], e)\n"
                "    return res\n"
            ),
            bad_solution="def merge_intervals(intervals):\n    return intervals\n",
        ),
        CodingTask(
            task_id="py_05_coin_change",
            lang="python",
            prompt="Write Python function `min_coins(coins, amount)` returning minimum coins to make `amount`, or -1 if impossible.",
            harness=(
                "from solution import min_coins\n"
                "assert min_coins([1, 2, 5], 11) == 3\n"
                "assert min_coins([2], 3) == -1\n"
                "assert min_coins([1], 0) == 0\n"
            ),
            pass_solution=(
                "def min_coins(coins, amount):\n"
                "    big = amount + 1\n"
                "    dp = [big] * (amount + 1)\n"
                "    dp[0] = 0\n"
                "    for a in range(1, amount + 1):\n"
                "        for c in coins:\n"
                "            if c <= a and dp[a - c] + 1 < dp[a]:\n"
                "                dp[a] = dp[a - c] + 1\n"
                "    return -1 if dp[amount] == big else dp[amount]\n"
            ),
            bad_solution="def min_coins(coins, amount):\n    return -1\n",
        ),
        CodingTask(
            task_id="py_06_topo_cycle",
            lang="python",
            prompt="Write Python function `can_finish(n, edges)` returning True iff directed graph `(u, v)` has no cycle.",
            harness=(
                "from solution import can_finish\n"
                "assert can_finish(4, [(0,1),(1,2),(2,3)]) is True\n"
                "assert can_finish(3, [(0,1),(1,2),(2,0)]) is False\n"
                "assert can_finish(2, []) is True\n"
            ),
            pass_solution=(
                "from collections import deque\n"
                "def can_finish(n, edges):\n"
                "    adj = [[] for _ in range(n)]\n"
                "    indeg = [0] * n\n"
                "    for u, v in edges:\n"
                "        adj[u].append(v); indeg[v] += 1\n"
                "    q = deque(i for i in range(n) if indeg[i] == 0)\n"
                "    seen = 0\n"
                "    while q:\n"
                "        u = q.popleft(); seen += 1\n"
                "        for v in adj[u]:\n"
                "            indeg[v] -= 1\n"
                "            if indeg[v] == 0: q.append(v)\n"
                "    return seen == n\n"
            ),
            bad_solution="def can_finish(n, edges):\n    return False\n",
        ),
        CodingTask(
            task_id="py_07_edit_distance",
            lang="python",
            prompt="Write Python function `edit_distance(a, b)` returning Levenshtein distance between strings `a` and `b`.",
            harness=(
                "from solution import edit_distance\n"
                "assert edit_distance('horse', 'ros') == 3\n"
                "assert edit_distance('intention', 'execution') == 5\n"
                "assert edit_distance('', 'abc') == 3\n"
            ),
            pass_solution=(
                "def edit_distance(a, b):\n"
                "    m, n = len(a), len(b)\n"
                "    dp = list(range(n + 1))\n"
                "    for i in range(1, m + 1):\n"
                "        prev = dp[0]; dp[0] = i\n"
                "        for j in range(1, n + 1):\n"
                "            cur = dp[j]\n"
                "            if a[i-1] == b[j-1]: dp[j] = prev\n"
                "            else: dp[j] = 1 + min(prev, dp[j], dp[j-1])\n"
                "            prev = cur\n"
                "    return dp[n]\n"
            ),
            bad_solution="def edit_distance(a, b):\n    return abs(len(a) - len(b))\n",
        ),
        CodingTask(
            task_id="py_08_rle",
            lang="python",
            prompt="Write Python function `rle_encode(s)` returning run-length encoding like `'aaabbc' -> 'a3b2c1'`.",
            harness=(
                "from solution import rle_encode\n"
                "assert rle_encode('aaabbc') == 'a3b2c1'\n"
                "assert rle_encode('') == ''\n"
                "assert rle_encode('x') == 'x1'\n"
            ),
            pass_solution=(
                "def rle_encode(s):\n"
                "    if not s: return ''\n"
                "    out = []; cur = s[0]; cnt = 1\n"
                "    for ch in s[1:]:\n"
                "        if ch == cur: cnt += 1\n"
                "        else: out.append(f'{cur}{cnt}'); cur = ch; cnt = 1\n"
                "    out.append(f'{cur}{cnt}')\n"
                "    return ''.join(out)\n"
            ),
            bad_solution="def rle_encode(s):\n    return s\n",
        ),
        CodingTask(
            task_id="py_09_mod_pow",
            lang="python",
            prompt="Write Python function `mod_pow(base, exp, mod)` computing `(base ** exp) % mod` using binary exponentiation.",
            harness=(
                "from solution import mod_pow\n"
                "assert mod_pow(2, 10, 1000) == 24\n"
                "assert mod_pow(7, 2025, 13) == 8\n"
                "assert mod_pow(5, 0, 1) == 0\n"
            ),
            pass_solution=(
                "def mod_pow(base, exp, mod):\n"
                "    if mod == 1: return 0\n"
                "    res = 1; base %= mod\n"
                "    while exp > 0:\n"
                "        if exp & 1: res = (res * base) % mod\n"
                "        base = (base * base) % mod\n"
                "        exp >>= 1\n"
                "    return res\n"
            ),
            bad_solution="def mod_pow(base, exp, mod):\n    return 1\n",
        ),
        CodingTask(
            task_id="py_10_kth_largest",
            lang="python",
            prompt="Write Python function `kth_largest(nums, k)` returning the k-th largest element (1-indexed).",
            harness=(
                "from solution import kth_largest\n"
                "assert kth_largest([3,2,1,5,6,4], 2) == 5\n"
                "assert kth_largest([3,2,3,1,2,4,5,5,6], 4) == 4\n"
            ),
            pass_solution=(
                "import heapq\n"
                "def kth_largest(nums, k):\n"
                "    return heapq.nlargest(k, nums)[-1]\n"
            ),
            bad_solution="def kth_largest(nums, k):\n    return nums[0]\n",
        ),
        CodingTask(
            task_id="py_11_trie_prefix",
            lang="python",
            prompt="Write Python function `count_with_prefix(words, prefix)` returning how many words start with `prefix`.",
            harness=(
                "from solution import count_with_prefix\n"
                "assert count_with_prefix(['apple', 'app', 'apricot', 'banana'], 'ap') == 3\n"
                "assert count_with_prefix(['a', 'b'], 'c') == 0\n"
            ),
            pass_solution=(
                "def count_with_prefix(words, prefix):\n"
                "    return sum(1 for w in words if w.startswith(prefix))\n"
            ),
            bad_solution="def count_with_prefix(words, prefix):\n    return 0\n",
        ),
        CodingTask(
            task_id="py_12_matrix_rot",
            lang="python",
            prompt="Write Python function `rotate_90(mat)` returning a new n x n matrix rotated 90 degrees clockwise.",
            harness=(
                "from solution import rotate_90\n"
                "assert rotate_90([[1,2],[3,4]]) == [[3,1],[4,2]]\n"
                "assert rotate_90([[1,2,3],[4,5,6],[7,8,9]]) == [[7,4,1],[8,5,2],[9,6,3]]\n"
            ),
            pass_solution=(
                "def rotate_90(mat):\n"
                "    n = len(mat)\n"
                "    return [[mat[n - 1 - j][i] for j in range(n)] for i in range(n)]\n"
            ),
            bad_solution="def rotate_90(mat):\n    return mat\n",
        ),
    ]

    c_tasks = [
        CodingTask(
            task_id="c_01_popcount",
            lang="c",
            prompt="Write C11 function `int popcount32(uint32_t x)` returning the number of set bits in `x`.",
            harness=(
                "#include <assert.h>\n#include <stdint.h>\n"
                "int popcount32(uint32_t x);\n"
                "int main(void) {\n"
                "    assert(popcount32(0u) == 0);\n"
                "    assert(popcount32(0xFFFFFFFFu) == 32);\n"
                "    assert(popcount32(0xA5A5A5A5u) == 16);\n"
                "    return 0;\n"
                "}\n"
            ),
            pass_solution=(
                "#include <stdint.h>\n"
                "int popcount32(uint32_t x) {\n"
                "    int c = 0;\n"
                "    while (x) { x &= (x - 1u); ++c; }\n"
                "    return c;\n"
                "}\n"
            ),
            bad_solution="#include <stdint.h>\nint popcount32(uint32_t x) { return 0; }\n",
        ),
        CodingTask(
            task_id="c_02_bsearch",
            lang="c",
            prompt="Write C11 function `int lower_bound_i32(const int *a, int n, int target)` returning first index >= target.",
            harness=(
                "#include <assert.h>\n"
                "int lower_bound_i32(const int *a, int n, int target);\n"
                "int main(void) {\n"
                "    int a[] = {1, 3, 3, 5, 9};\n"
                "    assert(lower_bound_i32(a, 5, 3) == 1);\n"
                "    assert(lower_bound_i32(a, 5, 4) == 3);\n"
                "    assert(lower_bound_i32(a, 5, 10) == 5);\n"
                "    return 0;\n"
                "}\n"
            ),
            pass_solution=(
                "int lower_bound_i32(const int *a, int n, int target) {\n"
                "    int lo = 0, hi = n;\n"
                "    while (lo < hi) {\n"
                "        int mid = lo + (hi - lo) / 2;\n"
                "        if (a[mid] < target) lo = mid + 1;\n"
                "        else hi = mid;\n"
                "    }\n"
                "    return lo;\n"
                "}\n"
            ),
            bad_solution="int lower_bound_i32(const int *a, int n, int target) { return -1; }\n",
        ),
        CodingTask(
            task_id="c_03_gcd",
            lang="c",
            prompt="Write C11 function `long long gcd_ll(long long a, long long b)` returning non-negative GCD.",
            harness=(
                "#include <assert.h>\n"
                "long long gcd_ll(long long a, long long b);\n"
                "int main(void) {\n"
                "    assert(gcd_ll(48, 18) == 6);\n"
                "    assert(gcd_ll(-24, 36) == 12);\n"
                "    assert(gcd_ll(0, 7) == 7);\n"
                "    return 0;\n"
                "}\n"
            ),
            pass_solution=(
                "long long gcd_ll(long long a, long long b) {\n"
                "    if (a < 0) a = -a;\n"
                "    if (b < 0) b = -b;\n"
                "    while (b != 0) { long long t = a % b; a = b; b = t; }\n"
                "    return a;\n"
                "}\n"
            ),
            bad_solution="long long gcd_ll(long long a, long long b) { return 1; }\n",
        ),
        CodingTask(
            task_id="c_04_reverse_bytes",
            lang="c",
            prompt="Write C11 function `uint32_t bswap32(uint32_t x)` reversing the 4 bytes of `x`.",
            harness=(
                "#include <assert.h>\n#include <stdint.h>\n"
                "uint32_t bswap32(uint32_t x);\n"
                "int main(void) {\n"
                "    assert(bswap32(0x12345678u) == 0x78563412u);\n"
                "    assert(bswap32(0x00000001u) == 0x01000000u);\n"
                "    return 0;\n"
                "}\n"
            ),
            pass_solution=(
                "#include <stdint.h>\n"
                "uint32_t bswap32(uint32_t x) {\n"
                "    return ((x & 0x000000FFu) << 24) |\n"
                "           ((x & 0x0000FF00u) << 8)  |\n"
                "           ((x & 0x00FF0000u) >> 8)  |\n"
                "           ((x & 0xFF000000u) >> 24);\n"
                "}\n"
            ),
            bad_solution="#include <stdint.h>\nuint32_t bswap32(uint32_t x) { return x; }\n",
        ),
        CodingTask(
            task_id="c_05_kadane",
            lang="c",
            prompt="Write C11 function `int max_subarray(const int *a, int n)` returning maximum contiguous subarray sum (n >= 1).",
            harness=(
                "#include <assert.h>\n"
                "int max_subarray(const int *a, int n);\n"
                "int main(void) {\n"
                "    int a[] = {-2, 1, -3, 4, -1, 2, 1, -5, 4};\n"
                "    int b[] = {-5, -2, -8};\n"
                "    assert(max_subarray(a, 9) == 6);\n"
                "    assert(max_subarray(b, 3) == -2);\n"
                "    return 0;\n"
                "}\n"
            ),
            pass_solution=(
                "int max_subarray(const int *a, int n) {\n"
                "    int best = a[0], cur = a[0];\n"
                "    for (int i = 1; i < n; ++i) {\n"
                "        cur = (cur + a[i] > a[i]) ? (cur + a[i]) : a[i];\n"
                "        if (cur > best) best = cur;\n"
                "    }\n"
                "    return best;\n"
                "}\n"
            ),
            bad_solution="int max_subarray(const int *a, int n) { return 0; }\n",
        ),
        CodingTask(
            task_id="c_06_is_pow2",
            lang="c",
            prompt="Write C11 function `int is_power_of_two(uint64_t x)` returning 1 if `x` is a power of two, 0 otherwise.",
            harness=(
                "#include <assert.h>\n#include <stdint.h>\n"
                "int is_power_of_two(uint64_t x);\n"
                "int main(void) {\n"
                "    assert(is_power_of_two(0) == 0);\n"
                "    assert(is_power_of_two(1) == 1);\n"
                "    assert(is_power_of_two(1024) == 1);\n"
                "    assert(is_power_of_two(1023) == 0);\n"
                "    return 0;\n"
                "}\n"
            ),
            pass_solution=(
                "#include <stdint.h>\n"
                "int is_power_of_two(uint64_t x) {\n"
                "    return x != 0 && (x & (x - 1ULL)) == 0;\n"
                "}\n"
            ),
            bad_solution="#include <stdint.h>\nint is_power_of_two(uint64_t x) { return 0; }\n",
        ),
        CodingTask(
            task_id="c_07_crc32",
            lang="c",
            prompt="Write C11 function `uint32_t crc32_bitwise(const uint8_t *data, size_t len)` implementing IEEE 802.3 CRC-32.",
            harness=(
                "#include <assert.h>\n#include <stddef.h>\n#include <stdint.h>\n"
                "uint32_t crc32_bitwise(const uint8_t *data, size_t len);\n"
                "int main(void) {\n"
                "    const uint8_t s[] = \"123456789\";\n"
                "    assert(crc32_bitwise(s, 9) == 0xCBF43926u);\n"
                "    assert(crc32_bitwise(s, 0) == 0x00000000u);\n"
                "    return 0;\n"
                "}\n"
            ),
            pass_solution=(
                "#include <stddef.h>\n#include <stdint.h>\n"
                "uint32_t crc32_bitwise(const uint8_t *data, size_t len) {\n"
                "    uint32_t crc = 0xFFFFFFFFu;\n"
                "    for (size_t i = 0; i < len; ++i) {\n"
                "        crc ^= data[i];\n"
                "        for (int b = 0; b < 8; ++b) {\n"
                "            uint32_t m = -(crc & 1u);\n"
                "            crc = (crc >> 1) ^ (0xEDB88320u & m);\n"
                "        }\n"
                "    }\n"
                "    return ~crc;\n"
                "}\n"
            ),
            bad_solution="#include <stddef.h>\n#include <stdint.h>\nuint32_t crc32_bitwise(const uint8_t *d, size_t l) { return 0; }\n",
        ),
        CodingTask(
            task_id="c_08_dot_f64",
            lang="c",
            prompt="Write C11 function `double dot_f64(const double *a, const double *b, int n)` returning dot product.",
            harness=(
                "#include <assert.h>\n#include <math.h>\n"
                "double dot_f64(const double *a, const double *b, int n);\n"
                "int main(void) {\n"
                "    double a[] = {1.5, -2.0, 4.0};\n"
                "    double b[] = {2.0, 3.0, 0.5};\n"
                "    assert(fabs(dot_f64(a, b, 3) - (-1.0)) < 1e-9);\n"
                "    return 0;\n"
                "}\n"
            ),
            pass_solution=(
                "double dot_f64(const double *a, const double *b, int n) {\n"
                "    double s = 0.0;\n"
                "    for (int i = 0; i < n; ++i) s += a[i] * b[i];\n"
                "    return s;\n"
                "}\n"
            ),
            bad_solution="double dot_f64(const double *a, const double *b, int n) { return 99.0; }\n",
        ),
    ]
    return py_tasks + c_tasks


def _build_math_tasks() -> list[MathTask]:
    specs = [
        ("math_01", "Compute 7^2025 mod 13. Put final integer inside \\boxed{}.", "8"),
        ("math_02", "How many non-negative integer solutions to x1 + x2 + x3 = 12 with x1 <= 4?", "55"),
        ("math_03", "Smallest positive integer x with x ≡ 2 (mod 3), x ≡ 3 (mod 5), x ≡ 2 (mod 7).", "23"),
        ("math_04", "Largest eigenvalue of [[5, 2], [2, 2]].", "6"),
        ("math_05", "Minimum of x + 9/x for x > 0.", "6"),
        ("math_06", "Number of ways to arrange the letters of LEVEL.", "30"),
        ("math_07", "Sum of all positive divisors of 28.", "56"),
        ("math_08", "Compute C(10, 3).", "120"),
        ("math_09", "If 3x + 7 = 25, find x.", "6"),
        ("math_10", "What is the 10th Fibonacci number with F(1)=1, F(2)=1?", "55"),
        ("math_11", "Find the remainder when 2^100 is divided by 7.", "2"),
        ("math_12", "Solve x^2 - 9x + 20 = 0; give the larger root.", "5"),
        ("math_13", "How many edges does a complete graph K_9 have?", "36"),
        ("math_14", "Compute gcd(252, 105).", "21"),
        ("math_15", "If log2(x) = 7, what is x?", "128"),
    ]
    return [MathTask(tid, p, ans) for tid, p, ans in specs]


def _build_json_tasks() -> list[JsonTask]:
    return [
        JsonTask(
            "json_01",
            'Return ONLY JSON: {"status": "ok", "count": <int >= 1>}.',
            lambda d: isinstance(d, dict) and d.get("status") == "ok" and isinstance(d.get("count"), int) and not isinstance(d.get("count"), bool) and d["count"] >= 1,
            {"status": "ok", "count": 3},
        ),
        JsonTask(
            "json_02",
            'Return ONLY JSON: {"name": <non-empty str>, "tags": <list of >=2 strings>}.',
            lambda d: isinstance(d, dict) and isinstance(d.get("name"), str) and bool(d["name"]) and isinstance(d.get("tags"), list) and len(d["tags"]) >= 2 and all(isinstance(x, str) for x in d["tags"]),
            {"name": "ergo", "tags": ["moe", "swa"]},
        ),
        JsonTask(
            "json_03",
            'Return ONLY JSON: {"layer": "moe", "top_k": 8, "active": true}.',
            lambda d: isinstance(d, dict) and d.get("layer") == "moe" and d.get("top_k") == 8 and d.get("active") is True,
            {"layer": "moe", "top_k": 8, "active": True},
        ),
        JsonTask(
            "json_04",
            'Return ONLY JSON: {"items": [{"id": 1}, {"id": 2}]}.',
            lambda d: isinstance(d, dict) and isinstance(d.get("items"), list) and len(d["items"]) == 2 and d["items"][0].get("id") == 1 and d["items"][1].get("id") == 2,
            {"items": [{"id": 1}, {"id": 2}]},
        ),
        JsonTask(
            "json_05",
            'Return ONLY JSON: {"min": <number>, "max": <number>} with min < max.',
            lambda d: isinstance(d, dict) and isinstance(d.get("min"), (int, float)) and isinstance(d.get("max"), (int, float)) and d["min"] < d["max"],
            {"min": 1, "max": 10},
        ),
        JsonTask(
            "json_06",
            'Return ONLY JSON: {"lang": "it", "tokens": <int between 10 and 100>}.',
            lambda d: isinstance(d, dict) and d.get("lang") == "it" and isinstance(d.get("tokens"), int) and 10 <= d["tokens"] <= 100,
            {"lang": "it", "tokens": 42},
        ),
        JsonTask(
            "json_07",
            'Return ONLY JSON: {"passed": true, "failures": []}.',
            lambda d: isinstance(d, dict) and d.get("passed") is True and d.get("failures") == [],
            {"passed": True, "failures": []},
        ),
        JsonTask(
            "json_08",
            'Return ONLY JSON: {"algo": "dijkstra", "complexity": "O((V+E) log V)"}.',
            lambda d: isinstance(d, dict) and d.get("algo") == "dijkstra" and isinstance(d.get("complexity"), str) and "log" in d["complexity"],
            {"algo": "dijkstra", "complexity": "O((V+E) log V)"},
        ),
        JsonTask(
            "json_09",
            'Return ONLY JSON: {"bits": 4, "group_size": 32}.',
            lambda d: isinstance(d, dict) and d.get("bits") == 4 and d.get("group_size") == 32,
            {"bits": 4, "group_size": 32},
        ),
        JsonTask(
            "json_10",
            'Return ONLY JSON: {"version": "1.0", "checks": ["l1", "l2"]}.',
            lambda d: isinstance(d, dict) and d.get("version") == "1.0" and d.get("checks") == ["l1", "l2"],
            {"version": "1.0", "checks": ["l1", "l2"]},
        ),
    ]


def _build_italian_tasks() -> list[ItalianTask]:
    return [
        ItalianTask(
            "it_01",
            "Spiega in italiano in almeno 20 parole cos'e la quantizzazione di un modello neurale.",
            ("modello", "pesi", "bit"),
            20,
            "La quantizzazione riduce la precisione dei pesi di un modello neurale da virgola mobile a pochi bit, riducendo memoria e banda mantenendo la qualita.",
        ),
        ItalianTask(
            "it_02",
            "Descrivi in italiano in almeno 20 parole il vantaggio della cache KV.",
            ("cache", "token", "memoria"),
            20,
            "La cache KV conserva chiavi e valori dei token gia elaborati per evitare ricalcoli durante la generazione, riducendo la latenza e ottimizzando la memoria.",
        ),
        ItalianTask(
            "it_03",
            "Scrivi in italiano un breve paragrafo di almeno 20 parole su una stazione ferroviaria al mattino.",
            ("treno", "binario", "mattino"),
            20,
            "Al mattino presto il treno regionale entra silenzioso sul primo binario mentre i pendolari controllano gli orari sotto la pensilina illuminata della stazione.",
        ),
        ItalianTask(
            "it_04",
            "Spiega in italiano in almeno 20 parole perche si usa un corpus di hold-out.",
            ("dati", "verifica", "calibrazione"),
            20,
            "Un corpus di hold-out separa i dati di verifica da quelli di calibrazione per controllare che il modello compresso non perda capacita di generalizzazione.",
        ),
        ItalianTask(
            "it_05",
            "Riassumi in italiano in almeno 20 parole il ruolo del router in una rete MoE.",
            ("router", "esperti", "token"),
            20,
            "In una rete MoE il router seleziona per ogni token soltanto gli esperti piu adatti, attivando una piccola frazione dei parametri totali.",
        ),
    ]


def _build_niah_tasks() -> list[NiahTask]:
    filler = (
        "The observatory logs barometric pressure, wind shear, and cloud ceiling every hour "
        "across coastal stations along the northern archipelago. "
    )
    # ~1,024 tokens (>512)
    hay1 = (filler * 34) + " SECRET_CODE_ALPHA=ERGO-7492-SWA " + (filler * 34)
    # ~2,048 tokens (>512)
    hay2 = (filler * 68) + " SECRET_CODE_BETA=COMPACT-3819-GLOBAL " + (filler * 68)
    return [
        NiahTask(
            "niah_1024",
            f"Read the following log carefully and return ONLY the exact value of SECRET_CODE_ALPHA.\n\n{hay1}",
            "ERGO-7492-SWA",
            len(hay1.split()),
        ),
        NiahTask(
            "niah_2048",
            f"Read the following log carefully and return ONLY the exact value of SECRET_CODE_BETA.\n\n{hay2}",
            "COMPACT-3819-GLOBAL",
            len(hay2.split()),
        ),
    ]


# ---------------------------------------------------------------------------
# Backends
# ---------------------------------------------------------------------------

def _call_ds4(
    prompt: str,
    ds4_bin: str,
    model: str,
    extra_args: str = "",
    timeout: int = 300,
) -> str:
    cmd = [ds4_bin, "--model", model, "--temp", "0", "--prompt", prompt]
    if extra_args:
        cmd.extend(shlex.split(extra_args))
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"ds4 failed (rc={proc.returncode}): {proc.stderr.strip()}")
    return proc.stdout


def _parse_chat_completion_response(data: dict[str, Any]) -> str:
    """Extract assistant content from an OpenAI-compatible chat completion JSON."""
    choice = data["choices"][0]
    msg = choice["message"]
    content = msg.get("content") or ""
    reasoning = msg.get("reasoning_content")
    if isinstance(reasoning, str) and reasoning.strip():
        if not content and choice.get("finish_reason") == "length":
            return f"<think>{reasoning}"
        return f"<think>{reasoning}</think>\n{content}"
    return content


def _call_ds4_server_detailed(
    prompt: str,
    ds4_url: str = "http://127.0.0.1:8080",
    model: str = "",
    max_tokens: int = 2048,
    timeout: int = 300,
    enable_thinking: bool | None = None,
) -> tuple[str, dict[str, Any]]:
    """Call an OpenAI-compatible ds4-server endpoint and return (text, meta)."""
    url = f"{ds4_url.rstrip('/')}/v1/chat/completions"
    body: dict[str, Any] = {
        "model": model or "ergo",
        "temperature": 0,
        "max_tokens": max_tokens,
        "messages": [{"role": "user", "content": prompt}],
    }
    if enable_thinking is not None:
        body["chat_template_kwargs"] = {"enable_thinking": bool(enable_thinking)}
    payload = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except urllib.error.URLError as exc:
        raise RuntimeError(f"ds4-server request failed ({url}): {exc}") from exc
    choice = data["choices"][0]
    usage = data.get("usage")
    meta: dict[str, Any] = {
        "usage": usage if isinstance(usage, dict) else {},
        "finish_reason": choice.get("finish_reason"),
    }
    return _parse_chat_completion_response(data), meta


def _call_ds4_server(
    prompt: str,
    ds4_url: str = "http://127.0.0.1:8080",
    model: str = "",
    max_tokens: int = 2048,
    timeout: int = 300,
    enable_thinking: bool | None = None,
) -> str:
    text, _ = _call_ds4_server_detailed(
        prompt,
        ds4_url=ds4_url,
        model=model,
        max_tokens=max_tokens,
        timeout=timeout,
        enable_thinking=enable_thinking,
    )
    return text


def _call_openrouter(prompt: str, model: str = "amazon/ergo-1.0") -> str:
    api_key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("OPENROUTER_API_KEY environment variable is not set")
    payload = json.dumps({
        "model": model,
        "temperature": 0,
        "messages": [{"role": "user", "content": prompt}],
    }).encode("utf-8")
    req = urllib.request.Request(
        "https://openrouter.ai/api/v1/chat/completions",
        data=payload,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except urllib.error.URLError as exc:
        raise RuntimeError(f"OpenRouter request failed: {exc}") from exc
    return data["choices"][0]["message"]["content"]


# ---------------------------------------------------------------------------
# Task evaluators
# ---------------------------------------------------------------------------

def _strip_think(response: str) -> str:
    """Return the substring after the last </think> if present (else full response)."""
    if "</think>" in response:
        return response.split("</think>")[-1]
    return response


def _extract_code(response: str, lang: str) -> str:
    m = re.search(rf"```{lang}\s*(.*?)```", response, re.DOTALL | re.IGNORECASE)
    if m:
        return m.group(1).strip()
    m = re.search(r"```\s*(.*?)```", response, re.DOTALL)
    if m:
        return m.group(1).strip()
    return response.strip()


def _eval_coding_task(task: CodingTask, response: str) -> bool:
    code = _extract_code(_strip_think(response), task.lang)
    if not code:
        return False
    with tempfile.TemporaryDirectory() as tmpdir:
        if task.lang == "python":
            sol_path = os.path.join(tmpdir, "solution.py")
            test_path = os.path.join(tmpdir, "test_harness.py")
            with open(sol_path, "w", encoding="utf-8") as f:
                f.write(code + "\n")
            with open(test_path, "w", encoding="utf-8") as f:
                f.write(task.harness)
            proc = subprocess.run(
                [sys.executable, test_path],
                cwd=tmpdir,
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
            return proc.returncode == 0
        else:
            c_path = os.path.join(tmpdir, "solution.c")
            bin_path = os.path.join(tmpdir, "solution_bin")
            with open(c_path, "w", encoding="utf-8") as f:
                f.write(code + "\n\n" + task.harness)
            comp = subprocess.run(
                ["gcc", "-O2", "-std=c11", c_path, "-lm", "-o", bin_path],
                cwd=tmpdir,
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
            if comp.returncode != 0:
                return False
            run = subprocess.run(
                [bin_path],
                cwd=tmpdir,
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
            return run.returncode == 0


def _check_think_closure(response: str) -> bool:
    """Return True if <think> is cleanly closed before final answer (or absent)."""
    opens = [m.start() for m in re.finditer(r"<think>", response)]
    closes = [m.start() for m in re.finditer(r"</think>", response)]
    if not opens and not closes:
        return True
    if len(opens) != len(closes):
        return False
    for o, c in zip(opens, closes):
        if o >= c:
            return False
    after_last = response[closes[-1] + len("</think>") :].strip()
    return len(after_last) > 0


def _extract_boxed_contents(text: str) -> list[str]:
    """Extract contents of all \\boxed{...} expressions using balanced braces."""
    results: list[str] = []
    marker = "\\boxed{"
    idx = 0
    while True:
        start = text.find(marker, idx)
        if start == -1:
            break
        pos = start + len(marker)
        depth = 1
        while pos < len(text) and depth > 0:
            ch = text[pos]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
            pos += 1
        if depth == 0:
            results.append(text[start + len(marker) : pos - 1])
            idx = pos
        else:
            break
    return results


def _extract_math_answer(response: str) -> str:
    tail = _strip_think(response)
    boxed = _extract_boxed_contents(tail)
    if boxed:
        cand = boxed[-1].strip()
        if "=" in cand:
            cand = cand.split("=")[-1].strip()
        elif "\\equiv" in cand or "≡" in cand:
            cand = re.split(r"\\equiv|≡", cand)[-1]
            cand = re.split(r"\\pmod|\(mod", cand)[0].strip()
        if re.fullmatch(r"[-+]?\d+(?:\.\d+)?", cand):
            return cand
        nums = re.findall(r"[-+]?\d+(?:\.\d+)?", cand)
        return nums[-1].strip() if nums else cand
    ans_m = re.findall(r"(?:Answer|answer)\s*[:=]\s*([-+]?\d+(?:\.\d+)?)", tail)
    if ans_m:
        return ans_m[-1].strip()
    equiv_m = re.findall(
        r"(?:\\equiv|≡)\s*([-+]?\d+(?:\.\d+)?)\s*(?:\\pmod|\(mod)",
        tail,
    )
    if equiv_m:
        return equiv_m[-1].strip()
    nums = re.findall(r"[-+]?\d+(?:\.\d+)?", tail)
    return nums[-1].strip() if nums else ""


def _eval_json_task(task: JsonTask, response: str) -> bool:
    raw = _strip_think(response).strip()
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", raw, re.DOTALL | re.IGNORECASE)
    if m:
        raw = m.group(1)
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        return False
    return bool(task.validator(parsed))


def _eval_italian_task(task: ItalianTask, response: str) -> bool:
    low = _strip_think(response).lower()
    words = re.findall(r"[a-zàèéìòù]+", low)
    if len(words) < task.min_words:
        return False
    it_markers = {"il", "la", "le", "di", "che", "per", "una", "un", "in", "con", "del", "della", "dei"}
    if not (set(words) & it_markers):
        return False
    return all(kw in low for kw in task.required_keywords)


def _eval_niah_task(task: NiahTask, response: str) -> bool:
    return task.needle in _strip_think(response)


# ---------------------------------------------------------------------------
# LIVELLO 2: Main runner & baseline diff
# ---------------------------------------------------------------------------

def _write_json_atomic(path: str, data: Any) -> None:
    """Atomically write JSON data to path using a temporary file and os.replace."""
    abs_path = os.path.abspath(path)
    parent = os.path.dirname(abs_path)
    os.makedirs(parent, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(prefix=".tmp_", suffix=".json", dir=parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
        os.replace(tmp_path, abs_path)
    except BaseException:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)
        raise


def run_level2_eval(
    backend: str = "mock",
    mock_mode: str = "pass",
    ds4_bin: str = "",
    model: str = "",
    extra_args: str = "",
    baseline_json: str | None = None,
    ds4_url: str = "http://127.0.0.1:8080",
    timeout: int = 300,
    max_tokens: int = 2048,
    save_responses: str | None = None,
    resume: bool = False,
    task_filter: list[str] | None = None,
    think_mode: str = "default",
    non_think_max_tokens: int | None = None,
) -> dict[str, Any]:
    """Run all 52 Level 2 tasks (or filtered subset) against the selected backend."""
    if think_mode not in ("default", "none", "math-only"):
        raise ValueError(f"Unknown think_mode: {think_mode!r}")
    run_t0 = time.monotonic()
    coding_tasks = _build_coding_tasks()
    math_tasks = _build_math_tasks()
    json_tasks = _build_json_tasks()
    italian_tasks = _build_italian_tasks()
    niah_tasks = _build_niah_tasks()

    coding_by_id = {t.task_id: t for t in coding_tasks}
    math_by_id = {t.task_id: t for t in math_tasks}
    json_by_id = {t.task_id: t for t in json_tasks}
    it_by_id = {t.task_id: t for t in italian_tasks}
    niah_by_id = {t.task_id: t for t in niah_tasks}

    if task_filter is not None:
        filter_set = set(task_filter)
        coding_tasks = [t for t in coding_tasks if "coding" in filter_set or t.task_id in filter_set]
        math_tasks = [t for t in math_tasks if "math" in filter_set or t.task_id in filter_set]
        json_tasks = [t for t in json_tasks if "json" in filter_set or t.task_id in filter_set]
        italian_tasks = [t for t in italian_tasks if "italian" in filter_set or t.task_id in filter_set]
        niah_tasks = [t for t in niah_tasks if "niah" in filter_set or t.task_id in filter_set]

    resumed_by_id: dict[str, dict[str, Any]] = {}
    merged_by_id: dict[str, dict[str, Any]] = {}
    if resume and save_responses and os.path.exists(save_responses):
        with open(save_responses, "r", encoding="utf-8") as f:
            prev_entries = json.load(f)
        if isinstance(prev_entries, list):
            for entry in prev_entries:
                if isinstance(entry, dict) and entry.get("task_id"):
                    tid_str = str(entry["task_id"])
                    merged_by_id[tid_str] = entry
                    if not entry.get("error"):
                        resumed_by_id[tid_str] = entry

    def generate(task_id: str, prompt: str, enable_thinking: bool | None = None) -> tuple[str, dict[str, Any]]:
        if backend == "mock":
            if mock_mode == "loop":
                return "loop_token_alpha " * 30 + " NaN ", {}
            if mock_mode == "pass":
                if task_id in coding_by_id:
                    t = coding_by_id[task_id]
                    return f"```{t.lang}\n{t.pass_solution}```", {}
                if task_id in math_by_id:
                    return f"<think>Step by step derivation.</think>\n\\boxed{{{math_by_id[task_id].expected}}}", {}
                if task_id in json_by_id:
                    return json.dumps(json_by_id[task_id].pass_json), {}
                if task_id in it_by_id:
                    return it_by_id[task_id].pass_text, {}
                if task_id in niah_by_id:
                    return niah_by_id[task_id].needle, {}
            if mock_mode == "degraded":
                if task_id in coding_by_id:
                    t = coding_by_id[task_id]
                    return f"```{t.lang}\n{t.bad_solution}```", {}
                if task_id in math_by_id:
                    return "<think>Unclosed thinking...\n999999", {}
                if task_id in json_by_id:
                    return "{invalid json", {}
                if task_id in it_by_id:
                    return "English only short.", {}
                if task_id in niah_by_id:
                    return "UNKNOWN", {}
            raise ValueError(f"Unknown mock_mode: {mock_mode!r}")
        if backend == "ds4":
            if not ds4_bin or not model:
                raise ValueError("--ds4-bin and --model are required for ds4 backend")
            return _call_ds4(prompt, ds4_bin=ds4_bin, model=model, extra_args=extra_args, timeout=timeout), {}
        if backend == "ds4-server":
            effective_max_tokens = (
                non_think_max_tokens
                if enable_thinking is False and non_think_max_tokens is not None
                else max_tokens
            )
            return _call_ds4_server_detailed(
                prompt,
                ds4_url=ds4_url,
                model=model,
                max_tokens=effective_max_tokens,
                timeout=timeout,
                enable_thinking=enable_thinking,
            )
        if backend == "openrouter":
            return _call_openrouter(prompt, model=model or "amazon/ergo-1.0"), {}
        raise ValueError(f"Unknown backend: {backend!r}")

    total_tasks = len(coding_tasks) + len(math_tasks) + len(json_tasks) + len(italian_tasks) + len(niah_tasks)
    collapses: list[dict[str, Any]] = []
    total_usage = {
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "total_tokens": 0,
    }
    task_idx = 0

    def _accumulate_usage(usage: dict[str, Any]) -> None:
        for k in ("prompt_tokens", "completion_tokens", "total_tokens"):
            val = usage.get(k)
            if isinstance(val, (int, float)):
                total_usage[k] += int(val)

    def run_one(suite: str, tid: str, prompt: str, eval_fn: Callable[[str], bool]) -> bool:
        nonlocal task_idx, think_clean
        task_idx += 1

        if think_mode == "default":
            enable_thinking: bool | None = None
        elif think_mode == "none":
            enable_thinking = False
        else:
            enable_thinking = True if suite == "math" else False

        if tid in resumed_by_id:
            entry = dict(resumed_by_id[tid])
            resp = str(entry.get("response") or "")
            passed = bool(entry.get("passed", False))
            collapsed = bool(entry.get("collapsed", False))
            if collapsed:
                collapses.append({"task_id": tid, "reasons": detect_collapse(resp)["reasons"]})
            if suite == "math" and _check_think_closure(resp):
                think_clean += 1
            usage = entry.get("usage") if isinstance(entry.get("usage"), dict) else {}
            _accumulate_usage(usage)
            status = "PASS" if passed else "FAIL"
            print(f"[qa {task_idx}/{total_tasks}] {tid} RESUMED ({status})", flush=True)
            merged_by_id[tid] = entry
            return passed

        t0 = time.monotonic()
        error: str | None = None
        resp = ""
        meta: dict[str, Any] = {}
        try:
            resp, meta = generate(tid, prompt, enable_thinking=enable_thinking)
        except Exception as exc:
            error = str(exc) or exc.__class__.__name__
        elapsed = time.monotonic() - t0

        if error is not None:
            collapsed = False
            passed = False
            print(f"[qa {task_idx}/{total_tasks}] {tid} ERROR ({elapsed:.1f}s): {error}", flush=True)
        else:
            c = detect_collapse(resp)
            collapsed = bool(c["collapsed"])
            if collapsed:
                collapses.append({"task_id": tid, "reasons": c["reasons"]})
            passed = eval_fn(resp)
            status = "PASS" if passed else "FAIL"
            print(f"[qa {task_idx}/{total_tasks}] {tid} {status} ({elapsed:.1f}s)", flush=True)

        usage = meta.get("usage") if isinstance(meta.get("usage"), dict) else {}
        _accumulate_usage(usage)
        merged_by_id[tid] = {
            "task_id": tid,
            "suite": suite,
            "prompt": prompt,
            "response": resp,
            "passed": passed,
            "collapsed": collapsed,
            "elapsed_s": round(elapsed, 3),
            "usage": usage,
            "finish_reason": meta.get("finish_reason"),
            "think_enabled": enable_thinking,
            "error": error,
        }
        if save_responses:
            _write_json_atomic(save_responses, list(merged_by_id.values()))
        return passed

    # 1. Coding (20)
    coding_passed = 0
    for t in coding_tasks:
        if run_one("coding", t.task_id, t.prompt, lambda r, task=t: _eval_coding_task(task, r)):
            coding_passed += 1

    # 2. Math & Reasoning (15)
    math_passed = 0
    think_clean = 0
    for t in math_tasks:
        def _eval_math(resp: str, task: MathTask = t) -> bool:
            nonlocal think_clean
            if _check_think_closure(resp):
                think_clean += 1
            return _extract_math_answer(resp) == task.expected

        if run_one("math", t.task_id, t.prompt, _eval_math):
            math_passed += 1

    # 3. Strict JSON (10)
    json_passed = 0
    for t in json_tasks:
        if run_one("json", t.task_id, t.prompt, lambda r, task=t: _eval_json_task(task, r)):
            json_passed += 1

    # 4. Italian (5)
    italian_passed = 0
    for t in italian_tasks:
        if run_one("italian", t.task_id, t.prompt, lambda r, task=t: _eval_italian_task(task, r)):
            italian_passed += 1

    # 5. Long-context NIAH (2)
    niah_passed = 0
    for t in niah_tasks:
        if run_one("niah", t.task_id, t.prompt, lambda r, task=t: _eval_niah_task(task, r)):
            niah_passed += 1

    total_passed = coding_passed + math_passed + json_passed + italian_passed + niah_passed

    if save_responses:
        _write_json_atomic(save_responses, list(merged_by_id.values()))

    scores = {
        "coding": coding_passed / len(coding_tasks) if coding_tasks else 0.0,
        "math": math_passed / len(math_tasks) if math_tasks else 0.0,
        "think_closure": think_clean / len(math_tasks) if math_tasks else 0.0,
        "json": json_passed / len(json_tasks) if json_tasks else 0.0,
        "italian": italian_passed / len(italian_tasks) if italian_tasks else 0.0,
        "niah": niah_passed / len(niah_tasks) if niah_tasks else 0.0,
        "overall": total_passed / total_tasks if total_tasks else 0.0,
    }

    failures: list[str] = []
    if coding_tasks and scores["coding"] < 0.80:
        failures.append(f"coding_gate: {coding_passed}/{len(coding_tasks)} ({scores['coding']:.1%}) < 80%")
    if math_tasks and scores["math"] < 0.80:
        failures.append(f"math_gate: {math_passed}/{len(math_tasks)} ({scores['math']:.1%}) < 80%")
    if math_tasks and scores["think_closure"] < 0.90:
        failures.append(f"think_closure_gate: {think_clean}/{len(math_tasks)} ({scores['think_closure']:.1%}) < 90%")
    if json_tasks and scores["json"] < 1.00:
        failures.append(f"json_gate: {json_passed}/{len(json_tasks)} ({scores['json']:.1%}) < 100%")
    if italian_tasks and scores["italian"] < 0.80:
        failures.append(f"italian_gate: {italian_passed}/{len(italian_tasks)} ({scores['italian']:.1%}) < 80%")
    if niah_tasks and scores["niah"] < 1.00:
        failures.append(f"niah_gate: {niah_passed}/{len(niah_tasks)} ({scores['niah']:.1%}) < 100%")
    if collapses:
        failures.append(f"collapse_gate: {len(collapses)} collapses detected")

    baseline_diff: dict[str, float] | None = None
    if baseline_json:
        with open(baseline_json, "r", encoding="utf-8") as f:
            base = json.load(f)
        base_scores = base.get("scores", {})
        baseline_diff = {}
        for key in ("coding", "math", "overall"):
            if key in base_scores:
                drop_pp = (float(base_scores[key]) - scores[key]) * 100.0
                baseline_diff[f"{key}_drop_pp"] = drop_pp
                if drop_pp > 5.0:
                    failures.append(f"baseline_regression_{key}: -{drop_pp:.2f}pp > 5.0pp")

    return {
        "passed": len(failures) == 0,
        "backend": backend,
        "think_mode": think_mode,
        "counts": {
            "coding": f"{coding_passed}/{len(coding_tasks)}",
            "math": f"{math_passed}/{len(math_tasks)}",
            "think_closure": f"{think_clean}/{len(math_tasks)}",
            "json": f"{json_passed}/{len(json_tasks)}",
            "italian": f"{italian_passed}/{len(italian_tasks)}",
            "niah": f"{niah_passed}/{len(niah_tasks)}",
            "total": f"{total_passed}/{total_tasks}",
            "collapses": len(collapses),
        },
        "scores": scores,
        "collapses": collapses,
        "baseline_diff": baseline_diff,
        "failures": failures,
        "usage": total_usage,
        "elapsed_s": round(time.monotonic() - run_t0, 3),
    }


def _print_level2_table(report: dict[str, Any]) -> None:
    counts = report["counts"]
    scores = report["scores"]
    print(f"=== Ergo Compact Lab QA Level 2 ({report['backend']}) ===")
    print(f"{'Suite':<16} {'Count':<10} {'Score':<10} {'Gate':<10}")
    print("-" * 48)
    rows = [
        ("Coding (Py+C)", counts["coding"], f"{scores['coding']:.1%}", ">=80%"),
        ("Math", counts["math"], f"{scores['math']:.1%}", ">=80%"),
        ("Think closure", counts["think_closure"], f"{scores['think_closure']:.1%}", ">=90%"),
        ("Strict JSON", counts["json"], f"{scores['json']:.1%}", "100%"),
        ("Italian", counts["italian"], f"{scores['italian']:.1%}", ">=80%"),
        ("NIAH (>512tok)", counts["niah"], f"{scores['niah']:.1%}", "100%"),
        ("Collapses", str(counts["collapses"]), "-", "0"),
        ("OVERALL", counts["total"], f"{scores['overall']:.1%}", "PASS" if report["passed"] else "FAIL"),
    ]
    for name, cnt, sc, gate in rows:
        print(f"{name:<16} {cnt:<10} {sc:<10} {gate:<10}")
    if report["failures"]:
        print("\nFailures:")
        for fail in report["failures"]:
            print(f"  - {fail}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Ergo Compact Lab QA Suite")
    parser.add_argument("--level", type=int, choices=(1, 2), required=True)
    # Level 1 args
    parser.add_argument("--orig-npz", help="Path to original activations .npz (key: h)")
    parser.add_argument("--comp-npz", help="Path to compressed activations .npz (key: h)")
    parser.add_argument("--layer-type", choices=("non_routed", "moe"), default="non_routed")
    # Level 2 args
    parser.add_argument("--backend", choices=("ds4", "ds4-server", "openrouter", "mock"), default="mock")
    parser.add_argument("--mock-mode", choices=("pass", "degraded", "loop"), default="pass")
    parser.add_argument("--ds4-bin", default="")
    parser.add_argument("--ds4-url", default="http://127.0.0.1:8080")
    parser.add_argument("--timeout", type=int, default=300)
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--non-think-max-tokens", type=int, default=None)
    parser.add_argument("--save-responses", default=None)
    parser.add_argument("--resume", action="store_true", help="Resume from existing --save-responses file")
    parser.add_argument("--tasks", default=None, help="Comma-separated suite names or task IDs")
    parser.add_argument("--think-mode", choices=("default", "none", "math-only"), default="default")
    parser.add_argument("--model", default="")
    parser.add_argument("--extra-args", default="")
    parser.add_argument("--baseline-json", default=None)
    parser.add_argument("--output", default=None)

    args = parser.parse_args(argv)

    if args.level == 1:
        if not args.orig_npz or not args.comp_npz:
            parser.error("--orig-npz and --comp-npz are required for --level 1")
        orig_d = np.load(args.orig_npz)
        comp_d = np.load(args.comp_npz)
        report = evaluate_layer_outputs(
            h_orig=orig_d["h"],
            h_comp=comp_d["h"],
            layer_type=args.layer_type,
            router_logits_orig=orig_d["router_logits"] if "router_logits" in orig_d else None,
            router_logits_comp=comp_d["router_logits"] if "router_logits" in comp_d else None,
            intermediate_orig=orig_d["intermediate"] if "intermediate" in orig_d else None,
            intermediate_comp=comp_d["intermediate"] if "intermediate" in comp_d else None,
            h_holdout_orig=orig_d["h_holdout"] if "h_holdout" in orig_d else None,
            h_holdout_comp=comp_d["h_holdout"] if "h_holdout" in comp_d else None,
        )
        print(json.dumps(report, indent=2))
    else:
        task_filter = [s.strip() for s in args.tasks.split(",") if s.strip()] if args.tasks else None
        report = run_level2_eval(
            backend=args.backend,
            mock_mode=args.mock_mode,
            ds4_bin=args.ds4_bin,
            model=args.model,
            extra_args=args.extra_args,
            baseline_json=args.baseline_json,
            ds4_url=args.ds4_url,
            timeout=args.timeout,
            max_tokens=args.max_tokens,
            save_responses=args.save_responses,
            resume=args.resume,
            task_filter=task_filter,
            think_mode=args.think_mode,
            non_think_max_tokens=args.non_think_max_tokens,
        )
        _print_level2_table(report)

    if args.output:
        os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)

    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
