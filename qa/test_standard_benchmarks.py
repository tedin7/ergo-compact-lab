#!/usr/bin/env python3
"""Unit tests for qa/run_standard_benchmarks.py."""

from __future__ import annotations

import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

_QA_DIR = Path(__file__).resolve().parent
if str(_QA_DIR) not in sys.path:
    sys.path.insert(0, str(_QA_DIR))

import run_standard_benchmarks as sb  # noqa: E402


# ---------------------------------------------------------------------------
# Thinking & Message Parsing
# ---------------------------------------------------------------------------


def test_extract_final_text_strips_think_and_unclosed_think() -> None:
    assert sb.extract_final_text("<think>internal</think>\nAnswer: (C)") == "Answer: (C)"
    assert sb.extract_final_text("reasoning</think>#### 42") == "#### 42"
    # Unclosed <think> must never leak reasoning into final answer
    assert sb.extract_final_text("<think>Answer: (A) maybe...") == ""
    assert sb.extract_final_text("Plain response") == "Plain response"


def test_parse_chat_message_openrouter_and_ds4() -> None:
    or_payload = {
        "choices": [
            {
                "message": {"content": "Answer: (B)", "reasoning": "step 1"},
                "finish_reason": "stop",
            }
        ],
        "usage": {"total_tokens": 10},
    }
    c, r, meta = sb.parse_chat_message(or_payload)
    assert c == "Answer: (B)"
    assert r == "step 1"
    assert meta["finish_reason"] == "stop"

    ds4_payload = {
        "choices": [
            {
                "message": {"content": "#### 7", "reasoning_content": "3+4=7"},
                "finish_reason": "stop",
            }
        ],
    }
    c2, r2, _ = sb.parse_chat_message(ds4_payload)
    assert c2 == "#### 7"
    assert r2 == "3+4=7"


# ---------------------------------------------------------------------------
# HumanEval Grader
# ---------------------------------------------------------------------------


_SAMPLE_HE_PROMPT = (
    "from typing import List\n\n"
    "def add_one(xs: List[int]) -> List[int]:\n"
    '    """Add 1 to each element."""\n'
)
_SAMPLE_HE_TEST = (
    "def check(candidate):\n"
    "    assert candidate([1, 2]) == [2, 3]\n"
    "    assert candidate([]) == []\n"
)


def test_grade_humaneval_full_function_and_body_only() -> None:
    full_resp = (
        "<think>def add_one(xs): return xs</think>\n"
        "```python\n"
        "from typing import List\n"
        "def add_one(xs: List[int]) -> List[int]:\n"
        "    return [x + 1 for x in xs]\n"
        "```"
    )
    res_full = sb.grade_humaneval(
        _SAMPLE_HE_PROMPT, _SAMPLE_HE_TEST, "add_one", full_resp
    )
    assert res_full["passed"] is True

    body_unindented = "```python\nreturn [x + 1 for x in xs]\n```"
    res_body = sb.grade_humaneval(
        _SAMPLE_HE_PROMPT, _SAMPLE_HE_TEST, "add_one", body_unindented
    )
    assert res_body["passed"] is True

    body_indented = "```python\n    return [x + 1 for x in xs]\n```"
    res_ind = sb.grade_humaneval(
        _SAMPLE_HE_PROMPT, _SAMPLE_HE_TEST, "add_one", body_indented
    )
    assert res_ind["passed"] is True


def test_grade_humaneval_wrong_and_timeout() -> None:
    wrong = "```python\ndef add_one(xs):\n    return xs\n```"
    res_wrong = sb.grade_humaneval(
        _SAMPLE_HE_PROMPT, _SAMPLE_HE_TEST, "add_one", wrong
    )
    assert res_wrong["passed"] is False

    inf_loop = "```python\ndef add_one(xs):\n    while True: pass\n```"
    res_to = sb.grade_humaneval(
        _SAMPLE_HE_PROMPT, _SAMPLE_HE_TEST, "add_one", inf_loop, timeout_s=1
    )
    assert res_to["passed"] is False
    assert "timeout" in res_to["reason"]


# ---------------------------------------------------------------------------
# GSM8K Grader
# ---------------------------------------------------------------------------


def test_grade_gsm8k_normalization_and_fallbacks() -> None:
    assert sb.grade_gsm8k("1,234", "Work...\n#### $1,234.00")["passed"] is True
    assert sb.grade_gsm8k("42", "So the answer is \\boxed{42}.")["passed"] is True
    assert sb.grade_gsm8k("15", "Therefore we get 15 apples.")["passed"] is True
    # Wrong answer outside <think> even if right number was inside <think>
    assert (
        sb.grade_gsm8k("42", "<think>maybe 42</think>\n#### 99")["passed"]
        is False
    )
    # Unclosed <think> fails
    assert sb.grade_gsm8k("42", "<think>#### 42")["passed"] is False


# ---------------------------------------------------------------------------
# MMLU-Pro Grader
# ---------------------------------------------------------------------------


def test_grade_mmlu_pro_strict_outside_think() -> None:
    assert sb.grade_mmlu_pro("G", "<think>Maybe A</think>\nAnswer: (G)")["passed"] is True
    assert sb.grade_mmlu_pro("J", "Final: \\boxed{j}")["passed"] is True
    assert sb.grade_mmlu_pro("B", "Thus, the answer is (B).")["passed"] is True
    assert sb.grade_mmlu_pro("D", "(D)")["passed"] is True
    # Must NOT extract from unclosed <think>
    assert sb.grade_mmlu_pro("A", "<think>Answer: (A)")["passed"] is False


# ---------------------------------------------------------------------------
# Stratified Sampling
# ---------------------------------------------------------------------------


def test_stratified_sample_mmlu_pro_deterministic_all_categories() -> None:
    rows = []
    cats = ["math", "physics", "law", "history", "biology"]
    qid = 0
    for c_idx, cat in enumerate(cats):
        for _ in range(20 + c_idx * 10):
            rows.append({"question_id": qid, "category": cat})
            qid += 1

    s1 = sb._stratified_sample_mmlu_pro(rows, n_total=25, seed=42)
    s2 = sb._stratified_sample_mmlu_pro(rows, n_total=25, seed=42)
    assert len(s1) == 25
    assert [r["question_id"] for r in s1] == [r["question_id"] for r in s2]
    assert {r["category"] for r in s1} == set(cats)


# ---------------------------------------------------------------------------
# Resumable Runner & Compare
# ---------------------------------------------------------------------------


def test_resumable_runner_and_compare(tmp_path: Path) -> None:
    ds_path = tmp_path / "ds.json"
    ds = {
        "schema_version": 1,
        "seed": 42,
        "counts": {"humaneval": 1, "gsm8k": 1, "mmlu_pro": 1, "total": 3},
        "tasks": [
            {
                "uid": "humaneval:HE/0",
                "suite": "humaneval",
                "source_id": "HE/0",
                "prompt": "p_he",
                "meta": {
                    "raw_prompt": _SAMPLE_HE_PROMPT,
                    "test": _SAMPLE_HE_TEST,
                    "entry_point": "add_one",
                },
            },
            {
                "uid": "gsm8k:gsm_0",
                "suite": "gsm8k",
                "source_id": "gsm_0",
                "prompt": "p_gsm",
                "meta": {"ground_truth": "42"},
            },
            {
                "uid": "mmlu_pro:mp_0",
                "suite": "mmlu_pro",
                "source_id": "mp_0",
                "prompt": "p_mp",
                "meta": {"answer": "C"},
            },
        ],
    }
    ds_path.write_text(json.dumps(ds), encoding="utf-8")

    call_counts = {"p_he": 0, "p_gsm": 0, "p_mp": 0}
    fail_gsm_once = {"flag": True}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            return

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            prompt = body["messages"][0]["content"]
            call_counts[prompt] += 1
            if prompt == "p_gsm" and fail_gsm_once["flag"]:
                fail_gsm_once["flag"] = False
                self.send_response(400)
                self.end_headers()
                self.wfile.write(b'{"error":"bad"}')
                return

            if prompt == "p_he":
                content = "```python\ndef add_one(xs):\n    return [x + 1 for x in xs]\n```"
            elif prompt == "p_gsm":
                content = "#### 42"
            else:
                content = "Answer: (C)"

            resp = {
                "choices": [{"message": {"content": content}, "finish_reason": "stop"}],
                "usage": {"total_tokens": 5},
            }
            raw = json.dumps(resp).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        out_a = tmp_path / "compact.json"
        # Run 1: gsm8k fails with 400 (not retried), others pass
        r1 = sb.run_benchmark(
            dataset_path=str(ds_path),
            output_path=str(out_a),
            base_url=f"http://127.0.0.1:{port}",
            model="ergo-compact",
            concurrency=1,
            no_auth=True,
        )
        assert r1["summary"]["overall"]["passed"] == 2
        assert r1["results"]["gsm8k:gsm_0"]["error"] is not None

        # Run 2 (resume): skips p_he and p_mp, retries p_gsm and succeeds
        r2 = sb.run_benchmark(
            dataset_path=str(ds_path),
            output_path=str(out_a),
            base_url=f"http://127.0.0.1:{port}",
            model="ergo-compact",
            concurrency=1,
            no_auth=True,
        )
        assert r2["summary"]["overall"]["passed"] == 3
        assert call_counts["p_he"] == 1
        assert call_counts["p_mp"] == 1
        assert call_counts["p_gsm"] == 2
    finally:
        server.shutdown()
        server.server_close()

    # Compare against a second synthetic report
    out_b = tmp_path / "bf16.json"
    bf16_report = {
        "model": "amazon/ergo-1.0",
        "results": {
            "humaneval:HE/0": {"uid": "humaneval:HE/0", "suite": "humaneval", "passed": True},
            "gsm8k:gsm_0": {"uid": "gsm8k:gsm_0", "suite": "gsm8k", "passed": False},
            "mmlu_pro:mp_0": {"uid": "mmlu_pro:mp_0", "suite": "mmlu_pro", "passed": True},
        },
    }
    out_b.write_text(json.dumps(bf16_report), encoding="utf-8")

    md_path = tmp_path / "compare.md"
    md = sb.compare_reports(str(out_a), str(out_b), str(md_path))
    assert md_path.is_file()
    assert "| overall | 3 | 100.0% (3/3)" in md
    assert "66.7% (2/3)" in md
    assert "| +33.3 | 66.7% | 1 | 0 | 2 | 0 |" in md
