#!/usr/bin/env python3
"""Resumable paired head-to-head standard public benchmark harness.

Supports:
  1. --prepare-dataset <path> : Download & cache 364 deterministic tasks
     (164 HumanEval + 100 GSM8K + 100 MMLU-Pro) to a single JSON file.
  2. --run ...                  : Evaluate an OpenAI-compatible endpoint
     (local ds4-server or OpenRouter) with per-task atomic checkpoints.
  3. --compare <A.json> <B.json> [--out-md <table.md>] : Paired head-to-head
     comparison with Wilson 95% CI, exact McNemar p-value, and wins/losses.
"""

from __future__ import annotations

import argparse
import io
import json
import math
import os
import random
import re
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

DEFAULT_OPENROUTER_MODEL = "amazon/ergo-1.0"
DEFAULT_API_KEY_FILE = "/root/.config/openrouter_key"
DEFAULT_SEED = 42
WILSON_Z = 1.959963984540054
SUITES_ORDER = ("humaneval", "gsm8k", "mmlu_pro")

HF_DATASETS_SERVER = "https://datasets-server.huggingface.co"


# ---------------------------------------------------------------------------
# Atomic JSON I/O
# ---------------------------------------------------------------------------


def write_json_atomic(path: str | Path, data: Any) -> None:
    """Atomically write JSON data to path using a temp file and os.replace."""
    abs_path = Path(path).resolve()
    abs_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(
        prefix=".tmp_", suffix=".json", dir=str(abs_path.parent)
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        os.replace(tmp_path, abs_path)
    except BaseException:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)
        raise


# ---------------------------------------------------------------------------
# Dataset Downloading & Deterministic Sampling
# ---------------------------------------------------------------------------


def _http_get_bytes(url: str, timeout_s: int = 60, max_attempts: int = 4) -> bytes:
    """GET URL bytes with exponential backoff on transient failures."""
    last_err: Exception | None = None
    for attempt in range(max_attempts):
        req = urllib.request.Request(
            url,
            headers={"User-Agent": "ergo-std-bench/1.0"},
            method="GET",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                return resp.read()
        except urllib.error.HTTPError as exc:
            last_err = RuntimeError(f"HTTP {exc.code} for {url}: {exc.reason}")
            if exc.code == 429 or 500 <= exc.code < 600:
                if attempt < max_attempts - 1:
                    time.sleep((2**attempt) + random.uniform(0.1, 0.5))
                    continue
            raise last_err from None
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last_err = RuntimeError(f"GET failed for {url}: {exc}")
            if attempt < max_attempts - 1:
                time.sleep((2**attempt) + random.uniform(0.1, 0.5))
                continue
            raise last_err from None
    raise last_err or RuntimeError(f"GET failed for {url}")


def _fetch_hf_split_rows(
    dataset: str, config: str, split: str
) -> list[dict[str, Any]]:
    """Fetch all rows of a Hugging Face dataset split via Parquet or /rows."""
    try:
        import pyarrow.parquet as pq  # type: ignore

        meta_url = (
            f"{HF_DATASETS_SERVER}/parquet?"
            + urllib.parse.urlencode({"dataset": dataset})
        )
        meta = json.loads(_http_get_bytes(meta_url).decode("utf-8"))
        parquet_urls = [
            f["url"]
            for f in meta.get("parquet_files", [])
            if f.get("config") == config and f.get("split") == split
        ]
        if parquet_urls:
            rows: list[dict[str, Any]] = []
            for p_url in parquet_urls:
                raw_bytes = _http_get_bytes(p_url, timeout_s=120)
                table = pq.read_table(io.BytesIO(raw_bytes))
                rows.extend(table.to_pylist())
            return rows
    except ImportError:
        pass

    # Fallback: paginated /rows REST API (100 rows per request)
    rows = []
    offset = 0
    total: int | None = None
    while total is None or offset < total:
        url = (
            f"{HF_DATASETS_SERVER}/rows?"
            + urllib.parse.urlencode(
                {
                    "dataset": dataset,
                    "config": config,
                    "split": split,
                    "offset": offset,
                    "length": 100,
                }
            )
        )
        data = json.loads(_http_get_bytes(url).decode("utf-8"))
        if total is None:
            total = int(data["num_rows_total"])
        batch = [item["row"] for item in data.get("rows", [])]
        if not batch:
            break
        rows.extend(batch)
        offset += len(batch)
    return rows


def format_humaneval_prompt(raw_prompt: str) -> str:
    """Format HumanEval prompt asking for a complete Python function block."""
    return (
        "Complete the following Python function. Output the complete Python "
        "function (including its signature, docstring if any, and any imports "
        "from the prompt) inside a ```python code block.\n\n"
        f"```python\n{raw_prompt.rstrip()}\n```"
    )


def format_gsm8k_prompt(question: str) -> str:
    """Format GSM8K prompt asking for step-by-step reasoning ending with ####."""
    return (
        "Solve the following math problem step by step. Show your reasoning, "
        "and on the final line output ONLY `#### <number>` where `<number>` "
        "is the final numeric answer.\n\n"
        f"{question.strip()}"
    )


def format_mmlu_pro_prompt(question: str, options: list[str]) -> str:
    """Format MMLU-Pro 10-option (A-J) prompt ending with Answer: (X)."""
    opt_lines = [
        f"({chr(ord('A') + idx)}) {opt}" for idx, opt in enumerate(options)
    ]
    opts_block = "\n".join(opt_lines)
    return (
        "Answer the following multiple-choice question. Reason step by step "
        "if needed, and end your final response with `Answer: (X)` where X "
        "is the single capital letter of the correct option.\n\n"
        f"Question: {question.strip()}\n\n"
        f"Options:\n{opts_block}"
    )


def _extract_gsm8k_ground_truth(answer_text: str) -> str:
    """Extract ground-truth numeric answer after #### in GSM8K."""
    if "####" in answer_text:
        return answer_text.split("####")[-1].strip()
    return answer_text.strip()


def _stratified_sample_mmlu_pro(
    rows: list[dict[str, Any]], n_total: int = 100, seed: int = DEFAULT_SEED
) -> list[dict[str, Any]]:
    """Deterministically sample n_total rows stratified across all categories."""
    by_cat: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        cat = str(row.get("category") or "unknown")
        by_cat[cat].append(row)

    categories = sorted(by_cat.keys())
    if not categories:
        raise ValueError("MMLU-Pro dataset has no categories")
    if len(rows) < n_total:
        raise ValueError(f"MMLU-Pro has only {len(rows)} rows, need {n_total}")

    # Proportional allocation with at least 1 per category (largest remainder)
    total_avail = len(rows)
    counts: dict[str, int] = {cat: 1 for cat in categories}
    remaining = n_total - len(categories)
    if remaining < 0:
        raise ValueError(
            f"More categories ({len(categories)}) than target sample ({n_total})"
        )

    raw_shares = {
        cat: remaining * (len(by_cat[cat]) / total_avail) for cat in categories
    }
    for cat in categories:
        add = min(int(math.floor(raw_shares[cat])), len(by_cat[cat]) - counts[cat])
        counts[cat] += add

    leftover = n_total - sum(counts.values())
    if leftover > 0:
        remainders = sorted(
            categories,
            key=lambda c: (raw_shares[c] - math.floor(raw_shares[c]), c),
            reverse=True,
        )
        for cat in remainders:
            if leftover == 0:
                break
            if counts[cat] < len(by_cat[cat]):
                counts[cat] += 1
                leftover -= 1

    rng = random.Random(seed)
    sampled: list[dict[str, Any]] = []
    for cat in categories:
        cat_rows = sorted(by_cat[cat], key=lambda r: int(r.get("question_id", 0)))
        chosen_idx = sorted(rng.sample(range(len(cat_rows)), counts[cat]))
        for idx in chosen_idx:
            sampled.append(cat_rows[idx])

    return sampled


def build_standard_dataset(seed: int = DEFAULT_SEED) -> dict[str, Any]:
    """Download and assemble the 364-task standard public benchmark dataset."""
    he_rows = _fetch_hf_split_rows(
        "openai/openai_humaneval", "openai_humaneval", "test"
    )
    gsm_rows = _fetch_hf_split_rows("openai/gsm8k", "main", "test")
    mmlu_rows = _fetch_hf_split_rows("TIGER-Lab/MMLU-Pro", "default", "test")

    if len(he_rows) != 164:
        raise RuntimeError(f"Expected 164 HumanEval rows, got {len(he_rows)}")

    rng_gsm = random.Random(seed)
    gsm_indices = sorted(rng_gsm.sample(range(len(gsm_rows)), 100))
    gsm_sampled = [(idx, gsm_rows[idx]) for idx in gsm_indices]

    mmlu_sampled = _stratified_sample_mmlu_pro(mmlu_rows, n_total=100, seed=seed)

    tasks: list[dict[str, Any]] = []

    for row in he_rows:
        tid = str(row["task_id"])
        raw_prompt = str(row["prompt"])
        tasks.append(
            {
                "uid": f"humaneval:{tid}",
                "suite": "humaneval",
                "source_id": tid,
                "prompt": format_humaneval_prompt(raw_prompt),
                "meta": {
                    "raw_prompt": raw_prompt,
                    "test": str(row["test"]),
                    "entry_point": str(row["entry_point"]),
                    "canonical_solution": str(row.get("canonical_solution", "")),
                },
            }
        )

    for orig_idx, row in gsm_sampled:
        sid = f"gsm8k_test_{orig_idx}"
        gt_num = _extract_gsm8k_ground_truth(str(row["answer"]))
        tasks.append(
            {
                "uid": f"gsm8k:{sid}",
                "suite": "gsm8k",
                "source_id": sid,
                "prompt": format_gsm8k_prompt(str(row["question"])),
                "meta": {
                    "question": str(row["question"]),
                    "raw_answer": str(row["answer"]),
                    "ground_truth": gt_num,
                },
            }
        )

    for row in mmlu_sampled:
        qid = str(row["question_id"])
        options = [str(o) for o in row["options"]]
        tasks.append(
            {
                "uid": f"mmlu_pro:{qid}",
                "suite": "mmlu_pro",
                "source_id": qid,
                "prompt": format_mmlu_pro_prompt(str(row["question"]), options),
                "meta": {
                    "question": str(row["question"]),
                    "options": options,
                    "answer": str(row["answer"]).strip().upper(),
                    "answer_index": int(row["answer_index"]),
                    "category": str(row.get("category", "unknown")),
                },
            }
        )

    return {
        "schema_version": 1,
        "seed": seed,
        "counts": {
            "humaneval": len(he_rows),
            "gsm8k": len(gsm_sampled),
            "mmlu_pro": len(mmlu_sampled),
            "total": len(tasks),
        },
        "tasks": tasks,
    }


# ---------------------------------------------------------------------------
# Response Parsing & Thinking Extraction
# ---------------------------------------------------------------------------


def extract_final_text(content: str, reasoning: str = "") -> str:
    """Extract final answer text outside <think>...</think> blocks.

    - Removes all complete <think>...</think> blocks.
    - If an unmatched </think> remains, takes text after the last </think>.
    - If an unclosed <think> remains (truncated inside thinking), strips from
      <think> onward so reasoning never leaks into final-answer grading.
    - Note: `reasoning` field is kept separate; if `content` is empty, final
      text is empty.
    """
    _ = reasoning  # Kept in signature for symmetry; grading uses content only.
    text = content or ""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE)
    if "</think>" in text.lower():
        parts = re.split(r"</think>", text, flags=re.IGNORECASE)
        text = parts[-1]
    if "<think>" in text.lower():
        parts = re.split(r"<think>", text, flags=re.IGNORECASE)
        text = parts[0]
    return text.strip()


def parse_chat_message(data: dict[str, Any]) -> tuple[str, str, dict[str, Any]]:
    """Parse OpenAI-compatible chat completion JSON (OpenRouter & ds4-server).

    Returns (content, reasoning, meta).
    """
    choice = data["choices"][0]
    msg = choice["message"]
    content = msg.get("content") or ""
    reasoning = msg.get("reasoning") or msg.get("reasoning_content") or ""
    meta = {
        "finish_reason": choice.get("finish_reason"),
        "usage": data.get("usage") if isinstance(data.get("usage"), dict) else {},
    }
    return str(content), str(reasoning), meta


# ---------------------------------------------------------------------------
# Graders: HumanEval, GSM8K, MMLU-Pro
# ---------------------------------------------------------------------------


def _extract_python_code(final_text: str, entry_point: str) -> str:
    """Extract Python code from final_text, preferring blocks with entry_point."""
    py_blocks = re.findall(
        r"```(?:python|py)\s*\n(.*?)```", final_text, flags=re.DOTALL | re.IGNORECASE
    )
    if py_blocks:
        for blk in reversed(py_blocks):
            if re.search(rf"^\s*def\s+{re.escape(entry_point)}\s*\(", blk, re.MULTILINE):
                return blk.strip("\n")
        return py_blocks[-1].strip("\n")

    any_blocks = re.findall(r"```\s*\n?(.*?)```", final_text, flags=re.DOTALL)
    if any_blocks:
        for blk in reversed(any_blocks):
            if re.search(rf"^\s*def\s+{re.escape(entry_point)}\s*\(", blk, re.MULTILINE):
                return blk.strip("\n")
        return any_blocks[-1].strip("\n")

    return final_text.strip("\n")


def assemble_humaneval_program(
    raw_prompt: str, completion_code: str, test_code: str, entry_point: str
) -> str:
    """Assemble full executable HumanEval test script.

    Supports both:
      - full-function completion (completion defines `def <entry_point>`)
      - body-only completion (indented or unindented body appended to raw_prompt)
    """
    has_def = bool(
        re.search(
            rf"^\s*def\s+{re.escape(entry_point)}\s*\(",
            completion_code,
            flags=re.MULTILINE,
        )
    )
    if has_def:
        body_part = completion_code
    else:
        lines = completion_code.splitlines()
        non_empty = [ln for ln in lines if ln.strip()]
        if non_empty and not non_empty[0].startswith((" ", "\t")):
            body_part = "\n".join(
                ("    " + ln if ln.strip() else "") for ln in lines
            )
        else:
            body_part = completion_code

    return (
        f"{raw_prompt.rstrip()}\n"
        f"{body_part.rstrip()}\n\n"
        f"{test_code.rstrip()}\n\n"
        f"check({entry_point})\n"
    )


def grade_humaneval(
    raw_prompt: str,
    test_code: str,
    entry_point: str,
    content: str,
    reasoning: str = "",
    timeout_s: int = 5,
) -> dict[str, Any]:
    """Grade one HumanEval task in an isolated python3 subprocess (pass@1)."""
    final_text = extract_final_text(content, reasoning)
    if not final_text and content and "<think>" not in content.lower():
        final_text = content.strip()
    code = _extract_python_code(final_text, entry_point)
    if not code.strip():
        return {"passed": False, "extracted": "", "reason": "empty_code"}

    program = assemble_humaneval_program(raw_prompt, code, test_code, entry_point)
    fd, tmp_path = tempfile.mkstemp(prefix="he_eval_", suffix=".py")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(program)
        proc = subprocess.run(
            [sys.executable, tmp_path],
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
        if proc.returncode == 0:
            return {"passed": True, "extracted": code, "reason": "ok"}
        err = (proc.stderr or proc.stdout or "").strip().splitlines()
        last_line = err[-1][:240] if err else f"returncode={proc.returncode}"
        return {"passed": False, "extracted": code, "reason": last_line}
    except subprocess.TimeoutExpired:
        return {"passed": False, "extracted": code, "reason": f"timeout_{timeout_s}s"}
    finally:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)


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


def normalize_number_str(raw: str) -> Decimal | None:
    """Normalize a numeric string (commas, $, %, trailing .0) into a Decimal."""
    s = raw.strip()
    s = s.replace(",", "").replace("$", "").replace("€", "").replace("£", "")
    s = s.rstrip(".% \t\n")
    # Handle simple LaTeX \\text{...} or spaces
    m = re.search(r"[-+]?\d+(?:\.\d+)?", s)
    if not m:
        return None
    try:
        return Decimal(m.group(0)).normalize()
    except InvalidOperation:
        return None


def extract_gsm8k_answer(final_text: str) -> str:
    """Extract final numeric answer from GSM8K response outside <think>."""
    # 1. Standard #### <number>
    hash_matches = re.findall(r"####\s*([^\n]+)", final_text)
    if hash_matches:
        cand = hash_matches[-1].strip()
        num_m = re.findall(r"[-+]?\$?\d[\d,]*(?:\.\d+)?", cand)
        if num_m:
            return num_m[-1]
        return cand

    # 2. Fallback: \boxed{...}
    boxed = _extract_boxed_contents(final_text)
    if boxed:
        cand = boxed[-1].strip()
        if "=" in cand:
            cand = cand.split("=")[-1].strip()
        num_m = re.findall(r"[-+]?\$?\d[\d,]*(?:\.\d+)?", cand)
        if num_m:
            return num_m[-1]

    # 3. Fallback: last number in final non-empty sentence/line
    lines = [ln.strip() for ln in final_text.splitlines() if ln.strip()]
    if lines:
        last_line = lines[-1]
        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", last_line) if s.strip()]
        target = sentences[-1] if sentences else last_line
        num_m = re.findall(r"[-+]?\$?\d[\d,]*(?:\.\d+)?", target)
        if num_m:
            return num_m[-1]

    all_nums = re.findall(r"[-+]?\$?\d[\d,]*(?:\.\d+)?", final_text)
    return all_nums[-1] if all_nums else ""


def grade_gsm8k(
    ground_truth: str, content: str, reasoning: str = ""
) -> dict[str, Any]:
    """Grade one GSM8K task by exact normalized numeric equality."""
    final_text = extract_final_text(content, reasoning)
    extracted = extract_gsm8k_answer(final_text)
    pred_dec = normalize_number_str(extracted)
    gt_dec = normalize_number_str(ground_truth)
    passed = pred_dec is not None and gt_dec is not None and pred_dec == gt_dec
    return {
        "passed": passed,
        "extracted": extracted,
        "ground_truth": ground_truth,
    }


def extract_mmlu_pro_answer(final_text: str) -> str:
    """Extract chosen letter A-J strictly from final_text outside <think>."""
    if not final_text:
        return ""

    # 1. Explicit Answer: (X) or Answer: X
    ans_matches = re.findall(
        r"(?:final\s+)?answer\s*[:=]\s*\(?([A-J])\)?",
        final_text,
        flags=re.IGNORECASE,
    )
    if ans_matches:
        return ans_matches[-1].upper()

    # 2. \boxed{X} or \boxed{(X)}
    boxed = _extract_boxed_contents(final_text)
    if boxed:
        m = re.search(r"\(?([A-J])\)?", boxed[-1], flags=re.IGNORECASE)
        if m:
            return m.group(1).upper()

    # 3. "the answer is (X)" / "correct option is X"
    phrase_matches = re.findall(
        r"(?:the\s+(?:correct\s+)?answer\s+is|correct\s+option\s+is)\s*[:\-]?\s*\(?([A-J])\)?",
        final_text,
        flags=re.IGNORECASE,
    )
    if phrase_matches:
        return phrase_matches[-1].upper()

    # 4. Bare letter on final non-empty line, e.g. "(C)" or "C."
    lines = [ln.strip() for ln in final_text.splitlines() if ln.strip()]
    if lines:
        m = re.fullmatch(r"\(?([A-J])\)?\.?", lines[-1])
        if m:
            return m.group(1).upper()

    return ""


def grade_mmlu_pro(
    ground_truth: str, content: str, reasoning: str = ""
) -> dict[str, Any]:
    """Grade one MMLU-Pro task by exact letter match (A-J)."""
    final_text = extract_final_text(content, reasoning)
    extracted = extract_mmlu_pro_answer(final_text)
    gt = ground_truth.strip().upper()
    return {
        "passed": bool(extracted) and extracted == gt,
        "extracted": extracted,
        "ground_truth": gt,
    }


def grade_task(
    task: dict[str, Any], content: str, reasoning: str = ""
) -> dict[str, Any]:
    """Dispatch grading by task suite."""
    suite = task["suite"]
    meta = task["meta"]
    if suite == "humaneval":
        return grade_humaneval(
            raw_prompt=meta["raw_prompt"],
            test_code=meta["test"],
            entry_point=meta["entry_point"],
            content=content,
            reasoning=reasoning,
        )
    if suite == "gsm8k":
        return grade_gsm8k(
            ground_truth=meta["ground_truth"],
            content=content,
            reasoning=reasoning,
        )
    if suite == "mmlu_pro":
        return grade_mmlu_pro(
            ground_truth=meta["answer"],
            content=content,
            reasoning=reasoning,
        )
    raise ValueError(f"Unknown suite: {suite}")


# ---------------------------------------------------------------------------
# OpenAI-Compatible Endpoint Client (OpenRouter & ds4-server)
# ---------------------------------------------------------------------------


def normalize_chat_url(base_url: str) -> str:
    """Normalize a base URL to a full /v1/chat/completions endpoint URL."""
    u = base_url.rstrip("/")
    if u.endswith("/chat/completions"):
        return u
    if u.endswith("/v1"):
        return f"{u}/chat/completions"
    return f"{u}/v1/chat/completions"


def load_api_key(api_key_file: str | None, no_auth: bool) -> str | None:
    """Load API key from OPENROUTER_API_KEY or api_key_file unless no_auth."""
    if no_auth:
        return None
    env_key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if env_key:
        return env_key
    if api_key_file:
        p = Path(api_key_file)
        if p.is_file():
            key = p.read_text(encoding="utf-8").strip()
            if key:
                return key
    raise RuntimeError(
        f"API key not found in OPENROUTER_API_KEY or {api_key_file}; pass --no-auth for local servers"
    )


def call_chat_completion(
    endpoint_url: str,
    model: str,
    prompt: str,
    max_tokens: int = 2048,
    api_key: str | None = None,
    timeout_s: int = 180,
    max_attempts: int = 5,
) -> dict[str, Any]:
    """Call OpenAI-compatible chat completions with backoff retry on 429/5xx."""
    payload = json.dumps(
        {
            "model": model,
            "temperature": 0.0,
            "max_tokens": max_tokens,
            "messages": [{"role": "user", "content": prompt}],
        }
    ).encode("utf-8")

    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    last_err: Exception | None = None
    for attempt in range(max_attempts):
        req = urllib.request.Request(
            endpoint_url, data=payload, headers=headers, method="POST"
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            if "choices" not in data or not data["choices"]:
                err_msg = data.get("error", {}).get("message", "missing choices")
                raise RuntimeError(f"API error: {err_msg}")
            return data
        except urllib.error.HTTPError as exc:
            status = exc.code
            try:
                body = exc.read().decode("utf-8", errors="replace")[:300]
            except Exception:
                body = ""
            last_err = RuntimeError(f"HTTP {status} {exc.reason}: {body}")
            if status == 429 or 500 <= status < 600:
                if attempt < max_attempts - 1:
                    time.sleep((2**attempt) + random.uniform(0.1, 0.8))
                    continue
            raise last_err from None
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError) as exc:
            last_err = RuntimeError(f"Transient error ({type(exc).__name__}): {exc}")
            if attempt < max_attempts - 1:
                time.sleep((2**attempt) + random.uniform(0.1, 0.8))
                continue
            raise last_err from None
    raise last_err or RuntimeError("Request failed after retries")


# ---------------------------------------------------------------------------
# Resumable Benchmark Runner
# ---------------------------------------------------------------------------


def _summarize_results(results: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Compute per-suite and overall pass counts from results dict."""
    summary: dict[str, Any] = {}
    total_n = 0
    total_pass = 0
    for suite in SUITES_ORDER:
        items = [r for r in results.values() if r.get("suite") == suite]
        if not items:
            continue
        passed = sum(1 for r in items if r.get("passed"))
        n = len(items)
        summary[suite] = {
            "passed": passed,
            "total": n,
            "pass_rate": round(passed / n, 6) if n else 0.0,
        }
        total_n += n
        total_pass += passed
    summary["overall"] = {
        "passed": total_pass,
        "total": total_n,
        "pass_rate": round(total_pass / total_n, 6) if total_n else 0.0,
    }
    return summary


def run_benchmark(
    dataset_path: str,
    output_path: str,
    base_url: str,
    model: str,
    concurrency: int = 4,
    max_tokens: int = 2048,
    api_key_file: str | None = DEFAULT_API_KEY_FILE,
    no_auth: bool = False,
    suites: tuple[str, ...] = SUITES_ORDER,
    timeout_s: int = 180,
) -> dict[str, Any]:
    """Run benchmark tasks with per-task atomic checkpointing (resumable)."""
    dataset = json.loads(Path(dataset_path).read_text(encoding="utf-8"))
    all_tasks: list[dict[str, Any]] = [
        t for t in dataset["tasks"] if t["suite"] in suites
    ]

    endpoint_url = normalize_chat_url(base_url)
    api_key = load_api_key(api_key_file, no_auth)

    out_file = Path(output_path)
    results: dict[str, dict[str, Any]] = {}
    if out_file.is_file():
        existing = json.loads(out_file.read_text(encoding="utf-8"))
        for uid, rec in existing.get("results", {}).items():
            # Keep completed non-error records; retry any prior API errors
            if not rec.get("error"):
                results[uid] = rec

    pending = [t for t in all_tasks if t["uid"] not in results]
    lock = threading.Lock()

    def _build_report() -> dict[str, Any]:
        return {
            "schema_version": 1,
            "model": model,
            "endpoint": endpoint_url,
            "max_tokens": max_tokens,
            "suites": list(suites),
            "summary": _summarize_results(results),
            "results": results,
        }

    # Write initial state if file doesn't exist yet
    if not out_file.is_file():
        write_json_atomic(out_file, _build_report())

    print(
        f"[run] model={model} endpoint={endpoint_url} total={len(all_tasks)} "
        f"cached={len(all_tasks) - len(pending)} pending={len(pending)} "
        f"concurrency={concurrency}",
        flush=True,
    )

    def _run_one(task: dict[str, Any]) -> dict[str, Any]:
        t0 = time.monotonic()
        try:
            resp = call_chat_completion(
                endpoint_url=endpoint_url,
                model=model,
                prompt=task["prompt"],
                max_tokens=max_tokens,
                api_key=api_key,
                timeout_s=timeout_s,
            )
            elapsed = round(time.monotonic() - t0, 3)
            content, reasoning, meta = parse_chat_message(resp)
            grade = grade_task(task, content=content, reasoning=reasoning)
            return {
                "uid": task["uid"],
                "suite": task["suite"],
                "source_id": task["source_id"],
                "passed": bool(grade["passed"]),
                "grade": grade,
                "content": content,
                "reasoning": reasoning,
                "finish_reason": meta.get("finish_reason"),
                "usage": meta.get("usage", {}),
                "elapsed_s": elapsed,
                "error": None,
            }
        except Exception as exc:
            elapsed = round(time.monotonic() - t0, 3)
            return {
                "uid": task["uid"],
                "suite": task["suite"],
                "source_id": task["source_id"],
                "passed": False,
                "grade": {"passed": False, "reason": "api_error"},
                "content": "",
                "reasoning": "",
                "finish_reason": None,
                "usage": {},
                "elapsed_s": elapsed,
                "error": str(exc),
            }

    completed_now = 0
    if pending:
        with ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool:
            futs = {pool.submit(_run_one, t): t for t in pending}
            for fut in as_completed(futs):
                rec = fut.result()
                with lock:
                    results[rec["uid"]] = rec
                    report = _build_report()
                    write_json_atomic(out_file, report)
                    completed_now += 1
                    status = "PASS" if rec["passed"] else ("ERR" if rec["error"] else "FAIL")
                    print(
                        f"[{completed_now}/{len(pending)}] {rec['uid']} -> {status} "
                        f"({rec['elapsed_s']}s)",
                        flush=True,
                    )

    final_report = _build_report()
    write_json_atomic(out_file, final_report)
    return final_report


# ---------------------------------------------------------------------------
# Paired Head-to-Head Comparison (--compare)
# ---------------------------------------------------------------------------


def wilson_ci(k: int, n: int, z: float = WILSON_Z) -> tuple[float, float]:
    """Compute Wilson score 95% confidence interval for proportion k/n."""
    if n <= 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def exact_mcnemar_p(n10: int, n01: int) -> float:
    """Compute exact two-sided McNemar p-value from discordant pairs."""
    m = n10 + n01
    if m == 0:
        return 1.0
    k = min(n10, n01)
    tail = sum(math.comb(m, i) for i in range(0, k + 1)) / (2**m)
    return min(1.0, 2.0 * tail)


def compare_reports(
    compact_path: str, bf16_path: str, out_md_path: str | None = None
) -> str:
    """Compare two benchmark result JSONs head-to-head on paired tasks."""
    comp_data = json.loads(Path(compact_path).read_text(encoding="utf-8"))
    bf16_data = json.loads(Path(bf16_path).read_text(encoding="utf-8"))

    comp_res: dict[str, dict[str, Any]] = comp_data.get("results", {})
    bf16_res: dict[str, dict[str, Any]] = bf16_data.get("results", {})

    paired_uids = sorted(set(comp_res.keys()) & set(bf16_res.keys()))
    if not paired_uids:
        raise ValueError("No overlapping task UIDs between the two result files")

    comp_label = comp_data.get("model") or Path(compact_path).stem
    bf16_label = bf16_data.get("model") or Path(bf16_path).stem

    lines: list[str] = [
        f"# Paired Head-to-Head Benchmark Comparison",
        "",
        f"- **Compact / Model A**: `{comp_label}` (`{compact_path}`)",
        f"- **BF16 / Model B**: `{bf16_label}` (`{bf16_path}`)",
        f"- **Total Paired Tasks**: {len(paired_uids)}",
        "",
        "| Suite | N | Compact | Compact 95% CI | BF16 | BF16 95% CI | Delta (pp) | Agreement | Wins (C+/B-) | Losses (C-/B+) | Both Pass | Both Fail | McNemar p |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    groups: list[tuple[str, list[str]]] = []
    for suite in SUITES_ORDER:
        suids = [u for u in paired_uids if comp_res[u].get("suite") == suite]
        if suids:
            groups.append((suite, suids))
    groups.append(("overall", paired_uids))

    for name, uids in groups:
        n = len(uids)
        n11 = n10 = n01 = n00 = 0
        for u in uids:
            c_ok = bool(comp_res[u].get("passed"))
            b_ok = bool(bf16_res[u].get("passed"))
            if c_ok and b_ok:
                n11 += 1
            elif c_ok and not b_ok:
                n10 += 1
            elif not c_ok and b_ok:
                n01 += 1
            else:
                n00 += 1

        c_pass = n11 + n10
        b_pass = n11 + n01
        c_rate = 100.0 * c_pass / n
        b_rate = 100.0 * b_pass / n
        delta_pp = c_rate - b_rate
        agree_pct = 100.0 * (n11 + n00) / n
        c_lo, c_hi = wilson_ci(c_pass, n)
        b_lo, b_hi = wilson_ci(b_pass, n)
        p_val = exact_mcnemar_p(n10, n01)

        lines.append(
            f"| {name} | {n} | "
            f"{c_rate:.1f}% ({c_pass}/{n}) | [{c_lo*100:.1f}%, {c_hi*100:.1f}%] | "
            f"{b_rate:.1f}% ({b_pass}/{n}) | [{b_lo*100:.1f}%, {b_hi*100:.1f}%] | "
            f"{delta_pp:+.1f} | {agree_pct:.1f}% | "
            f"{n10} | {n01} | {n11} | {n00} | {p_val:.4g} |"
        )

    md = "\n".join(lines) + "\n"
    if out_md_path:
        out_p = Path(out_md_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(md, encoding="utf-8")
    return md


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Standard public benchmark harness (HumanEval, GSM8K, MMLU-Pro)."
    )
    parser.add_argument(
        "--prepare-dataset",
        metavar="PATH",
        help="Download and cache the 364-task deterministic dataset JSON.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help=f"Random seed for GSM8K & MMLU-Pro sampling (default: {DEFAULT_SEED}).",
    )
    parser.add_argument(
        "--run",
        action="store_true",
        help="Run benchmark evaluation against an OpenAI-compatible endpoint.",
    )
    parser.add_argument("--dataset", help="Path to cached dataset JSON.")
    parser.add_argument("--output", help="Path to checkpointed output JSON.")
    parser.add_argument(
        "--url",
        default="https://openrouter.ai/api/v1",
        help="Base URL of OpenAI-compatible server (default: https://openrouter.ai/api/v1).",
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_OPENROUTER_MODEL,
        help=f"Model ID (default: {DEFAULT_OPENROUTER_MODEL}).",
    )
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--timeout", type=int, default=180)
    parser.add_argument(
        "--api-key-file",
        default=DEFAULT_API_KEY_FILE,
        help=f"Path to API key file (default: {DEFAULT_API_KEY_FILE}).",
    )
    parser.add_argument(
        "--no-auth",
        action="store_true",
        help="Disable Authorization header (for local servers like http://127.0.0.1:8000).",
    )
    parser.add_argument(
        "--suites",
        default=",".join(SUITES_ORDER),
        help="Comma-separated suites to run (humaneval,gsm8k,mmlu_pro).",
    )
    parser.add_argument(
        "--compare",
        nargs=2,
        metavar=("COMPACT_JSON", "BF16_JSON"),
        help="Compare two result JSONs head-to-head on paired tasks.",
    )
    parser.add_argument(
        "--out-md",
        help="Optional output Markdown path for --compare.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.prepare_dataset:
        ds = build_standard_dataset(seed=args.seed)
        write_json_atomic(args.prepare_dataset, ds)
        print(
            f"Prepared {ds['counts']['total']} tasks -> {args.prepare_dataset} "
            f"(humaneval={ds['counts']['humaneval']}, "
            f"gsm8k={ds['counts']['gsm8k']}, "
            f"mmlu_pro={ds['counts']['mmlu_pro']})"
        )
        return 0

    if args.run:
        if not args.dataset or not args.output:
            parser.error("--run requires --dataset and --output")
        suites = tuple(
            s.strip() for s in args.suites.split(",") if s.strip()
        )
        invalid = [s for s in suites if s not in SUITES_ORDER]
        if invalid:
            parser.error(f"Unknown suites: {invalid}")
        report = run_benchmark(
            dataset_path=args.dataset,
            output_path=args.output,
            base_url=args.url,
            model=args.model,
            concurrency=args.concurrency,
            max_tokens=args.max_tokens,
            api_key_file=args.api_key_file,
            no_auth=args.no_auth,
            suites=suites,
            timeout_s=args.timeout,
        )
        print(json.dumps(report["summary"], indent=2))
        return 0

    if args.compare:
        md = compare_reports(
            compact_path=args.compare[0],
            bf16_path=args.compare[1],
            out_md_path=args.out_md,
        )
        print(md, end="")
        return 0

    parser.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
