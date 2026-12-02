#!/usr/bin/env python3
"""Run Level-2 QA baseline against OpenRouter (default: amazon/ergo-1.0)."""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# Ensure /tmp/ergo-compact-lab is importable regardless of cwd
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from qa.eval_suite import (  # noqa: E402
    _build_coding_tasks,
    _build_italian_tasks,
    _build_json_tasks,
    _build_math_tasks,
    _build_niah_tasks,
    _check_think_closure,
    _eval_coding_task,
    _eval_italian_task,
    _eval_json_task,
    _eval_niah_task,
    _extract_math_answer,
    _print_level2_table,
    detect_collapse,
)

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
DEFAULT_KEY_FILE = Path("/root/.config/openrouter_key")
DEFAULT_OUTPUT = "/tmp/ergo-compact-lab/qa/openrouter_baseline.json"


def _load_api_key() -> str:
    """Load OpenRouter API key from env or fallback file without ever logging it."""
    key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if key:
        return key
    if DEFAULT_KEY_FILE.is_file():
        key = DEFAULT_KEY_FILE.read_text(encoding="utf-8").strip()
        if key:
            return key
    raise RuntimeError(
        "OpenRouter API key not found in OPENROUTER_API_KEY or /root/.config/openrouter_key"
    )


def _reconstruct_response(message: dict[str, Any]) -> str:
    """Reconstruct faithful response text from OpenRouter message fields."""
    content = message.get("content")
    reasoning = message.get("reasoning") or message.get("reasoning_content") or ""
    if reasoning and content:
        if "<think>" not in content:
            return f"<think>{reasoning}</think>\n{content}"
        return content
    if reasoning and not content:
        # Honestly marks unclosed <think> when truncated inside reasoning
        return f"<think>{reasoning}"
    return content or ""


def _call_openrouter_with_retry(
    prompt: str,
    api_key: str,
    model: str = "amazon/ergo-1.0",
    max_tokens: int = 4096,
    max_attempts: int = 5,
    timeout_s: int = 180,
) -> dict[str, Any]:
    """Call OpenRouter chat completions with exponential backoff retry."""
    payload = json.dumps(
        {
            "model": model,
            "temperature": 0,
            "max_tokens": max_tokens,
            "messages": [{"role": "user", "content": prompt}],
        }
    ).encode("utf-8")

    last_err: Exception | None = None
    for attempt in range(max_attempts):
        req = urllib.request.Request(
            OPENROUTER_URL,
            data=payload,
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            if "choices" not in data or not data["choices"]:
                err_msg = data.get("error", {}).get("message", "missing choices in response")
                raise RuntimeError(f"OpenRouter API error: {err_msg}")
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
                    delay = (2**attempt) + random.uniform(0.1, 0.8)
                    time.sleep(delay)
                    continue
            raise last_err from None
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError) as exc:
            last_err = RuntimeError(f"Transient request error ({type(exc).__name__}): {exc}")
            if attempt < max_attempts - 1:
                delay = (2**attempt) + random.uniform(0.1, 0.8)
                time.sleep(delay)
                continue
            raise last_err from None

    raise last_err or RuntimeError("OpenRouter request failed after retries")


@dataclass(frozen=True)
class _TaskItem:
    index: int
    task_id: str
    category: str
    prompt: str
    task_obj: Any


def _collect_tasks() -> list[_TaskItem]:
    items: list[_TaskItem] = []
    idx = 0
    for t in _build_coding_tasks():
        items.append(_TaskItem(idx, t.task_id, "coding", t.prompt, t))
        idx += 1
    for t in _build_math_tasks():
        items.append(_TaskItem(idx, t.task_id, "math", t.prompt, t))
        idx += 1
    for t in _build_json_tasks():
        items.append(_TaskItem(idx, t.task_id, "json", t.prompt, t))
        idx += 1
    for t in _build_italian_tasks():
        items.append(_TaskItem(idx, t.task_id, "italian", t.prompt, t))
        idx += 1
    for t in _build_niah_tasks():
        items.append(_TaskItem(idx, t.task_id, "niah", t.prompt, t))
        idx += 1
    return items


def _evaluate_task(item: _TaskItem, resp: str) -> tuple[bool, bool, str | None]:
    """Return (passed, think_clean, failure_detail)."""
    think_clean = _check_think_closure(resp)
    cat = item.category
    t = item.task_obj

    if cat == "coding":
        passed = _eval_coding_task(t, resp)
        detail = None if passed else f"coding_{t.lang}_test_failed"
        return passed, think_clean, detail
    if cat == "math":
        extracted = _extract_math_answer(resp)
        passed = extracted == t.expected
        detail = None if passed else f"expected={t.expected!r}, got={extracted!r}"
        return passed, think_clean, detail
    if cat == "json":
        passed = _eval_json_task(t, resp)
        detail = None if passed else "json_parse_or_schema_failed"
        return passed, think_clean, detail
    if cat == "italian":
        passed = _eval_italian_task(t, resp)
        detail = None if passed else "italian_length_markers_or_keywords_failed"
        return passed, think_clean, detail
    if cat == "niah":
        passed = _eval_niah_task(t, resp)
        detail = None if passed else f"missing_needle={t.needle!r}"
        return passed, think_clean, detail
    raise ValueError(f"Unknown category: {cat!r}")


def _run_one(
    item: _TaskItem,
    api_key: str,
    model: str,
    max_tokens: int,
) -> dict[str, Any]:
    t0 = time.monotonic()
    resp_text = ""
    finish_reason: str | None = None
    usage: dict[str, int] = {}
    error: str | None = None

    try:
        data = _call_openrouter_with_retry(
            prompt=item.prompt,
            api_key=api_key,
            model=model,
            max_tokens=max_tokens,
        )
        choice = data["choices"][0]
        finish_reason = choice.get("finish_reason")
        message = choice.get("message") or {}
        resp_text = _reconstruct_response(message)
        raw_usage = data.get("usage") or {}
        for k in ("prompt_tokens", "completion_tokens", "total_tokens"):
            if isinstance(raw_usage.get(k), int):
                usage[k] = raw_usage[k]
        comp_details = raw_usage.get("completion_tokens_details") or {}
        if isinstance(comp_details.get("reasoning_tokens"), int):
            usage["reasoning_tokens"] = comp_details["reasoning_tokens"]
    except Exception as exc:
        error = str(exc)

    latency_s = round(time.monotonic() - t0, 3)

    if error is not None:
        return {
            "index": item.index,
            "task_id": item.task_id,
            "category": item.category,
            "passed": False,
            "think_clean": False,
            "collapsed": True,
            "collapse_reasons": ["request_error"],
            "finish_reason": finish_reason,
            "latency_s": latency_s,
            "error": error,
            "preview": "",
            "usage": usage,
        }

    collapse_info = detect_collapse(resp_text)
    passed, think_clean, fail_detail = _evaluate_task(item, resp_text)
    preview = resp_text.replace("\n", "\\n")[:240]

    return {
        "index": item.index,
        "task_id": item.task_id,
        "category": item.category,
        "passed": passed,
        "think_clean": think_clean,
        "collapsed": collapse_info["collapsed"],
        "collapse_reasons": collapse_info["reasons"],
        "finish_reason": finish_reason,
        "latency_s": latency_s,
        "error": fail_detail,
        "preview": preview,
        "usage": usage,
    }


def run_baseline(
    model: str = "amazon/ergo-1.0",
    max_tokens: int = 4096,
    workers: int = 6,
    limit: int | None = None,
) -> dict[str, Any]:
    api_key = _load_api_key()
    all_items = _collect_tasks()
    if limit is not None:
        all_items = all_items[:limit]

    t_start = time.monotonic()
    results_by_idx: dict[int, dict[str, Any]] = {}

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futures = {
            pool.submit(_run_one, item, api_key, model, max_tokens): item
            for item in all_items
        }
        for fut in as_completed(futures):
            res = fut.result()
            results_by_idx[res["index"]] = res

    elapsed_s = round(time.monotonic() - t_start, 2)
    ordered = [results_by_idx[i] for i in sorted(results_by_idx)]

    # Aggregate counts & scores matching eval_suite.py
    cat_totals: dict[str, int] = {c: 0 for c in ("coding", "math", "json", "italian", "niah")}
    cat_passed: dict[str, int] = {c: 0 for c in ("coding", "math", "json", "italian", "niah")}
    math_think_clean = 0
    collapses: list[dict[str, Any]] = []
    usage_totals = {
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "total_tokens": 0,
        "reasoning_tokens": 0,
    }

    per_task: list[dict[str, Any]] = []
    for r in ordered:
        cat = r["category"]
        cat_totals[cat] += 1
        if r["passed"]:
            cat_passed[cat] += 1
        if cat == "math" and r["think_clean"]:
            math_think_clean += 1
        if r["collapsed"]:
            collapses.append({"task_id": r["task_id"], "reasons": r["collapse_reasons"]})
        for k in usage_totals:
            usage_totals[k] += r["usage"].get(k, 0)

        per_task.append(
            {
                "task_id": r["task_id"],
                "category": r["category"],
                "passed": r["passed"],
                "think_clean": r["think_clean"],
                "collapsed": r["collapsed"],
                "collapse_reasons": r["collapse_reasons"],
                "finish_reason": r["finish_reason"],
                "latency_s": r["latency_s"],
                "error": r["error"],
                "preview": r["preview"],
            }
        )

    def _safe_ratio(num: int, den: int) -> float:
        return (num / den) if den > 0 else 0.0

    total_tasks = len(ordered)
    total_passed = sum(cat_passed.values())

    scores = {
        "coding": _safe_ratio(cat_passed["coding"], cat_totals["coding"]),
        "math": _safe_ratio(cat_passed["math"], cat_totals["math"]),
        "think_closure": _safe_ratio(math_think_clean, cat_totals["math"]),
        "json": _safe_ratio(cat_passed["json"], cat_totals["json"]),
        "italian": _safe_ratio(cat_passed["italian"], cat_totals["italian"]),
        "niah": _safe_ratio(cat_passed["niah"], cat_totals["niah"]),
        "overall": _safe_ratio(total_passed, total_tasks),
    }

    failures: list[str] = []
    if cat_totals["coding"] and scores["coding"] < 0.80:
        failures.append(
            f"coding_gate: {cat_passed['coding']}/{cat_totals['coding']} ({scores['coding']:.1%}) < 80%"
        )
    if cat_totals["math"] and scores["math"] < 0.80:
        failures.append(
            f"math_gate: {cat_passed['math']}/{cat_totals['math']} ({scores['math']:.1%}) < 80%"
        )
    if cat_totals["math"] and scores["think_closure"] < 0.90:
        failures.append(
            f"think_closure_gate: {math_think_clean}/{cat_totals['math']} ({scores['think_closure']:.1%}) < 90%"
        )
    if cat_totals["json"] and scores["json"] < 1.00:
        failures.append(
            f"json_gate: {cat_passed['json']}/{cat_totals['json']} ({scores['json']:.1%}) < 100%"
        )
    if cat_totals["italian"] and scores["italian"] < 0.80:
        failures.append(
            f"italian_gate: {cat_passed['italian']}/{cat_totals['italian']} ({scores['italian']:.1%}) < 80%"
        )
    if cat_totals["niah"] and scores["niah"] < 1.00:
        failures.append(
            f"niah_gate: {cat_passed['niah']}/{cat_totals['niah']} ({scores['niah']:.1%}) < 100%"
        )
    if collapses:
        failures.append(f"collapse_gate: {len(collapses)} collapses detected")

    return {
        "passed": len(failures) == 0,
        "backend": "openrouter",
        "model": model,
        "counts": {
            "coding": f"{cat_passed['coding']}/{cat_totals['coding']}",
            "math": f"{cat_passed['math']}/{cat_totals['math']}",
            "think_closure": f"{math_think_clean}/{cat_totals['math']}",
            "json": f"{cat_passed['json']}/{cat_totals['json']}",
            "italian": f"{cat_passed['italian']}/{cat_totals['italian']}",
            "niah": f"{cat_passed['niah']}/{cat_totals['niah']}",
            "total": f"{total_passed}/{total_tasks}",
            "collapses": len(collapses),
        },
        "scores": scores,
        "collapses": collapses,
        "failures": failures,
        "usage": usage_totals,
        "elapsed_s": elapsed_s,
        "per_task": per_task,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run Level-2 QA baseline via OpenRouter."
    )
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--model", default="amazon/ergo-1.0")
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--output", default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)

    report = run_baseline(
        model=args.model,
        max_tokens=args.max_tokens,
        workers=args.workers,
        limit=args.limit,
    )

    _print_level2_table(report)
    print(
        f"\nElapsed: {report['elapsed_s']}s | "
        f"Tokens: prompt={report['usage']['prompt_tokens']}, "
        f"completion={report['usage']['completion_tokens']}, "
        f"reasoning={report['usage']['reasoning_tokens']}, "
        f"total={report['usage']['total_tokens']}"
    )

    failing_tasks = [t for t in report["per_task"] if not t["passed"] or t["collapsed"]]
    if failing_tasks:
        print(f"\nFailing / Collapsed Tasks ({len(failing_tasks)}):")
        for t in failing_tasks:
            print(
                f"  - {t['task_id']} [{t['category']}] "
                f"passed={t['passed']} think_clean={t['think_clean']} "
                f"collapsed={t['collapsed']} collapse_reasons={t['collapse_reasons']} "
                f"finish={t['finish_reason']} error={t['error']} preview={t['preview']!r}"
            )

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"\nSaved report to {out_path}")

    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
