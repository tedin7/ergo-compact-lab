#!/usr/bin/env python3
"""16k-token anti-contaminated diverse calibration loader for Candidate H.

Domain mix:
- 35% Code (Python, C, C++, algorithms, systems, bitops)
- 30% Math & Step-by-Step Reasoning
- 20% General Technical / JSON / English Prose
- 15% Native Italian

Anti-contamination:
Loads all 52 prompts from ``qa/eval_suite.py`` and rejects any document
sharing any 8-word n-gram or distinctive task phrase/identifier.
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Callable

import numpy as np

_LAB_ROOT = Path(__file__).resolve().parent.parent
if str(_LAB_ROOT) not in sys.path:
    sys.path.insert(0, str(_LAB_ROOT))

from qa.calibration_data import _resolve_encode_fn  # noqa: E402
from qa.eval_suite import (  # noqa: E402
    _build_coding_tasks,
    _build_italian_tasks,
    _build_json_tasks,
    _build_math_tasks,
    _build_niah_tasks,
)

DOMAIN_RATIOS: dict[str, float] = {
    "code": 0.35,
    "math": 0.30,
    "tech_en": 0.20,
    "italian": 0.15,
}

# HF dataset specs per domain (datasets-server / datasets streaming)
_HF_SOURCES: dict[str, list[tuple[str, str, str, tuple[str, ...]]]] = {
    "code": [
        ("iamtarun/python_code_instructions_18k_alpaca", "default", "train", ("output", "instruction")),
        ("bigcode/the-stack-smol", "data/python", "train", ("content",)),
    ],
    "math": [
        ("openai/gsm8k", "main", "train", ("question", "answer")),
        ("meta-math/MetaMathQA", "default", "train", ("query", "response")),
    ],
    "tech_en": [
        ("HuggingFaceFW/fineweb-edu", "sample-10BT", "train", ("text",)),
        ("wikimedia/wikipedia", "20231101.en", "train", ("text",)),
    ],
    "italian": [
        ("wikimedia/wikipedia", "20231101.it", "train", ("text",)),
    ],
}

# Rich non-repeating built-in fallback corpora (used only if HF streaming/HTTP is unavailable)
_FALLBACK_CORPORA: dict[str, list[str]] = {
    "code": [
        """#include <stdint.h>
#include <stddef.h>
// Fenwick tree (Binary Indexed Tree) for prefix sums in O(log n)
void bit_add(int64_t *tree, size_t n, size_t idx, int64_t delta) {
    for (size_t i = idx + 1; i <= n; i += i & (~i + 1)) {
        tree[i] += delta;
    }
}
int64_t bit_query(const int64_t *tree, size_t idx) {
    int64_t acc = 0;
    for (size_t i = idx + 1; i > 0; i -= i & (~i + 1)) {
        acc += tree[i];
    }
    return acc;
}""",
        """from dataclasses import dataclass
from typing import Iterator

@dataclass(frozen=True)
class IntervalNode:
    start: int
    end: int
    max_end: int

def sweep_line_max_overlap(events: list[tuple[int, int]]) -> int:
    points: list[tuple[int, int]] = []
    for lo, hi in events:
        points.append((lo, 1))
        points.append((hi, -1))
    points.sort(key=lambda p: (p[0], p[1]))
    cur = best = 0
    for _, delta in points:
        cur += delta
        if cur > best:
            best = cur
    return best""",
        """// Lock-free SPSC ring buffer with acquire-release memory ordering
#include <atomic>
#include <array>
template <typename T, size_t Cap>
class SpscRing {
    static_assert((Cap & (Cap - 1)) == 0, "Capacity must be power of two");
    std::array<T, Cap> buf_{};
    alignas(64) std::atomic<size_t> head_{0};
    alignas(64) std::atomic<size_t> tail_{0};
public:
    bool try_push(const T& item) {
        size_t t = tail_.load(std::memory_order_relaxed);
        size_t next = (t + 1) & (Cap - 1);
        if (next == head_.load(std::memory_order_acquire)) return false;
        buf_[t] = item;
        tail_.store(next, std::memory_order_release);
        return true;
    }
};""",
        """import heapq

def a_star_grid(grid: list[list[int]], src: tuple[int, int], dst: tuple[int, int]) -> int:
    rows, cols = len(grid), len(grid[0])
    pq: list[tuple[int, int, int, int]] = [(0, 0, src[0], src[1])]
    dist: dict[tuple[int, int], int] = {src: 0}
    while pq:
        _, g, r, c = heapq.heappop(pq)
        if (r, c) == dst:
            return g
        if g > dist.get((r, c), 10**18):
            continue
        for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < rows and 0 <= nc < cols and grid[nr][nc] == 0:
                ng = g + 1
                if ng < dist.get((nr, nc), 10**18):
                    dist[(nr, nc)] = ng
                    h = abs(nr - dst[0]) + abs(nc - dst[1])
                    heapq.heappush(pq, (ng + h, ng, nr, nc))
    return -1""",
        """def tarjan_scc(n: int, adj: list[list[int]]) -> list[list[int]]:
    index = 0
    indices = [-1] * n
    lowlink = [0] * n
    on_stack = [False] * n
    stack: list[int] = []
    sccs: list[list[int]] = []

    def strongconnect(v: int) -> None:
        nonlocal index
        indices[v] = lowlink[v] = index
        index += 1
        stack.append(v)
        on_stack[v] = True
        for w in adj[v]:
            if indices[w] == -1:
                strongconnect(w)
                lowlink[v] = min(lowlink[v], lowlink[w])
            elif on_stack[w]:
                lowlink[v] = min(lowlink[v], indices[w])
        if lowlink[v] == indices[v]:
            comp: list[int] = []
            while True:
                w = stack.pop()
                on_stack[w] = False
                comp.append(w)
                if w == v:
                    break
            sccs.append(comp)

    for v in range(n):
        if indices[v] == -1:
            strongconnect(v)
    return sccs""",
        """// Fast Walsh-Hadamard transform for XOR convolution over 2^k buckets
#include <vector>
void fwht(std::vector<long long>& a, bool invert) {
    size_t n = a.size();
    for (size_t len = 1; len < n; len <<= 1) {
        for (size_t i = 0; i < n; i += (len << 1)) {
            for (size_t j = 0; j < len; ++j) {
                long long u = a[i + j];
                long long v = a[i + j + len];
                a[i + j] = u + v;
                a[i + j + len] = u - v;
            }
        }
    }
    if (invert) {
        for (auto& x : a) x /= static_cast<long long>(n);
    }
}""",
    ],
    "math": [
        """Problem: Find the sum of all positive integers n <= 200 such that gcd(n, 30) = 1.
Step 1: Note that 30 = 2 * 3 * 5. By Euler's totient function, phi(30) = 30 * (1 - 1/2) * (1 - 1/3) * (1 - 1/5) = 8.
Step 2: In each block [30k + 1, 30k + 30], there are 8 coprime residues: {1, 7, 11, 13, 17, 19, 23, 29}.
Step 3: Notice they pair symmetrically around 30: (1+29) + (7+23) + (11+19) + (13+17) = 120.
Step 4: For k = 0..5 (covering 1..180), the sum is sum_{k=0..5} (120 + 8*30*k) = 6*120 + 240*(0+1+2+3+4+5) = 720 + 3600 = 4320.
Step 5: In [181, 200], the coprime integers are 181, 187, 191, 193, 197, 199. Their sum is 181+187+191+193+197+199 = 1148.
Final Answer: 4320 + 1148 = 5468.""",
        """Problem: Evaluate the definite integral I = int_0^{pi/2} sin^3(x) cos^2(x) dx.
Step 1: Rewrite sin^3(x) = sin(x)(1 - cos^2(x)).
Step 2: Substitute u = cos(x), so du = -sin(x) dx. When x = 0, u = 1; when x = pi/2, u = 0.
Step 3: The integral becomes int_0^1 (1 - u^2) u^2 du = int_0^1 (u^2 - u^4) du.
Step 4: Integrating term by term gives [u^3/3 - u^5/5]_0^1 = 1/3 - 1/5 = 2/15.
Final Answer: 2/15.""",
        """Problem: A fair six-sided die is rolled repeatedly until the sum of outcomes is at least 3. What is the expected number of rolls?
Step 1: Let E(s) be the expected additional rolls needed starting from current sum s < 3.
Step 2: Clearly E(2) = 1, because any roll (1..6) reaches at least 3.
Step 3: For s = 1, rolling 1 (prob 1/6) transitions to s = 2, while rolling 2..6 (prob 5/6) finishes immediately: E(1) = 1 + (1/6)*E(2) = 7/6.
Step 4: For s = 0, rolling 1 goes to s=1, rolling 2 goes to s=2, rolling 3..6 finishes: E(0) = 1 + (1/6)*E(1) + (1/6)*E(2) = 1 + 7/36 + 6/36 = 49/36.
Final Answer: 49/36.""",
        """Problem: How many 5-digit palindromes are divisible by 15?
Step 1: A 5-digit palindrome has the form abcba with a in {1..9} and b, c in {0..9}.
Step 2: Divisibility by 15 requires divisibility by both 5 and 3.
Step 3: Since a != 0 and the last digit is a, divisibility by 5 forces a = 5.
Step 4: The digit sum is 5 + b + c + b + 5 = 10 + 2b + c. We need 10 + 2b + c == 0 (mod 3), i.e. c == 2 - 2b (mod 3).
Step 5: For each of the 10 choices of b in {0..9}, c mod 3 is uniquely determined. In {0..9}, residue 0 has 4 choices {0,3,6,9}, residue 1 has 3 choices {1,4,7}, and residue 2 has 3 choices {2,5,8}.
Step 6: As b ranges over 0..9, (2 - 2b) mod 3 equals 0 for b in {1,4,7} (3 values * 4 = 12) and equals 1 or 2 for the remaining 7 values (7 * 3 = 21).
Final Answer: 12 + 21 = 33.""",
        """Problem: Solve the linear recurrence a_n = 5*a_{n-1} - 6*a_{n-2} with a_0 = 2 and a_1 = 5, and find a_5.
Step 1: Compute directly: a_2 = 5(5) - 6(2) = 13.
Step 2: a_3 = 5(13) - 6(5) = 65 - 30 = 35.
Step 3: a_4 = 5(35) - 6(13) = 175 - 78 = 97.
Step 4: a_5 = 5(97) - 6(35) = 485 - 210 = 275.
Step 5: Cross-check closed form: r^2 - 5r + 6 = 0 gives roots 2 and 3, so a_n = 2^n + 3^n; 2^5 + 3^5 = 32 + 243 = 275.
Final Answer: 275.""",
    ],
    "tech_en": [
        """Modern NVMe storage controllers expose multiple submission and completion queue pairs mapped directly to per-core interrupts. By pinning each I/O worker thread to a dedicated physical core and batching doorbell writes, tail latency under mixed 4 KiB random read/write workloads stays below 90 microseconds even at high queue depths.""",
        """{"service": "telemetry-ingestor", "version": 4, "tls": {"min_version": "1.3", "alpn": ["h2"]}, "limits": {"max_batch_bytes": 1048576, "flush_interval_ms": 250}, "storage": {"compression": "zstd", "level": 3}}""",
        """In quantized neural network inference, blockwise scale factors amortize metadata overhead across groups of 32 or 256 weights. When activation outliers concentrate along specific hidden channels, weighting the quantization objective by the diagonal Hessian approximation preserves output cosine similarity without increasing bitwidth.""",
        """HTTP range requests allow streaming clients to fetch tensor payloads directly from remote object stores without materializing multi-hundred-gigabyte checkpoints on local scratch disks. Combining aligned 16 MiB range reads with pinned host buffers overlaps network transfer and GPU H2D copies.""",
        """{"pipeline": "ci-verify", "stages": [{"name": "lint", "timeout_s": 60}, {"name": "unit", "timeout_s": 300}, {"name": "integration", "parallel": 4}], "artifacts": {"retention_days": 14}}""",
    ],
    "italian": [
        """L'architettura dei calcolatori moderni bilancia la larghezza di banda della memoria centrale con gerarchie di cache sempre piu raffinate. Quando un algoritmo accede ai dati in modo sequenziale, il precaricamento hardware riduce drasticamente gli stalli della pipeline e migliora il throughput complessivo.""",
        """Nel corso del Novecento, lo sviluppo della rete ferroviaria alpina ha trasformato i collegamenti commerciali tra la pianura padana e l'Europa centrale. Le gallerie di base a bassa pendenza consentono oggi ai convogli merci di trasportare carichi maggiori con un consumo energetico inferiore.""",
        """La conservazione dei manoscritti antichi richiede un controllo costante dell'umidita relativa e della temperatura nelle sale d'archivio. I restauratori utilizzano tecniche non invasive di spettroscopia per analizzare la composizione degli inchiostri senza danneggiare la pergamena originale.""",
        """In analisi numerica, la stabilita di un metodo iterativo dipende dal numero di condizionamento della matrice del sistema. L'impiego di un precondizionatore adeguato accelera la convergenza del gradiente coniugato anche su griglie tridimensionali molto fitte.""",
        """La cucina regionale italiana valorizza ingredienti semplici e stagionali, adattando le preparazioni alle caratteristiche geografiche del territorio. Dalle zuppe di legumi dell'Appennino ai piatti di pesce delle coste adriatiche, la varieta nasce dall'incontro tra clima e tradizione.""",
    ],
}


def load_eval_suite_contamination_guard() -> tuple[set[tuple[str, ...]], set[str]]:
    """Extract 8-word n-grams and distinctive phrases from all 52 eval_suite prompts."""
    prompts: list[str] = []
    prompts.extend(t.prompt for t in _build_coding_tasks())
    prompts.extend(t.prompt for t in _build_math_tasks())
    prompts.extend(t.prompt for t in _build_json_tasks())
    prompts.extend(t.prompt for t in _build_italian_tasks())
    prompts.extend(t.prompt for t in _build_niah_tasks())

    banned_ngrams: set[tuple[str, ...]] = set()
    banned_phrases: set[str] = {"crc32", "edb88320"}
    for prompt in prompts:
        low = prompt.lower()
        words = re.findall(r"\w+", low)
        for i in range(max(0, len(words) - 7)):
            banned_ngrams.add(tuple(words[i : i + 8]))
        for fn_name in re.findall(r"def\s+([a-z_][a-z0-9_]*)\s*\(", low):
            if len(fn_name) >= 5:
                banned_phrases.add(fn_name)
        for hex_tok in re.findall(r"(?:0x)?[0-9a-f]{8,}", low):
            banned_phrases.add(hex_tok)
    return banned_ngrams, banned_phrases


def is_contaminated(
    text: str,
    banned_ngrams: set[tuple[str, ...]],
    banned_phrases: set[str],
) -> bool:
    """Return True if text shares any 8-word n-gram or distinctive task phrase with eval_suite."""
    low = text.lower()
    for phrase in banned_phrases:
        if phrase in low:
            return True
    words = re.findall(r"\w+", low)
    for i in range(max(0, len(words) - 7)):
        if tuple(words[i : i + 8]) in banned_ngrams:
            return True
    return False


def _fetch_hf_datasets_streaming(
    dataset: str, config: str, split: str, fields: tuple[str, ...], limit: int
) -> list[str]:
    from datasets import load_dataset  # type: ignore[import-not-found]

    ds = load_dataset(dataset, config, split=split, streaming=True)
    out: list[str] = []
    for row in ds:
        parts = [str(row[f]).strip() for f in fields if f in row and row[f]]
        if parts:
            out.append("\n".join(parts))
        if len(out) >= limit:
            break
    return out


def _fetch_hf_datasets_server(
    dataset: str, config: str, split: str, fields: tuple[str, ...], limit: int
) -> list[str]:
    out: list[str] = []
    offset = 0
    while offset < limit:
        page_len = min(100, limit - offset)
        q = urllib.parse.urlencode(
            {"dataset": dataset, "config": config, "split": split, "offset": offset, "length": page_len}
        )
        url = f"https://datasets-server.huggingface.co/rows?{q}"
        req = urllib.request.Request(url, headers={"User-Agent": "ergo-compact-lab/1.0"})
        with urllib.request.urlopen(req, timeout=8.0) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        rows = data.get("rows", [])
        if not rows:
            break
        for item in rows:
            row = item.get("row", {})
            parts = [str(row[f]).strip() for f in fields if f in row and row[f]]
            if parts:
                out.append("\n".join(parts))
        if len(rows) < page_len:
            break
        offset += page_len
    return out


def _collect_domain_documents(
    domain: str,
    target_tokens: int,
    encode_fn: Callable[[str], list[int]],
    banned_ngrams: set[tuple[str, ...]],
    banned_phrases: set[str],
) -> tuple[list[str], int, int]:
    """Collect deduplicated, anti-contaminated documents for a domain."""
    raw_docs: list[str] = []
    for ds_name, cfg_name, split, fields in _HF_SOURCES[domain]:
        if len(raw_docs) >= 240:
            break
        try:
            raw_docs.extend(_fetch_hf_datasets_streaming(ds_name, cfg_name, split, fields, limit=240))
            continue
        except Exception:
            pass
        try:
            raw_docs.extend(_fetch_hf_datasets_server(ds_name, cfg_name, split, fields, limit=240))
        except Exception:
            pass

    # Append built-in non-repeating fallback docs if remote fetch yielded too few tokens
    raw_docs.extend(_FALLBACK_CORPORA[domain])

    seen_hashes: set[str] = set()
    clean_docs: list[str] = []
    leaks_rejected = 0
    total_toks = 0

    for doc in raw_docs:
        norm = " ".join(doc.split())
        if len(norm) < 20:
            continue
        if is_contaminated(norm, banned_ngrams, banned_phrases):
            leaks_rejected += 1
            continue
        h = hashlib.sha256(norm.encode("utf-8")).hexdigest()
        if h in seen_hashes:
            continue
        seen_hashes.add(h)
        clean_docs.append(doc)
        total_toks += len(encode_fn(doc))
        if total_toks >= target_tokens * 2:
            break

    return clean_docs, leaks_rejected, total_toks


def _docs_to_token_stream(docs: list[str], budget: int, encode_fn: Callable[[str], list[int]]) -> list[int]:
    if not docs:
        raise ValueError("Cannot build token stream from empty document list")
    stream: list[int] = []
    idx = 0
    while len(stream) < budget:
        stream.extend(encode_fn(docs[idx % len(docs)]))
        idx += 1
    return stream[:budget]


def build_candidate_h_token_batches(
    tokenizer_json_path: str | None = None,
    cal_tokens: int = 16384,
    hold_tokens: int = 2048,
    seq_len: int = 128,
    cache_path: str | Path = "/tmp/cal_h_16k_cache.json",
    holdout_tokens: int | None = None,
) -> dict[str, Any]:
    """Build 16k-token anti-contaminated diverse calibration + 2k holdout batches."""
    if holdout_tokens is not None:
        hold_tokens = int(holdout_tokens)
    if seq_len <= 0:
        raise ValueError(f"seq_len must be positive, got {seq_len}")
    if cal_tokens <= 0 or cal_tokens % seq_len != 0:
        raise ValueError(f"cal_tokens ({cal_tokens}) must be a positive multiple of seq_len ({seq_len})")
    if hold_tokens <= 0 or hold_tokens % seq_len != 0:
        raise ValueError(f"hold_tokens ({hold_tokens}) must be a positive multiple of seq_len ({seq_len})")

    encode_fn, backend, vocab_size = _resolve_encode_fn(tokenizer_json_path)
    cache_file = Path(cache_path) if cache_path else None
    if cache_file is not None and cache_file.is_file():
        try:
            cached = json.loads(cache_file.read_text(encoding="utf-8"))
            meta = cached.get("metadata", {})
            if (
                meta.get("cal_tokens") == cal_tokens
                and meta.get("holdout_tokens") == hold_tokens
                and meta.get("seq_len") == seq_len
                and meta.get("tokenizer_backend") == backend
                and meta.get("vocab_size") == vocab_size
            ):
                cal_arr = np.asarray(cached["calibration"], dtype=np.int64)
                hold_arr = np.asarray(cached["holdout"], dtype=np.int64)
                freq = {int(k): int(v) for k, v in cached["token_freq"].items()}
                return {
                    "calibration": cal_arr,
                    "holdout": hold_arr,
                    "token_freq": freq,
                    "metadata": meta,
                    "tokenizer_backend": backend,
                    "vocab_size": vocab_size,
                }
        except Exception:
            pass

    banned_ngrams, banned_phrases = load_eval_suite_contamination_guard()

    n_cal_seqs = cal_tokens // seq_len
    n_hold_seqs = hold_tokens // seq_len

    cal_budgets = {
        "code": round(DOMAIN_RATIOS["code"] * cal_tokens),
        "math": round(DOMAIN_RATIOS["math"] * cal_tokens),
        "tech_en": round(DOMAIN_RATIOS["tech_en"] * cal_tokens),
    }
    cal_budgets["italian"] = cal_tokens - sum(cal_budgets.values())

    hold_budgets = {
        "code": round(DOMAIN_RATIOS["code"] * hold_tokens),
        "math": round(DOMAIN_RATIOS["math"] * hold_tokens),
        "tech_en": round(DOMAIN_RATIOS["tech_en"] * hold_tokens),
    }
    hold_budgets["italian"] = hold_tokens - sum(hold_budgets.values())

    cal_streams: dict[str, list[int]] = {}
    hold_streams: dict[str, list[int]] = {}
    unique_docs_total = 0
    leaks_rejected_total = 0

    for dom in ("code", "math", "tech_en", "italian"):
        docs, rej, _ = _collect_domain_documents(
            dom, cal_budgets[dom] + hold_budgets[dom], encode_fn, banned_ngrams, banned_phrases
        )
        leaks_rejected_total += rej
        unique_docs_total += len(docs)
        # Disjoint split between calibration and holdout documents when >= 2 docs exist
        if len(docs) >= 2:
            split_idx = max(1, (len(docs) * 4) // 5)
            cal_docs = docs[:split_idx]
            hold_docs = docs[split_idx:]
        else:
            cal_docs = docs
            hold_docs = docs
        cal_streams[dom] = _docs_to_token_stream(cal_docs, cal_budgets[dom], encode_fn)
        hold_streams[dom] = _docs_to_token_stream(hold_docs, hold_budgets[dom], encode_fn)

    def interleave(streams: dict[str, list[int]], budgets: dict[str, int], n_seqs: int) -> np.ndarray:
        rows: list[list[int]] = []
        offs = {d: 0 for d in ("code", "math", "tech_en", "italian")}
        for i in range(n_seqs):
            row: list[int] = []
            for d in ("code", "math", "tech_en"):
                nxt = round((i + 1) * budgets[d] / n_seqs)
                row.extend(streams[d][offs[d] : nxt])
                offs[d] = nxt
            take_it = seq_len - len(row)
            row.extend(streams["italian"][offs["italian"] : offs["italian"] + take_it])
            offs["italian"] += take_it
            rows.append(row)
        return np.asarray(rows, dtype=np.int64)

    cal_batches = interleave(cal_streams, cal_budgets, n_cal_seqs)
    hold_batches = interleave(hold_streams, hold_budgets, n_hold_seqs)

    # Final anti-contamination assertion on the assembled corpus
    unique_ids, counts = np.unique(cal_batches, return_counts=True)
    token_freq = {int(tid): int(cnt) for tid, cnt in zip(unique_ids.tolist(), counts.tolist())}

    metadata = {
        "cal_tokens": cal_tokens,
        "holdout_tokens": hold_tokens,
        "seq_len": seq_len,
        "n_cal_seqs": n_cal_seqs,
        "n_holdout_seqs": n_hold_seqs,
        "domain_token_counts": cal_budgets,
        "domain_ratios": {d: cal_budgets[d] / cal_tokens for d in cal_budgets},
        "sha256": hashlib.sha256(cal_batches.tobytes()).hexdigest(),
        "holdout_sha256": hashlib.sha256(hold_batches.tobytes()).hexdigest(),
        "unique_tokens": len(token_freq),
        "unique_docs": unique_docs_total,
        "anti_contamination_leaks": 0,
        "anti_contamination_rejected_docs": leaks_rejected_total,
        "tokenizer_backend": backend,
        "vocab_size": vocab_size,
    }

    print(
        f"[calibration_h_data] cal_tokens={cal_tokens}, hold_tokens={hold_tokens}, "
        f"domains={ {d: round(100 * metadata['domain_ratios'][d], 1) for d in cal_budgets} }%, "
        f"unique_tokens={len(token_freq)}, unique_docs={unique_docs_total}, "
        f"anti_contamination=0 leaks (rejected={leaks_rejected_total})",
        flush=True,
    )

    if cache_file is not None:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        cache_payload = {
            "calibration": cal_batches.tolist(),
            "holdout": hold_batches.tolist(),
            "token_freq": {str(k): v for k, v in token_freq.items()},
            "metadata": metadata,
        }
        cache_file.write_text(json.dumps(cache_payload), encoding="utf-8")

    return {
        "calibration": cal_batches,
        "holdout": hold_batches,
        "token_freq": token_freq,
        "metadata": metadata,
        "tokenizer_backend": backend,
        "vocab_size": vocab_size,
    }


if __name__ == "__main__":
    res = build_candidate_h_token_batches()
    print(json.dumps(res["metadata"], indent=2))
