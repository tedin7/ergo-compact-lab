#!/usr/bin/env python3
"""Low-RAM (<2.5 GB) C-OpenMP + mmap streaming FASE 2 tournament engine for Ergo-bf16.

Supports:
- `--mode synthetic`: creates 6 mini-Ergo `.safetensors` shards in a temp dir and
  runs the full 6-shard tournament end-to-end (including shard cleanup).
- `--mode real`: streams the 6 real `Amazon-FMR/Ergo-bf16` shards one at a time
  into `--cache-dir` (default `/var/tmp/ergo-lab-cache`), evaluates them with
  mmap + C-OpenMP (`libfastquants.so`), saves per-shard JSON checkpoints, and
  deletes each shard immediately in `finally:`.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import ctypes
import gc
import json
import math
import mmap
import os
from pathlib import Path
import random
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import time
from typing import Any
import urllib.error
import urllib.request

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from qa.calibration_data import get_calibration_texts, get_holdout_texts  # noqa: E402
from qa.eval_suite import evaluate_layer_outputs  # noqa: E402

# ---------------------------------------------------------------------------
# Constants & C library loader
# ---------------------------------------------------------------------------

DS4Q_TYPE_Q8_0 = 8
DS4Q_TYPE_Q2_K = 10
DS4Q_TYPE_Q4_K = 12
DS4Q_TYPE_IQ2_XXS = 16

DEFAULT_CACHE_DIR = Path("/var/tmp/ergo-lab-cache")
DEFAULT_LIB_PATH = DEFAULT_CACHE_DIR / "libfastquants.so"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "tournament" / "streaming_results"
C_SRC_PATH = REPO_ROOT / "tournament" / "c_fast_quants.c"
QUANTS_C_PATH = Path("/tmp/ds4-runtime/gguf-tools/quants.c")
QUANTS_INC_DIR = Path("/tmp/ds4-runtime/gguf-tools")

MIN_FREE_BYTES_FOR_DOWNLOAD = 40 * (1024**3)
CHUNK_BYTES = 16 * 1024 * 1024  # 16 MB HTTP Range chunks

REAL_SHARDS: list[dict[str, Any]] = [
    {"id": "emb_lm_head", "filename": "model-00001-of-00065.safetensors", "kind": "emb_lm_head", "layer_idx": None},
    {"id": "layer_00", "filename": "model-00002-of-00065.safetensors", "kind": "dense", "layer_idx": 0},
    {"id": "layer_01", "filename": "model-00003-of-00065.safetensors", "kind": "moe", "layer_idx": 1, "seq_cut": 0.20},
    {"id": "layer_20", "filename": "model-00022-of-00065.safetensors", "kind": "moe", "layer_idx": 20, "seq_cut": 0.40},
    {"id": "layer_40", "filename": "model-00042-of-00065.safetensors", "kind": "moe", "layer_idx": 40, "seq_cut": 0.40},
    {"id": "layer_63", "filename": "model-00065-of-00065.safetensors", "kind": "moe", "layer_idx": 63, "seq_cut": 0.20},
]

PRUNE_CUTS: list[float] = [0.00, 0.20, 0.30, 0.40, 0.45, 0.50]


def ensure_libfastquants(lib_path: Path = DEFAULT_LIB_PATH) -> ctypes.CDLL:
    """Load `libfastquants.so`, compiling it first if missing."""
    if not lib_path.exists():
        lib_path.parent.mkdir(parents=True, exist_ok=True)
        cmd = [
            "gcc",
            "-O3",
            "-march=native",
            "-fopenmp",
            "-shared",
            "-fPIC",
            f"-I{QUANTS_INC_DIR}",
            str(C_SRC_PATH),
            str(QUANTS_C_PATH),
            "-lm",
            "-o",
            str(lib_path),
        ]
        subprocess.run(cmd, check=True)

    lib = ctypes.CDLL(str(lib_path))
    lib.fast_bf16_to_f32.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int64,
    ]
    lib.fast_bf16_to_f32.restype = None

    lib.fast_bf16_transpose_to_f32.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_int64,
    ]
    lib.fast_bf16_transpose_to_f32.restype = None

    lib.fast_quant_dequant_rows.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int,
        ctypes.c_void_p,
    ]
    lib.fast_quant_dequant_rows.restype = ctypes.c_int
    return lib


_LIB_CACHE: ctypes.CDLL | None = None


def get_lib() -> ctypes.CDLL:
    global _LIB_CACHE
    if _LIB_CACHE is None:
        _LIB_CACHE = ensure_libfastquants()
    return _LIB_CACHE


def fast_quant_dequant(
    w: np.ndarray,
    ds4q_type_id: int,
    imatrix: np.ndarray | None = None,
) -> np.ndarray:
    """Quantize and immediately dequantize 2D float32 matrix `[nrows, ncols]` via C OpenMP."""
    lib = get_lib()
    w_c = np.ascontiguousarray(w, dtype=np.float32)
    nrows, ncols = int(w_c.shape[0]), int(w_c.shape[1])
    dst = np.empty_like(w_c)
    imat_ptr: int = 0
    if imatrix is not None:
        imat_c = np.ascontiguousarray(imatrix, dtype=np.float32)
        if imat_c.shape != (ncols,):
            raise ValueError(f"imatrix shape {imat_c.shape} != ({ncols},)")
        imat_ptr = int(imat_c.ctypes.data)
    rc = lib.fast_quant_dequant_rows(
        w_c.ctypes.data,
        dst.ctypes.data,
        nrows,
        ncols,
        int(ds4q_type_id),
        imat_ptr,
    )
    if rc != 0:
        raise RuntimeError(f"fast_quant_dequant_rows failed with code {rc} (type={ds4q_type_id}, shape={w_c.shape})")
    return dst


def fast_bf16_roundtrip(w: np.ndarray) -> np.ndarray:
    """Round float32 array to BF16 and back to float32."""
    w_c = np.ascontiguousarray(w, dtype=np.float32)
    u32 = w_c.view(np.uint32)
    # Round-to-nearest-even in BF16
    rounding_bias = ((u32 >> 16) & np.uint32(1)) + np.uint32(0x7FFF)
    bf16_u16 = ((u32 + rounding_bias) >> 16).astype(np.uint16)
    out = np.empty_like(w_c)
    get_lib().fast_bf16_to_f32(bf16_u16.ctypes.data, out.ctypes.data, w_c.size)
    return out


# ---------------------------------------------------------------------------
# Safetensors Mmap Reader (zero torch / zero safetensors pkg)
# ---------------------------------------------------------------------------


class SafetensorsMmap:
    """Read-only mmap reader for `.safetensors` files."""

    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)
        self._fp = open(self.path, "rb")
        header_len_bytes = self._fp.read(8)
        if len(header_len_bytes) != 8:
            self._fp.close()
            raise ValueError(f"Invalid safetensors file (too short): {self.path}")
        header_len = struct.unpack("<Q", header_len_bytes)[0]
        header_raw = self._fp.read(header_len)
        if len(header_raw) != header_len:
            self._fp.close()
            raise ValueError(f"Truncated safetensors header: {self.path}")
        self.header: dict[str, Any] = json.loads(header_raw.decode("utf-8"))
        self.data_offset = 8 + header_len
        self._mm = mmap.mmap(self._fp.fileno(), 0, access=mmap.ACCESS_READ)
        self._mm_view = np.frombuffer(self._mm, dtype=np.uint8)
        self._base_addr = int(self._mm_view.ctypes.data)

    def close(self) -> None:
        if getattr(self, "_mm_view", None) is not None:
            self._mm_view = None  # type: ignore[assignment]
        if getattr(self, "_mm", None) is not None:
            self._mm.close()
            self._mm = None  # type: ignore[assignment]
        if getattr(self, "_fp", None) is not None:
            self._fp.close()
            self._fp = None  # type: ignore[assignment]

    def __enter__(self) -> "SafetensorsMmap":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    def keys(self) -> list[str]:
        return [k for k in self.header.keys() if k != "__metadata__"]

    def has_tensor(self, name: str) -> bool:
        return name in self.header and name != "__metadata__"

    def meta(self, name: str) -> tuple[str, list[int], int, int]:
        info = self.header[name]
        dtype = str(info["dtype"])
        shape = [int(x) for x in info["shape"]]
        off0, off1 = int(info["data_offsets"][0]), int(info["data_offsets"][1])
        return dtype, shape, off0, off1

    def read_tensor_f32(self, name: str) -> np.ndarray:
        dtype, shape, off0, off1 = self.meta(name)
        numel = 1
        for d in shape:
            numel *= d
        byte_off = self.data_offset + off0
        if dtype == "F32":
            arr = np.frombuffer(self._mm, dtype=np.float32, count=numel, offset=byte_off)
            return arr.copy().reshape(shape)
        if dtype == "BF16":
            out = np.empty(numel, dtype=np.float32)
            get_lib().fast_bf16_to_f32(self._base_addr + byte_off, out.ctypes.data, numel)
            return out.reshape(shape)
        if dtype == "F16":
            arr = np.frombuffer(self._mm, dtype=np.float16, count=numel, offset=byte_off)
            return arr.astype(np.float32).reshape(shape)
        raise ValueError(f"Unsupported dtype {dtype!r} for {name}")

    def read_rows_f32(self, name: str, row_start: int, row_end: int) -> np.ndarray:
        dtype, shape, off0, _ = self.meta(name)
        if len(shape) < 2:
            raise ValueError(f"read_rows_f32 requires >=2D tensor, got {shape}")
        row_start = max(0, row_start)
        row_end = min(shape[0], row_end)
        nrows = row_end - row_start
        row_elems = 1
        for d in shape[1:]:
            row_elems *= d
        elem_bytes = 4 if dtype == "F32" else 2
        byte_off = self.data_offset + off0 + row_start * row_elems * elem_bytes
        count = nrows * row_elems
        out_shape = (nrows, *shape[1:])
        if dtype == "F32":
            arr = np.frombuffer(self._mm, dtype=np.float32, count=count, offset=byte_off)
            return arr.copy().reshape(out_shape)
        if dtype == "BF16":
            out = np.empty(count, dtype=np.float32)
            get_lib().fast_bf16_to_f32(self._base_addr + byte_off, out.ctypes.data, count)
            return out.reshape(out_shape)
        raise ValueError(f"Unsupported dtype {dtype!r} for {name}")

    def read_expert_transposed_f32(self, name: str, expert_idx: int) -> np.ndarray:
        """Read `[E, rows, cols]` BF16 slice `expert_idx` and transpose to `[cols, rows]` F32."""
        dtype, shape, off0, _ = self.meta(name)
        if len(shape) != 3 or dtype != "BF16":
            raise ValueError(f"Expected 3D BF16 tensor for {name}, got {dtype} {shape}")
        _, rows, cols = shape
        slice_bytes = rows * cols * 2
        byte_off = self.data_offset + off0 + expert_idx * slice_bytes
        out = np.empty((cols, rows), dtype=np.float32)
        get_lib().fast_bf16_transpose_to_f32(
            self._base_addr + byte_off,
            out.ctypes.data,
            rows,
            cols,
        )
        return out


# ---------------------------------------------------------------------------
# Hugging Face Token & Parallel HTTP Range Downloader
# ---------------------------------------------------------------------------


def _load_hf_token() -> str | None:
    tok = os.environ.get("HF_TOKEN", "").strip()
    if tok:
        return tok
    tok_path = Path("/root/.cache/huggingface/token")
    if tok_path.exists():
        tok = tok_path.read_text(encoding="utf-8").strip()
        if tok:
            return tok
    return None


def check_disk_space(cache_dir: Path, min_free_bytes: int = MIN_FREE_BYTES_FOR_DOWNLOAD) -> None:
    tmp_free = shutil.disk_usage("/tmp").free
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_free = shutil.disk_usage(cache_dir).free
    print(
        f"[disk] /tmp free: {tmp_free / (1024**3):.2f} GB | "
        f"{cache_dir} free: {cache_free / (1024**3):.2f} GB",
        flush=True,
    )
    if cache_free < min_free_bytes:
        raise RuntimeError(
            f"Insufficient free space on {cache_dir}: "
            f"{cache_free / (1024**3):.2f} GB < {min_free_bytes / (1024**3):.2f} GB required"
        )


def _resolve_url_and_size(url: str, token: str | None) -> tuple[str, int]:
    headers = {"User-Agent": "ergo-compact-lab/2.0"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, headers={**headers, "Range": "bytes=0-0"}, method="GET")
    with urllib.request.urlopen(req, timeout=60) as resp:
        final_url = resp.geturl()
        cr = resp.headers.get("Content-Range")
        if cr and "/" in cr:
            total_size = int(cr.split("/")[-1])
        else:
            cl = resp.headers.get("Content-Length")
            if not cl:
                raise RuntimeError(f"Could not determine Content-Length for {url}")
            total_size = int(cl)
    return final_url, total_size


def download_shard_range(
    hf_repo: str,
    filename: str,
    dest_path: Path,
    threads: int = 8,
    chunk_bytes: int = CHUNK_BYTES,
) -> Path:
    """Download a single shard using 8-thread HTTP Range requests with retries."""
    check_disk_space(dest_path.parent)
    token = _load_hf_token()
    url = f"https://huggingface.co/{hf_repo}/resolve/main/{filename}"
    final_url, total_size = _resolve_url_and_size(url, token)
    is_same_host = final_url.startswith("https://huggingface.co/")

    part_path = dest_path.with_suffix(dest_path.suffix + ".part")
    if part_path.exists():
        part_path.unlink()

    print(
        f"[download] {filename}: {total_size / (1024**3):.2f} GB ({threads} threads, "
        f"{chunk_bytes // (1024**2)} MB chunks)",
        flush=True,
    )
    t0 = time.time()
    fd = os.open(part_path, os.O_RDWR | os.O_CREAT | os.O_TRUNC, 0o644)
    try:
        os.ftruncate(fd, total_size)
        ranges: list[tuple[int, int]] = []
        for start in range(0, total_size, chunk_bytes):
            end = min(total_size - 1, start + chunk_bytes - 1)
            ranges.append((start, end))

        def fetch_chunk(start: int, end: int) -> int:
            expected = end - start + 1
            for attempt in range(7):
                try:
                    hdrs = {
                        "User-Agent": "ergo-compact-lab/2.0",
                        "Range": f"bytes={start}-{end}",
                    }
                    if token and is_same_host:
                        hdrs["Authorization"] = f"Bearer {token}"
                    req = urllib.request.Request(final_url, headers=hdrs, method="GET")
                    with urllib.request.urlopen(req, timeout=120) as resp:
                        data = resp.read()
                    if len(data) != expected:
                        raise IOError(f"Short read {len(data)} != {expected}")
                    os.pwrite(fd, data, start)
                    return expected
                except Exception as exc:
                    if attempt == 6:
                        raise RuntimeError(f"Failed chunk {start}-{end} after 7 attempts: {exc}") from exc
                    backoff = min(30.0, (1.5**attempt) + random.uniform(0.1, 0.8))
                    if isinstance(exc, urllib.error.HTTPError) and exc.code == 429:
                        backoff = max(backoff, 5.0 * (attempt + 1))
                    time.sleep(backoff)
            return 0

        done_bytes = 0
        last_log = time.time()
        with ThreadPoolExecutor(max_workers=threads) as pool:
            futs = [pool.submit(fetch_chunk, s, e) for s, e in ranges]
            for fut in as_completed(futs):
                done_bytes += fut.result()
                now = time.time()
                if now - last_log >= 10.0 or done_bytes == total_size:
                    dt = max(now - t0, 1e-3)
                    mbps = done_bytes / (1024**2) / dt
                    pct = 100.0 * done_bytes / total_size
                    print(f"[download] {filename}: {pct:5.1f}% ({mbps:.1f} MB/s)", flush=True)
                    last_log = now
    finally:
        os.close(fd)

    actual_size = part_path.stat().st_size
    if actual_size != total_size:
        part_path.unlink(missing_ok=True)
        raise RuntimeError(f"Size mismatch for {filename}: {actual_size} != {total_size}")
    part_path.replace(dest_path)
    return dest_path


# ---------------------------------------------------------------------------
# Pure-Python Real Ergo BPE Tokenizer
# ---------------------------------------------------------------------------


class ErgoBPETokenizer:
    """Pure-Python BPE tokenizer reading `tokenizer.json` (SentencePiece-style Replace + BPE + byte fallback)."""

    def __init__(self, tokenizer_json_path: Path) -> None:
        with open(tokenizer_json_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        model = data["model"]
        self.vocab: dict[str, int] = model["vocab"]
        self.vocab_size = len(self.vocab)
        self.unk_id = self.vocab.get(model.get("unk_token", "<unk>"), 0)

        self.bpe_ranks: dict[tuple[str, str], int] = {}
        for rank, merge in enumerate(model["merges"]):
            if isinstance(merge, list):
                pair = (merge[0], merge[1])
            else:
                parts = merge.split(" ", 1)
                pair = (parts[0], parts[1])
            self.bpe_ranks[pair] = rank

        self.byte_tokens: list[int] = [
            self.vocab.get(f"<0x{b:02X}>", self.unk_id) for b in range(256)
        ]

        norm = data.get("normalizer") or {}
        self._replace_space = (
            norm.get("type") == "Replace"
            and norm.get("pattern", {}).get("String") == " "
            and norm.get("content") == "▁"
        )
        self._cache: dict[str, list[int]] = {}

    def _bpe_word(self, word: str) -> list[int]:
        if word in self._cache:
            return self._cache[word]
        if word in self.vocab:
            res = [self.vocab[word]]
            self._cache[word] = res
            return res

        symbols = list(word)
        while len(symbols) > 1:
            best_rank = None
            best_pair = None
            for i in range(len(symbols) - 1):
                pair = (symbols[i], symbols[i + 1])
                r = self.bpe_ranks.get(pair)
                if r is not None and (best_rank is None or r < best_rank):
                    best_rank = r
                    best_pair = pair
            if best_pair is None:
                break
            a, b = best_pair
            merged = a + b
            new_syms: list[str] = []
            i = 0
            while i < len(symbols):
                if i < len(symbols) - 1 and symbols[i] == a and symbols[i + 1] == b:
                    new_syms.append(merged)
                    i += 2
                else:
                    new_syms.append(symbols[i])
                    i += 1
            symbols = new_syms

        ids: list[int] = []
        for s in symbols:
            tid = self.vocab.get(s)
            if tid is not None:
                ids.append(tid)
            else:
                for bt in s.encode("utf-8"):
                    ids.append(self.byte_tokens[bt])
        self._cache[word] = ids
        return ids

    def encode(self, text: str) -> list[int]:
        if self._replace_space:
            text = text.replace(" ", "▁")
        # Split into chunks preserving leading '▁' and newlines for fast BPE
        chunks = re.findall(r"\n+|▁?[^\s\n▁]+|▁+", text)
        out: list[int] = []
        for ch in chunks:
            out.extend(self._bpe_word(ch))
        return out


def build_real_or_synthetic_batches(
    tokenizer_json_path: Path | None,
    n_cal_tokens: int,
    n_hold_tokens: int,
    seq_len: int,
    vocab_size_fallback: int = 262144,
) -> tuple[np.ndarray, np.ndarray, str]:
    """Return `(cal_ids [N_cal, seq_len], hold_ids [N_hold, seq_len], backend_name)`."""
    if n_cal_tokens % seq_len != 0 or n_hold_tokens % seq_len != 0:
        raise ValueError("n_cal_tokens and n_hold_tokens must be multiples of seq_len")
    n_cal_seq = n_cal_tokens // seq_len
    n_hold_seq = n_hold_tokens // seq_len

    if tokenizer_json_path is not None and tokenizer_json_path.exists():
        tok = ErgoBPETokenizer(tokenizer_json_path)
        encode_fn = tok.encode
        backend = "ergo_bpe_pure_python"
        nl_ids = tok.encode("\n")
        nl_id = nl_ids[0] if nl_ids else 10
    else:
        backend = "byte_fallback"
        nl_id = 10

        def encode_fn(text: str) -> list[int]:
            return [b % vocab_size_fallback for b in text.encode("utf-8")]

    def _to_arr(texts: list[str], n_seq: int) -> np.ndarray:
        needed = n_seq * seq_len
        stream: list[int] = []
        for t in texts:
            stream.extend(encode_fn(t))
            stream.append(nl_id)
            if len(stream) >= needed:
                break
        while len(stream) < needed:
            stream.extend(stream[: needed - len(stream)])
        return np.asarray(stream[:needed], dtype=np.int64).reshape(n_seq, seq_len)

    return _to_arr(get_calibration_texts(), n_cal_seq), _to_arr(get_holdout_texts(), n_hold_seq), backend


# ---------------------------------------------------------------------------
# Ergo Math Primitives (NumPy float32)
# ---------------------------------------------------------------------------


def rms_norm(x: np.ndarray, weight: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    x_f = x.astype(np.float32, copy=False)
    ms = np.mean(x_f * x_f, axis=-1, keepdims=True)
    inv_rms = 1.0 / np.sqrt(ms + np.float32(eps))
    return x_f * inv_rms * weight


def relu2(x: np.ndarray) -> np.ndarray:
    y = np.maximum(np.float32(0.0), x)
    return y * y


def apply_rope(x: np.ndarray, theta: float = 1_000_000.0) -> np.ndarray:
    """Apply standard half-split RoPE to `[B, S, H, D]`."""
    _, seq_len, _, head_dim = x.shape
    half = head_dim // 2
    inv_freq = 1.0 / (theta ** (np.arange(0, half, dtype=np.float32) * (2.0 / head_dim)))
    pos = np.arange(seq_len, dtype=np.float32)[:, None]
    freqs = pos * inv_freq[None, :]  # [S, half]
    cos = np.cos(freqs)[None, :, None, :]
    sin = np.sin(freqs)[None, :, None, :]
    x1 = x[..., :half]
    x2 = x[..., half:]
    out1 = x1 * cos - x2 * sin
    out2 = x2 * cos + x1 * sin
    return np.concatenate([out1, out2], axis=-1).astype(np.float32)


def attention_forward(
    x: np.ndarray,
    attn_norm_w: np.ndarray,
    wqkv: np.ndarray,
    wo: np.ndarray,
    q_norm_w: np.ndarray,
    k_norm_w: np.ndarray,
    post_attn_norm_w: np.ndarray,
    post_attn_res_scale: np.ndarray,
    cfg: dict[str, Any],
    layer_idx: int,
) -> np.ndarray:
    """Exact Ergo GQA Attention + Sandwich Norms + Residual."""
    bsz, seq_len, hidden = x.shape
    n_q = int(cfg["num_attention_heads"])
    n_kv = int(cfg["num_key_value_heads"])
    head_dim = int(cfg["head_dim"])
    eps = float(cfg["rms_norm_eps"])
    rope_theta = float(cfg["rope_theta"])
    swa_window = int(cfg["local_attention_window"])
    global_every = int(cfg["global_attention_every_n_layers"])

    h = rms_norm(x, attn_norm_w, eps=eps).reshape(bsz * seq_len, hidden)
    qkv = (h @ wqkv.T).reshape(bsz, seq_len, n_q * head_dim + 2 * n_kv * head_dim)
    q_end = n_q * head_dim
    k_end = q_end + n_kv * head_dim

    q = qkv[..., :q_end].reshape(bsz, seq_len, n_q, head_dim)
    k = qkv[..., q_end:k_end].reshape(bsz, seq_len, n_kv, head_dim)
    v = qkv[..., k_end:].reshape(bsz, seq_len, n_kv, head_dim)

    q = apply_rope(rms_norm(q, q_norm_w, eps=eps), theta=rope_theta)
    k = apply_rope(rms_norm(k, k_norm_w, eps=eps), theta=rope_theta)

    rep = n_q // n_kv
    k = np.repeat(k, rep, axis=2)
    v = np.repeat(v, rep, axis=2)

    # [B, H, S, D]
    q_t = np.transpose(q, (0, 2, 1, 3))
    k_t = np.transpose(k, (0, 2, 1, 3))
    v_t = np.transpose(v, (0, 2, 1, 3))

    scores = np.matmul(q_t, np.transpose(k_t, (0, 1, 3, 2))) / math.sqrt(head_dim)
    idx = np.arange(seq_len)
    diff = idx[:, None] - idx[None, :]
    if (layer_idx % global_every) == 0:
        mask = diff < 0
    else:
        mask = (diff < 0) | (diff >= swa_window)
    scores = np.where(mask[None, None, :, :], np.float32(-1e9), scores)

    scores_max = np.max(scores, axis=-1, keepdims=True)
    probs = np.exp(scores - scores_max)
    probs = probs / np.sum(probs, axis=-1, keepdims=True)

    ctx = np.matmul(probs, v_t)  # [B, H, S, D]
    ctx = np.transpose(ctx, (0, 2, 1, 3)).reshape(bsz * seq_len, n_q * head_dim)
    proj = (ctx @ wo.T).reshape(bsz, seq_len, hidden)
    return x + rms_norm(proj, post_attn_norm_w, eps=eps) * post_attn_res_scale


def sigmoid_topk_route(
    x_2d: np.ndarray,
    gate_kernel: np.ndarray,
    router_bias: np.ndarray,
    top_k: int = 8,
    scaling_factor: float = 2.8284271247461903,
    allowed_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """DeepSeek/Ergo `sigmoid_topk` routing. `gate_kernel` is `[hidden, E]`."""
    logits = x_2d @ gate_kernel
    probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -40.0, 40.0)))
    scores = probs + router_bias[None, :]
    if allowed_mask is not None:
        scores = np.where(allowed_mask[None, :], scores, np.float32(-1e9))
    k = min(top_k, scores.shape[1])
    topk_idx = np.argsort(-scores, axis=-1, kind="stable")[:, :k]
    topk_w = np.take_along_axis(probs, topk_idx, axis=-1)
    topk_w = topk_w / np.maximum(np.sum(topk_w, axis=-1, keepdims=True), np.float32(1e-20))
    topk_w = topk_w * np.float32(scaling_factor)
    return topk_idx, topk_w, logits


def eval_qa_summary(
    h_orig: np.ndarray,
    h_comp: np.ndarray,
    layer_type: str,
    h_hold_orig: np.ndarray,
    h_hold_comp: np.ndarray,
    router_orig: np.ndarray | None = None,
    router_comp: np.ndarray | None = None,
) -> dict[str, Any]:
    qa = evaluate_layer_outputs(
        h_orig=h_orig,
        h_comp=h_comp,
        layer_type=layer_type,
        router_logits_orig=router_orig,
        router_logits_comp=router_comp,
        h_holdout_orig=h_hold_orig,
        h_holdout_comp=h_hold_comp,
        top_k=8,
    )
    m = qa["metrics"]
    return {
        "cos_cal": round(float(m["mean_cosine_similarity"]), 6),
        "cos_hold": round(float(m.get("holdout_mean_cosine_similarity", m["mean_cosine_similarity"])), 6),
        "rel_l2": round(float(m["relative_l2_error"]), 6),
        "sqnr_db": round(float(m["sqnr_db"]), 3),
        "p999_rel_err": round(float(m["p999_rel_err"]), 6),
        "router_top8_overlap": round(float(m["router_overlap_at_8"]), 4) if "router_overlap_at_8" in m else None,
        "overfit_delta_cos": round(float(m.get("overfit_cosine_delta", 0.0)), 6),
        "passes_gate": bool(qa["passed"]),
        "failures": qa["failures"],
    }


def _match_rms(x: np.ndarray, target_rms: float) -> np.ndarray:
    cur = float(np.sqrt(np.mean(x.astype(np.float32) ** 2)))
    if cur < 1e-12:
        return x
    return x * np.float32(target_rms / cur)


# ---------------------------------------------------------------------------
# Shard Evaluators
# ---------------------------------------------------------------------------


def evaluate_emb_lm_head(
    reader: SafetensorsMmap,
    cal_ids: np.ndarray,
    hold_ids: np.ndarray,
    cfg: dict[str, Any],
) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    """Shard 1: tok_embeddings + output.weight (streamed in 8192-row chunks)."""
    t0 = time.time()
    vocab_size, hidden = reader.meta("tok_embeddings.weight")[1]
    cal_flat = cal_ids.reshape(-1)
    hold_flat = hold_ids.reshape(-1)

    # Lookup only needed unique token rows for reference, then evaluate unique rows in BF16/Q8_0/Q4_K
    uniq_ids, inv = np.unique(np.concatenate([cal_flat, hold_flat]), return_inverse=True)
    emb_uniq = np.empty((len(uniq_ids), hidden), dtype=np.float32)
    for idx, tid in enumerate(uniq_ids):
        emb_uniq[idx] = reader.read_rows_f32("tok_embeddings.weight", int(tid), int(tid) + 1)[0]

    n_cal = len(cal_flat)
    x_cal = emb_uniq[inv[:n_cal]].reshape(*cal_ids.shape, hidden)
    x_hold = emb_uniq[inv[n_cal:]].reshape(*hold_ids.shape, hidden)

    emb_results: dict[str, Any] = {}
    for label, fn in [
        ("BF16", fast_bf16_roundtrip),
        ("Q8_0", lambda w: fast_quant_dequant(w, DS4Q_TYPE_Q8_0)),
        ("Q4_K", lambda w: fast_quant_dequant(w, DS4Q_TYPE_Q4_K)),
    ]:
        q_uniq = fn(emb_uniq)
        c_cal = q_uniq[inv[:n_cal]].reshape(*cal_ids.shape, hidden)
        c_hold = q_uniq[inv[n_cal:]].reshape(*hold_ids.shape, hidden)
        emb_results[label] = eval_qa_summary(x_cal, c_cal, "non_routed", x_hold, c_hold)

    del emb_uniq

    # LM head: stream output.weight in chunks of 8192 vocab rows
    norm_w = reader.read_tensor_f32("norm.weight")
    eps = float(cfg["rms_norm_eps"])
    x_cal_sample = rms_norm(x_cal.reshape(-1, hidden)[:64], norm_w, eps=eps)
    x_hold_sample = rms_norm(x_hold.reshape(-1, hidden)[:32], norm_w, eps=eps)
    imat_lm = np.mean(x_cal_sample * x_cal_sample, axis=0).astype(np.float32)

    n_c = x_cal_sample.shape[0]
    n_h = x_hold_sample.shape[0]
    logits_ref_c = np.empty((n_c, vocab_size), dtype=np.float32)
    logits_ref_h = np.empty((n_h, vocab_size), dtype=np.float32)
    logits_q8_c = np.empty((n_c, vocab_size), dtype=np.float32)
    logits_q8_h = np.empty((n_h, vocab_size), dtype=np.float32)
    logits_q4_c = np.empty((n_c, vocab_size), dtype=np.float32)
    logits_q4_h = np.empty((n_h, vocab_size), dtype=np.float32)
    row_norms = np.empty(vocab_size, dtype=np.float32)

    chunk_rows = 8192
    for r0 in range(0, vocab_size, chunk_rows):
        r1 = min(vocab_size, r0 + chunk_rows)
        w_chunk = reader.read_rows_f32("output.weight", r0, r1)  # already BF16->F32
        row_norms[r0:r1] = np.linalg.norm(w_chunk, axis=1)

        logits_ref_c[:, r0:r1] = x_cal_sample @ w_chunk.T
        logits_ref_h[:, r0:r1] = x_hold_sample @ w_chunk.T

        w_q8 = fast_quant_dequant(w_chunk, DS4Q_TYPE_Q8_0)
        logits_q8_c[:, r0:r1] = x_cal_sample @ w_q8.T
        logits_q8_h[:, r0:r1] = x_hold_sample @ w_q8.T

        w_q4 = fast_quant_dequant(w_chunk, DS4Q_TYPE_Q4_K, imat_lm)
        logits_q4_c[:, r0:r1] = x_cal_sample @ w_q4.T
        logits_q4_h[:, r0:r1] = x_hold_sample @ w_q4.T

    # Q4_K + 1% outlier rows in BF16 (top 1% vocab rows by L2 norm)
    n_out = max(1, int(round(0.01 * vocab_size)))
    out_idx = np.argpartition(row_norms, -n_out)[-n_out:]
    logits_q4_1pct_c = logits_q4_c.copy()
    logits_q4_1pct_h = logits_q4_h.copy()
    logits_q4_1pct_c[:, out_idx] = logits_ref_c[:, out_idx]
    logits_q4_1pct_h[:, out_idx] = logits_ref_h[:, out_idx]

    def _top_agree(ref_l: np.ndarray, cmp_l: np.ndarray) -> tuple[float, float]:
        t1 = float(np.mean(np.argmax(ref_l, axis=-1) == np.argmax(cmp_l, axis=-1)))
        r5 = np.argsort(ref_l, axis=-1)[:, -5:]
        c5 = np.argsort(cmp_l, axis=-1)[:, -5:]
        t5 = float(np.mean([len(set(a) & set(b)) / 5.0 for a, b in zip(r5, c5)]))
        return round(t1, 4), round(t5, 4)

    lm_results: dict[str, Any] = {}
    for label, lc, lh in [
        ("BF16", logits_ref_c, logits_ref_h),
        ("Q8_0", logits_q8_c, logits_q8_h),
        ("Q4_K", logits_q4_c, logits_q4_h),
        ("Q4_K_1pct_BF16", logits_q4_1pct_c, logits_q4_1pct_h),
    ]:
        m = eval_qa_summary(logits_ref_c, lc, "non_routed", logits_ref_h, lh)
        t1_c, t5_c = _top_agree(logits_ref_c, lc)
        t1_h, t5_h = _top_agree(logits_ref_h, lh)
        m["top1_agreement_cal"] = t1_c
        m["top5_agreement_cal"] = t5_c
        m["top1_agreement_hold"] = t1_h
        m["top5_agreement_hold"] = t5_h
        lm_results[label] = m

    # Net extra bytes for 1% outlier rows in BF16 vs Q4_K (BF16=2B/elem, Q4_K=144/256=0.5625B/elem)
    extra_bytes = int(n_out * hidden * (2.0 - 144.0 / 256.0))
    lm_results["Q4_K_1pct_BF16"]["outlier_rows"] = n_out
    lm_results["Q4_K_1pct_BF16"]["extra_bytes_vs_Q4_K"] = extra_bytes

    res = {
        "shard": "emb_lm_head",
        "elapsed_s": round(time.time() - t0, 2),
        "tok_embeddings": emb_results,
        "lm_head": lm_results,
    }
    return res, x_cal, x_hold


def evaluate_dense_layer0(
    reader: SafetensorsMmap,
    x_cal: np.ndarray,
    x_hold: np.ndarray,
    cfg: dict[str, Any],
) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    """Shard 2: Layer 0 dense attention + FFN."""
    t0 = time.time()
    p = "layers.0."
    eps = float(cfg["rms_norm_eps"])

    attn_norm = reader.read_tensor_f32(p + "attention_norm.weight")
    q_norm = reader.read_tensor_f32(p + "attention.q_norm.weight")
    k_norm = reader.read_tensor_f32(p + "attention.k_norm.weight")
    post_attn_norm = reader.read_tensor_f32(p + "post_attention_norm.weight")
    post_attn_res = reader.read_tensor_f32(p + "post_attention_residual.scale")
    wqkv = reader.read_tensor_f32(p + "attention.wqkv.weight")
    wo = reader.read_tensor_f32(p + "attention.wo.weight")

    x_attn_cal = attention_forward(x_cal, attn_norm, wqkv, wo, q_norm, k_norm, post_attn_norm, post_attn_res, cfg, 0)
    x_attn_hold = attention_forward(x_hold, attn_norm, wqkv, wo, q_norm, k_norm, post_attn_norm, post_attn_res, cfg, 0)

    h_cal_2d = rms_norm(x_cal, attn_norm, eps=eps).reshape(-1, x_cal.shape[-1])
    imat_attn = np.mean(h_cal_2d * h_cal_2d, axis=0).astype(np.float32)

    attn_results: dict[str, Any] = {"BF16": eval_qa_summary(x_attn_cal, x_attn_cal, "non_routed", x_attn_hold, x_attn_hold)}
    for label, qtype in [("Q8_0", DS4Q_TYPE_Q8_0), ("Q4_K", DS4Q_TYPE_Q4_K)]:
        wqkv_q = fast_quant_dequant(wqkv, qtype, imat_attn if qtype == DS4Q_TYPE_Q4_K else None)
        wo_q = fast_quant_dequant(wo, qtype)
        c_cal = attention_forward(x_cal, attn_norm, wqkv_q, wo_q, q_norm, k_norm, post_attn_norm, post_attn_res, cfg, 0)
        c_hold = attention_forward(x_hold, attn_norm, wqkv_q, wo_q, q_norm, k_norm, post_attn_norm, post_attn_res, cfg, 0)
        attn_results[label] = eval_qa_summary(x_attn_cal, c_cal, "non_routed", x_attn_hold, c_hold)

    del wqkv, wo
    gc.collect()

    # Dense FFN
    ffn_norm = reader.read_tensor_f32(p + "ffn_norm.weight")
    post_ffn_norm = reader.read_tensor_f32(p + "post_ffn_norm.weight")
    post_ffn_res = reader.read_tensor_f32(p + "post_ffn_residual.scale")
    up_w = reader.read_tensor_f32(p + "feed_forward.up.weight")
    down_w = reader.read_tensor_f32(p + "feed_forward.down.weight")

    bsz_c, seq_c, hid = x_attn_cal.shape
    bsz_h, seq_h, _ = x_attn_hold.shape
    fn_cal = rms_norm(x_attn_cal, ffn_norm, eps=eps).reshape(-1, hid)
    fn_hold = rms_norm(x_attn_hold, ffn_norm, eps=eps).reshape(-1, hid)

    mid_cal_ref = relu2(fn_cal @ up_w.T)
    mid_hold_ref = relu2(fn_hold @ up_w.T)

    # ReLU^2 sparsity
    abs_mid = np.abs(mid_cal_ref)
    n_blk32 = (mid_cal_ref.shape[1] // 32) * 32
    blk32 = mid_cal_ref[:, :n_blk32].reshape(mid_cal_ref.shape[0], -1, 32)
    sparsity = {
        "frac_zero": round(float(np.mean(mid_cal_ref == 0.0)), 4),
        "frac_lt_1e4": round(float(np.mean(abs_mid < 1e-4)), 4),
        "frac_lt_1e2": round(float(np.mean(abs_mid < 1e-2)), 4),
        "block32_zero_frac": round(float(np.mean(np.all(blk32 == 0.0, axis=-1))), 4),
    }

    def _ffn_out(x_in: np.ndarray, mid: np.ndarray, dw: np.ndarray, bsz: int, seq: int) -> np.ndarray:
        proj = (mid @ dw.T).reshape(bsz, seq, hid)
        return x_in + rms_norm(proj, post_ffn_norm, eps=eps) * post_ffn_res

    y_cal_ref = _ffn_out(x_attn_cal, mid_cal_ref, down_w, bsz_c, seq_c)
    y_hold_ref = _ffn_out(x_attn_hold, mid_hold_ref, down_w, bsz_h, seq_h)

    imat_up = np.mean(fn_cal * fn_cal, axis=0).astype(np.float32)
    imat_down = np.mean(mid_cal_ref * mid_cal_ref, axis=0).astype(np.float32)

    ffn_results: dict[str, Any] = {"BF16": eval_qa_summary(y_cal_ref, y_cal_ref, "non_routed", y_hold_ref, y_hold_ref)}
    for label, qtype in [("Q8_0", DS4Q_TYPE_Q8_0), ("Q4_K", DS4Q_TYPE_Q4_K)]:
        up_q = fast_quant_dequant(up_w, qtype, imat_up if qtype == DS4Q_TYPE_Q4_K else None)
        down_q = fast_quant_dequant(down_w, qtype, imat_down if qtype == DS4Q_TYPE_Q4_K else None)
        mc = relu2(fn_cal @ up_q.T)
        mh = relu2(fn_hold @ up_q.T)
        yc = _ffn_out(x_attn_cal, mc, down_q, bsz_c, seq_c)
        yh = _ffn_out(x_attn_hold, mh, down_q, bsz_h, seq_h)
        ffn_results[label] = eval_qa_summary(y_cal_ref, yc, "non_routed", y_hold_ref, yh)
        if label == "Q4_K":
            # Q4_K + 1% outlier rows in BF16 on down
            d_norms = np.linalg.norm(down_w, axis=1)
            n_out = max(1, int(round(0.01 * down_w.shape[0])))
            out_idx = np.argpartition(d_norms, -n_out)[-n_out:]
            down_1pct = down_q.copy()
            down_1pct[out_idx] = down_w[out_idx]
            yc1 = _ffn_out(x_attn_cal, mc, down_1pct, bsz_c, seq_c)
            yh1 = _ffn_out(x_attn_hold, mh, down_1pct, bsz_h, seq_h)
            m1 = eval_qa_summary(y_cal_ref, yc1, "non_routed", y_hold_ref, yh1)
            m1["outlier_rows"] = n_out
            m1["extra_bytes_vs_Q4_K"] = int(n_out * down_w.shape[1] * (2.0 - 144.0 / 256.0))
            ffn_results["Q4_K_1pct_BF16_down"] = m1

    res = {
        "shard": "layer_00",
        "elapsed_s": round(time.time() - t0, 2),
        "attention": attn_results,
        "dense_ffn": ffn_results,
        "relu2_sparsity": sparsity,
    }
    return res, y_cal_ref, y_hold_ref


def _ream_cluster(
    saliency: np.ndarray,
    sim_matrix: np.ndarray,
    target_k: int,
) -> tuple[np.ndarray, list[list[int]]]:
    """Centroid-anchored REAM clustering."""
    n_exp = len(saliency)
    centroids = np.argsort(-saliency, kind="stable")[:target_k]
    centroid_set = set(centroids.tolist())
    clusters: dict[int, list[int]] = {int(c): [int(c)] for c in centroids}
    for e in range(n_exp):
        if e in centroid_set:
            continue
        best_c = int(centroids[int(np.argmax(sim_matrix[e, centroids]))])
        clusters[best_c].append(e)
    ordered = [clusters[int(c)] for c in centroids]
    return centroids, ordered


def evaluate_moe_layer(
    reader: SafetensorsMmap,
    layer_idx: int,
    x_bf16_cal: np.ndarray,
    x_bf16_hold: np.ndarray,
    x_seq_cal: np.ndarray,
    x_seq_hold: np.ndarray,
    cfg: dict[str, Any],
    seq_cut: float,
) -> tuple[dict[str, Any], np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Shards 3, 22, 42, 65: Axis-1 + Pass 1 + Pass 2 (REAP) + Pass 3 (REAM Sequenziale)."""
    t0 = time.time()
    p = f"layers.{layer_idx}."
    eps = float(cfg["rms_norm_eps"])
    n_exp = int(cfg["num_experts"])
    top_k = int(cfg["num_experts_per_tok"])
    scale_factor = float(cfg["moe_routed_scaling_factor"])
    bsz_c, seq_c, hid = x_bf16_cal.shape
    bsz_h, seq_h, _ = x_bf16_hold.shape
    n_tok_c = bsz_c * seq_c
    n_tok_h = bsz_h * seq_h

    # --- Attention (Axis 1) ---
    attn_norm = reader.read_tensor_f32(p + "attention_norm.weight")
    q_norm = reader.read_tensor_f32(p + "attention.q_norm.weight")
    k_norm = reader.read_tensor_f32(p + "attention.k_norm.weight")
    post_attn_norm = reader.read_tensor_f32(p + "post_attention_norm.weight")
    post_attn_res = reader.read_tensor_f32(p + "post_attention_residual.scale")
    wqkv = reader.read_tensor_f32(p + "attention.wqkv.weight")
    wo = reader.read_tensor_f32(p + "attention.wo.weight")

    x_attn_c = attention_forward(x_bf16_cal, attn_norm, wqkv, wo, q_norm, k_norm, post_attn_norm, post_attn_res, cfg, layer_idx)
    x_attn_h = attention_forward(x_bf16_hold, attn_norm, wqkv, wo, q_norm, k_norm, post_attn_norm, post_attn_res, cfg, layer_idx)
    x_seq_attn_c = attention_forward(x_seq_cal, attn_norm, wqkv, wo, q_norm, k_norm, post_attn_norm, post_attn_res, cfg, layer_idx)
    x_seq_attn_h = attention_forward(x_seq_hold, attn_norm, wqkv, wo, q_norm, k_norm, post_attn_norm, post_attn_res, cfg, layer_idx)

    h_attn_2d = rms_norm(x_bf16_cal, attn_norm, eps=eps).reshape(-1, hid)
    imat_attn = np.mean(h_attn_2d * h_attn_2d, axis=0).astype(np.float32)

    attn_results: dict[str, Any] = {"BF16": eval_qa_summary(x_attn_c, x_attn_c, "non_routed", x_attn_h, x_attn_h)}
    for label, qtype in [("Q8_0", DS4Q_TYPE_Q8_0), ("Q4_K", DS4Q_TYPE_Q4_K)]:
        wqkv_q = fast_quant_dequant(wqkv, qtype, imat_attn if qtype == DS4Q_TYPE_Q4_K else None)
        wo_q = fast_quant_dequant(wo, qtype)
        cc = attention_forward(x_bf16_cal, attn_norm, wqkv_q, wo_q, q_norm, k_norm, post_attn_norm, post_attn_res, cfg, layer_idx)
        ch = attention_forward(x_bf16_hold, attn_norm, wqkv_q, wo_q, q_norm, k_norm, post_attn_norm, post_attn_res, cfg, layer_idx)
        attn_results[label] = eval_qa_summary(x_attn_c, cc, "non_routed", x_attn_h, ch)

    del wqkv, wo
    gc.collect()

    # --- Shared Expert (Axis 1) ---
    ffn_norm = reader.read_tensor_f32(p + "ffn_norm.weight")
    post_ffn_norm = reader.read_tensor_f32(p + "post_ffn_norm.weight")
    post_ffn_res = reader.read_tensor_f32(p + "post_ffn_residual.scale")
    s_norm = reader.read_tensor_f32(p + "feed_forward.shared_expert_output_norm.scale")
    s_up = reader.read_tensor_f32(p + "feed_forward.shared_up_proj")
    s_down = reader.read_tensor_f32(p + "feed_forward.shared_down_proj")

    fn_c = rms_norm(x_attn_c, ffn_norm, eps=eps).reshape(n_tok_c, hid)
    fn_h = rms_norm(x_attn_h, ffn_norm, eps=eps).reshape(n_tok_h, hid)
    fn_seq_c = rms_norm(x_seq_attn_c, ffn_norm, eps=eps).reshape(n_tok_c, hid)
    fn_seq_h = rms_norm(x_seq_attn_h, ffn_norm, eps=eps).reshape(n_tok_h, hid)

    def _shared_fwd(x2d: np.ndarray, up: np.ndarray, down: np.ndarray) -> np.ndarray:
        mid = relu2(x2d @ up.T)
        return rms_norm(mid @ down.T, s_norm, eps=eps)

    y_shared_c = _shared_fwd(fn_c, s_up, s_down)
    y_shared_h = _shared_fwd(fn_h, s_up, s_down)
    y_shared_seq_c = _shared_fwd(fn_seq_c, s_up, s_down)
    y_shared_seq_h = _shared_fwd(fn_seq_h, s_up, s_down)

    imat_s_up = np.mean(fn_c * fn_c, axis=0).astype(np.float32)
    mid_s_c = relu2(fn_c @ s_up.T)
    imat_s_down = np.mean(mid_s_c * mid_s_c, axis=0).astype(np.float32)
    del mid_s_c

    shared_results: dict[str, Any] = {"BF16": eval_qa_summary(y_shared_c, y_shared_c, "non_routed", y_shared_h, y_shared_h)}
    for label, qtype in [("Q8_0", DS4Q_TYPE_Q8_0), ("Q4_K", DS4Q_TYPE_Q4_K)]:
        su_q = fast_quant_dequant(s_up, qtype, imat_s_up if qtype == DS4Q_TYPE_Q4_K else None)
        sd_q = fast_quant_dequant(s_down, qtype, imat_s_down if qtype == DS4Q_TYPE_Q4_K else None)
        sc = _shared_fwd(fn_c, su_q, sd_q)
        sh = _shared_fwd(fn_h, su_q, sd_q)
        shared_results[label] = eval_qa_summary(y_shared_c, sc, "non_routed", y_shared_h, sh)

    del s_up, s_down
    gc.collect()

    # --- Router & Norm Scales ---
    gate_k = reader.read_tensor_f32(p + "feed_forward.gate_kernel")  # [hid, n_exp]
    r_bias = reader.read_tensor_f32(p + "feed_forward.router_bias")  # [n_exp]
    exp_norm = reader.read_tensor_f32(p + "feed_forward.expert_output_norm.scale")  # [n_exp, hid]

    fn_all = np.concatenate([fn_c, fn_h], axis=0)  # [N_tot, hid]
    topk_idx_all, topk_w_all, logits_all = sigmoid_topk_route(fn_all, gate_k, r_bias, top_k=top_k, scaling_factor=scale_factor)
    probs_all = 1.0 / (1.0 + np.exp(-np.clip(logits_all, -40.0, 40.0)))

    # Stratified probe tokens for REAM signature (64 cal tokens)
    n_probe = min(64, n_tok_c)
    probe_idx = np.linspace(0, n_tok_c - 1, n_probe, dtype=np.int64)
    fn_probe = fn_c[probe_idx]
    probs_probe = probs_all[probe_idx]  # [n_probe, n_exp]

    # Build routing map per expert for Pass 1
    routed_toks: list[list[int]] = [[] for _ in range(n_exp)]
    routed_ws: list[list[float]] = [[] for _ in range(n_exp)]
    for t in range(fn_all.shape[0]):
        for j in range(top_k):
            e = int(topk_idx_all[t, j])
            routed_toks[e].append(t)
            routed_ws[e].append(float(topk_w_all[t, j]))

    # --- Pass 1: BF16 Reference + ReLU^2 Sparsity + REAP Saliency + REAM Signature + imatrix ---
    t_p1 = time.time()
    y_moe_ref_all = np.zeros((fn_all.shape[0], hid), dtype=np.float32)
    reap_saliency = np.zeros(n_exp, dtype=np.float64)
    routed_counts = np.zeros(n_exp, dtype=np.int64)
    ream_sigs = np.zeros((n_exp, n_probe, hid), dtype=np.float16)

    inter_dim = reader.meta(p + "feed_forward.up_proj")[1][2]
    imat_up_all = np.ones((n_exp, hid), dtype=np.float32)
    imat_down_all = np.ones((n_exp, inter_dim), dtype=np.float32)

    tot_mid_elems = 0
    tot_zero = 0
    tot_lt1e4 = 0
    tot_lt1e2 = 0
    tot_blk32_zero = 0
    tot_blk32 = 0

    for e in range(n_exp):
        up_e = reader.read_expert_transposed_f32(p + "feed_forward.up_proj", e)      # [inter, hid]
        down_e = reader.read_expert_transposed_f32(p + "feed_forward.down_proj", e)  # [hid, inter]
        en_e = exp_norm[e]

        # REAM probe signature
        mid_p = relu2(fn_probe @ up_e.T)
        y_p = rms_norm(mid_p @ down_e.T, en_e, eps=eps)
        ream_sigs[e] = (probs_probe[:, e : e + 1] * y_p).astype(np.float16)

        t_list = routed_toks[e]
        if t_list:
            t_arr = np.asarray(t_list, dtype=np.int64)
            w_arr = np.asarray(routed_ws[e], dtype=np.float32)
            x_e = fn_all[t_arr]
            mid_e = relu2(x_e @ up_e.T)
            y_e = rms_norm(mid_e @ down_e.T, en_e, eps=eps)
            y_moe_ref_all[t_arr] += w_arr[:, None] * y_e

            # Cal-only stats for imatrix, REAP, sparsity
            cal_mask = t_arr < n_tok_c
            if np.any(cal_mask):
                xc_e = x_e[cal_mask]
                mc_e = mid_e[cal_mask]
                yc_e = y_e[cal_mask]
                wc_e = w_arr[cal_mask]
                routed_counts[e] = int(np.sum(cal_mask))
                reap_saliency[e] = float(np.sum(wc_e * np.linalg.norm(yc_e, axis=-1)))
                imat_up_all[e] = np.maximum(np.mean(xc_e * xc_e, axis=0), np.float32(1e-8))
                imat_down_all[e] = np.maximum(np.mean(mc_e * mc_e, axis=0), np.float32(1e-8))

                tot_mid_elems += mc_e.size
                tot_zero += int(np.sum(mc_e == 0.0))
                abs_m = np.abs(mc_e)
                tot_lt1e4 += int(np.sum(abs_m < 1e-4))
                tot_lt1e2 += int(np.sum(abs_m < 1e-2))
                nb32 = (mc_e.shape[1] // 32) * 32
                b32 = mc_e[:, :nb32].reshape(mc_e.shape[0], -1, 32)
                tot_blk32 += b32.shape[0] * b32.shape[1]
                tot_blk32_zero += int(np.sum(np.all(b32 == 0.0, axis=-1)))

    sparsity = {
        "frac_zero": round(tot_zero / max(tot_mid_elems, 1), 4),
        "frac_lt_1e4": round(tot_lt1e4 / max(tot_mid_elems, 1), 4),
        "frac_lt_1e2": round(tot_lt1e2 / max(tot_mid_elems, 1), 4),
        "block32_zero_frac": round(tot_blk32_zero / max(tot_blk32, 1), 4),
        "dead_experts_cal": int(np.sum(routed_counts == 0)),
    }

    # REAM 256x256 similarity matrix: S = 0.5 * S_gate + 0.5 * S_out
    g_vecs = gate_k.T.astype(np.float32)  # [E, hid]
    g_norm = g_vecs / np.maximum(np.linalg.norm(g_vecs, axis=1, keepdims=True), np.float32(1e-12))
    s_gate = g_norm @ g_norm.T

    sig_flat = ream_sigs.reshape(n_exp, -1).astype(np.float32)
    sig_norm = sig_flat / np.maximum(np.linalg.norm(sig_flat, axis=1, keepdims=True), np.float32(1e-12))
    s_out = sig_norm @ sig_norm.T
    sim_matrix = 0.5 * s_gate + 0.5 * s_out
    del ream_sigs, sig_flat, sig_norm
    gc.collect()
    print(f"[layer {layer_idx}] Pass 1 done in {time.time() - t_p1:.1f}s (dead={sparsity['dead_experts_cal']})", flush=True)

    y_moe_ref_c = y_moe_ref_all[:n_tok_c]
    y_moe_ref_h = y_moe_ref_all[n_tok_c:]

    def _full_ffn_out(x_a: np.ndarray, y_sh: np.ndarray, y_m: np.ndarray, bsz: int, seq: int) -> np.ndarray:
        tot = (y_sh + y_m).reshape(bsz, seq, hid)
        return x_a + rms_norm(tot, post_ffn_norm, eps=eps) * post_ffn_res

    y_full_ref_c = _full_ffn_out(x_attn_c, y_shared_c, y_moe_ref_c, bsz_c, seq_c)
    y_full_ref_h = _full_ffn_out(x_attn_h, y_shared_h, y_moe_ref_h, bsz_h, seq_h)

    # --- Pass 2: REAP at cuts [0, 20, 30, 40, 45, 50]% ---
    t_p2 = time.time()
    k_list = [max(top_k, min(n_exp, int(round(n_exp * (1.0 - c))))) for c in PRUNE_CUTS]
    reap_routes: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for k_keep in k_list:
        keep_idx = np.argsort(-reap_saliency, kind="stable")[:k_keep]
        mask = np.zeros(n_exp, dtype=bool)
        mask[keep_idx] = True
        reap_routes[k_keep] = sigmoid_topk_route(
            fn_all, gate_k, r_bias, top_k=top_k, scaling_factor=scale_factor, allowed_mask=mask
        )

    variants = ("BF16", "IQ2_Q2K", "IQ2_IQ2")
    reap_acc: dict[int, dict[str, np.ndarray]] = {
        k_keep: {v: np.zeros((fn_all.shape[0], hid), dtype=np.float32) for v in variants}
        for k_keep in k_list
    }

    # Build per-expert union of (k_keep, token_idx, weight)
    exp_jobs: list[dict[int, list[tuple[int, float]]]] = [{} for _ in range(n_exp)]
    for k_keep in k_list:
        t_idx, t_w, _ = reap_routes[k_keep]
        for t in range(fn_all.shape[0]):
            for j in range(top_k):
                e = int(t_idx[t, j])
                exp_jobs[e].setdefault(k_keep, []).append((t, float(t_w[t, j])))

    # Also cache quantized outputs for K=256 / active experts so Pass 3 can reuse singletons
    singleton_cache: dict[tuple[int, str], tuple[np.ndarray, np.ndarray]] = {}

    for e in range(n_exp):
        jobs_e = exp_jobs[e]
        if not jobs_e:
            continue
        uniq_toks = np.array(sorted({t for lst in jobs_e.values() for t, _ in lst}), dtype=np.int64)
        tok_to_local = {int(t): i for i, t in enumerate(uniq_toks)}
        x_e = fn_all[uniq_toks]

        up_e = reader.read_expert_transposed_f32(p + "feed_forward.up_proj", e)
        down_e = reader.read_expert_transposed_f32(p + "feed_forward.down_proj", e)
        en_e = exp_norm[e]

        up_iq2 = fast_quant_dequant(up_e, DS4Q_TYPE_IQ2_XXS, imat_up_all[e])
        down_q2k = fast_quant_dequant(down_e, DS4Q_TYPE_Q2_K, imat_down_all[e])
        down_iq2 = fast_quant_dequant(down_e, DS4Q_TYPE_IQ2_XXS, imat_down_all[e])

        y_bf16 = rms_norm(relu2(x_e @ up_e.T) @ down_e.T, en_e, eps=eps)
        mid_q = relu2(x_e @ up_iq2.T)
        y_iq2_q2k = rms_norm(mid_q @ down_q2k.T, en_e, eps=eps)
        y_iq2_iq2 = rms_norm(mid_q @ down_iq2.T, en_e, eps=eps)

        outs_e = {"BF16": y_bf16, "IQ2_Q2K": y_iq2_q2k, "IQ2_IQ2": y_iq2_iq2}
        for v_name, y_mat in outs_e.items():
            singleton_cache[(e, v_name)] = (uniq_toks, y_mat)

        for k_keep, pairs in jobs_e.items():
            ts = np.asarray([t for t, _ in pairs], dtype=np.int64)
            ws = np.asarray([w for _, w in pairs], dtype=np.float32)[:, None]
            locs = np.asarray([tok_to_local[int(t)] for t in ts], dtype=np.int64)
            for v_name, y_mat in outs_e.items():
                reap_acc[k_keep][v_name][ts] += ws * y_mat[locs]

    reap_results: dict[str, Any] = {}
    for cut, k_keep in zip(PRUNE_CUTS, k_list):
        cut_key = f"cut_{int(round(cut * 100)):02d}_K{k_keep}"
        reap_results[cut_key] = {}
        _, _, r_comp = reap_routes[k_keep]
        for v_name in variants:
            yc_m = reap_acc[k_keep][v_name][:n_tok_c]
            yh_m = reap_acc[k_keep][v_name][n_tok_c:]
            yc_f = _full_ffn_out(x_attn_c, y_shared_c, yc_m, bsz_c, seq_c)
            yh_f = _full_ffn_out(x_attn_h, y_shared_h, yh_m, bsz_h, seq_h)
            reap_results[cut_key][v_name] = {
                "full_ffn": eval_qa_summary(y_full_ref_c, yc_f, "moe", y_full_ref_h, yh_f, logits_all, r_comp),
                "routed_only": eval_qa_summary(y_moe_ref_c, yc_m, "moe", y_moe_ref_h, yh_m, logits_all, r_comp),
            }
    del reap_acc
    gc.collect()
    print(f"[layer {layer_idx}] Pass 2 (REAP) done in {time.time() - t_p2:.1f}s", flush=True)

    # --- Pass 3: REAM Sequenziale at cuts [20, 30, 40, 45, 50]% ---
    t_p3 = time.time()
    fn_seq_all = np.concatenate([fn_seq_c, fn_seq_h], axis=0)
    k_seq_target = max(top_k, min(n_exp, int(round(n_exp * (1.0 - seq_cut)))))
    x_seq_next_c = y_full_ref_c  # fallback
    x_seq_next_h = y_full_ref_h

    # Also compute BF16 reference on x_seq_attn for sequential drift comparison
    y_moe_seq_ref_all = np.zeros((fn_seq_all.shape[0], hid), dtype=np.float32)
    tidx_seq_ref, tw_seq_ref, _ = sigmoid_topk_route(fn_seq_all, gate_k, r_bias, top_k=top_k, scaling_factor=scale_factor)
    seq_ref_jobs: list[list[tuple[int, float]]] = [[] for _ in range(n_exp)]
    for t in range(fn_seq_all.shape[0]):
        for j in range(top_k):
            seq_ref_jobs[int(tidx_seq_ref[t, j])].append((t, float(tw_seq_ref[t, j])))
    for e in range(n_exp):
        if not seq_ref_jobs[e]:
            continue
        ts = np.asarray([t for t, _ in seq_ref_jobs[e]], dtype=np.int64)
        ws = np.asarray([w for _, w in seq_ref_jobs[e]], dtype=np.float32)[:, None]
        up_e = reader.read_expert_transposed_f32(p + "feed_forward.up_proj", e)
        down_e = reader.read_expert_transposed_f32(p + "feed_forward.down_proj", e)
        y_e = rms_norm(relu2(fn_seq_all[ts] @ up_e.T) @ down_e.T, exp_norm[e], eps=eps)
        y_moe_seq_ref_all[ts] += ws * y_e
    y_full_seq_ref_c = _full_ffn_out(x_seq_attn_c, y_shared_seq_c, y_moe_seq_ref_all[:n_tok_c], bsz_c, seq_c)
    y_full_seq_ref_h = _full_ffn_out(x_seq_attn_h, y_shared_seq_h, y_moe_seq_ref_all[n_tok_c:], bsz_h, seq_h)

    ream_results: dict[str, Any] = {}
    for cut, k_keep in zip(PRUNE_CUTS[1:], k_list[1:]):
        cut_key = f"cut_{int(round(cut * 100)):02d}_K{k_keep}"
        _, clusters = _ream_cluster(reap_saliency, sim_matrix, k_keep)

        # Saliency-weighted gate_kernel, router_bias, exp_norm per cluster
        c_gate = np.zeros((hid, k_keep), dtype=np.float32)
        c_bias = np.zeros(k_keep, dtype=np.float32)
        c_enorm = np.zeros((k_keep, hid), dtype=np.float32)
        c_ws: list[np.ndarray] = []
        for ci, members in enumerate(clusters):
            s_m = np.maximum(reap_saliency[members], 1e-12)
            w_m = (s_m / np.sum(s_m)).astype(np.float32)
            c_ws.append(w_m)
            c_gate[:, ci] = np.sum(gate_k[:, members] * w_m[None, :], axis=1)
            c_bias[ci] = float(np.sum(r_bias[members] * w_m))
            c_enorm[ci] = np.sum(exp_norm[members] * w_m[:, None], axis=0)

        tidx_bf16, tw_bf16, r_bf16 = sigmoid_topk_route(fn_all, c_gate, c_bias, top_k=top_k, scaling_factor=scale_factor)
        tidx_seq, tw_seq, r_seq = sigmoid_topk_route(fn_seq_all, c_gate, c_bias, top_k=top_k, scaling_factor=scale_factor)

        acc_bf16 = {v: np.zeros((fn_all.shape[0], hid), dtype=np.float32) for v in variants}
        acc_seq = {v: np.zeros((fn_seq_all.shape[0], hid), dtype=np.float32) for v in variants}

        jobs_bf16: list[list[tuple[int, float]]] = [[] for _ in range(k_keep)]
        jobs_seq: list[list[tuple[int, float]]] = [[] for _ in range(k_keep)]
        for t in range(fn_all.shape[0]):
            for j in range(top_k):
                jobs_bf16[int(tidx_bf16[t, j])].append((t, float(tw_bf16[t, j])))
                jobs_seq[int(tidx_seq[t, j])].append((t, float(tw_seq[t, j])))

        for ci, members in enumerate(clusters):
            if not jobs_bf16[ci] and not jobs_seq[ci]:
                continue
            ts_b = np.asarray([t for t, _ in jobs_bf16[ci]], dtype=np.int64) if jobs_bf16[ci] else np.empty(0, dtype=np.int64)
            ws_b = np.asarray([w for _, w in jobs_bf16[ci]], dtype=np.float32)[:, None] if jobs_bf16[ci] else None
            ts_s = np.asarray([t for t, _ in jobs_seq[ci]], dtype=np.int64) if jobs_seq[ci] else np.empty(0, dtype=np.int64)
            ws_s = np.asarray([w for _, w in jobs_seq[ci]], dtype=np.float32)[:, None] if jobs_seq[ci] else None

            # Check if singleton and all ts_b are in singleton_cache
            reused_b = False
            if len(members) == 1 and len(ts_b) > 0:
                e0 = members[0]
                if (e0, "BF16") in singleton_cache:
                    cached_toks, _ = singleton_cache[(e0, "BF16")]
                    tok_map = {int(t): idx for idx, t in enumerate(cached_toks)}
                    if all(int(t) in tok_map for t in ts_b):
                        locs = np.asarray([tok_map[int(t)] for t in ts_b], dtype=np.int64)
                        for v_name in variants:
                            _, y_c = singleton_cache[(e0, v_name)]
                            acc_bf16[v_name][ts_b] += ws_b * y_c[locs]
                        reused_b = True

            if reused_b and len(ts_s) == 0:
                continue

            # Merge experts (for len==1 this just reads 1 expert)
            w_m = c_ws[ci]
            up_m = np.zeros((inter_dim, hid), dtype=np.float32)
            down_m = np.zeros((hid, inter_dim), dtype=np.float32)
            imat_u_m = np.zeros(hid, dtype=np.float32)
            imat_d_m = np.zeros(inter_dim, dtype=np.float32)
            for mi, e_id in enumerate(members):
                wm = np.float32(w_m[mi])
                up_m += wm * reader.read_expert_transposed_f32(p + "feed_forward.up_proj", e_id)
                down_m += wm * reader.read_expert_transposed_f32(p + "feed_forward.down_proj", e_id)
                imat_u_m += wm * imat_up_all[e_id]
                imat_d_m += wm * imat_down_all[e_id]

            up_iq2 = fast_quant_dequant(up_m, DS4Q_TYPE_IQ2_XXS, imat_u_m)
            down_q2k = fast_quant_dequant(down_m, DS4Q_TYPE_Q2_K, imat_d_m)
            down_iq2 = fast_quant_dequant(down_m, DS4Q_TYPE_IQ2_XXS, imat_d_m)
            en_c = c_enorm[ci]

            def _eval_and_acc(x_in: np.ndarray, ts: np.ndarray, ws: np.ndarray | None, acc: dict[str, np.ndarray]) -> None:
                if len(ts) == 0 or ws is None:
                    return
                xe = x_in[ts]
                acc["BF16"][ts] += ws * rms_norm(relu2(xe @ up_m.T) @ down_m.T, en_c, eps=eps)
                mq = relu2(xe @ up_iq2.T)
                acc["IQ2_Q2K"][ts] += ws * rms_norm(mq @ down_q2k.T, en_c, eps=eps)
                acc["IQ2_IQ2"][ts] += ws * rms_norm(mq @ down_iq2.T, en_c, eps=eps)

            if not reused_b:
                _eval_and_acc(fn_all, ts_b, ws_b, acc_bf16)
            _eval_and_acc(fn_seq_all, ts_s, ws_s, acc_seq)

        ream_results[cut_key] = {}
        for v_name in variants:
            ybc_m = acc_bf16[v_name][:n_tok_c]
            ybh_m = acc_bf16[v_name][n_tok_c:]
            ybc_f = _full_ffn_out(x_attn_c, y_shared_c, ybc_m, bsz_c, seq_c)
            ybh_f = _full_ffn_out(x_attn_h, y_shared_h, ybh_m, bsz_h, seq_h)

            ysc_m = acc_seq[v_name][:n_tok_c]
            ysh_m = acc_seq[v_name][n_tok_c:]
            ysc_f = _full_ffn_out(x_seq_attn_c, y_shared_seq_c, ysc_m, bsz_c, seq_c)
            ysh_f = _full_ffn_out(x_seq_attn_h, y_shared_seq_h, ysh_m, bsz_h, seq_h)

            ream_results[cut_key][v_name] = {
                "direct_full_ffn": eval_qa_summary(y_full_ref_c, ybc_f, "moe", y_full_ref_h, ybh_f),
                "direct_routed_only": eval_qa_summary(y_moe_ref_c, ybc_m, "moe", y_moe_ref_h, ybh_m),
                "seq_vs_seqref_full_ffn": eval_qa_summary(y_full_seq_ref_c, ysc_f, "moe", y_full_seq_ref_h, ysh_f),
                "seq_vs_bf16ref_full_ffn": eval_qa_summary(y_full_ref_c, ysc_f, "moe", y_full_ref_h, ysh_f),
            }
            if k_keep == k_seq_target and v_name == "IQ2_IQ2":
                x_seq_next_c = ysc_f
                x_seq_next_h = ysh_f

    del singleton_cache
    gc.collect()
    print(f"[layer {layer_idx}] Pass 3 (REAM) done in {time.time() - t_p3:.1f}s", flush=True)

    res = {
        "shard": f"layer_{layer_idx:02d}",
        "layer_idx": layer_idx,
        "seq_cut": seq_cut,
        "elapsed_s": round(time.time() - t0, 2),
        "attention": attn_results,
        "shared_expert": shared_results,
        "relu2_sparsity": sparsity,
        "reap": reap_results,
        "ream": ream_results,
    }
    return res, y_full_ref_c, y_full_ref_h, x_seq_next_c, x_seq_next_h


# ---------------------------------------------------------------------------
# Synthetic Mini-Ergo 6-Shard Generator (for --mode synthetic)
# ---------------------------------------------------------------------------


def _f32_to_bf16_u16(arr: np.ndarray) -> np.ndarray:
    u32 = np.ascontiguousarray(arr, dtype=np.float32).view(np.uint32)
    bias = ((u32 >> 16) & np.uint32(1)) + np.uint32(0x7FFF)
    return ((u32 + bias) >> 16).astype(np.uint16)


def _write_safetensors(path: Path, tensors: dict[str, tuple[str, np.ndarray]]) -> None:
    """Write minimal `.safetensors` file from `{name: (dtype_str, np_array)}`."""
    header: dict[str, Any] = {}
    chunks: list[bytes] = []
    offset = 0
    for name, (dt, arr) in tensors.items():
        if dt == "F32":
            raw = np.ascontiguousarray(arr, dtype=np.float32).tobytes()
        elif dt == "BF16":
            raw = _f32_to_bf16_u16(arr).tobytes()
        else:
            raise ValueError(dt)
        header[name] = {
            "dtype": dt,
            "shape": list(arr.shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        chunks.append(raw)
        offset += len(raw)
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (8 - (len(hdr_bytes) % 8)) % 8
    hdr_bytes += b" " * pad
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        for ch in chunks:
            f.write(ch)


def generate_synthetic_shards(out_dir: Path) -> tuple[dict[str, Any], dict[str, Path]]:
    """Generate 6 mini-Ergo `.safetensors` shards (dim=256, inter=256, E=16 or 256) for end-to-end test."""
    rng = np.random.default_rng(42)
    cfg = {
        "vocab_size": 1024,
        "hidden_size": 256,
        "intermediate_size": 256,
        "moe_intermediate_size": 256,
        "first_dense_intermediate_size": 512,
        "shared_intermediate_size": 256,
        "num_attention_heads": 8,
        "num_key_value_heads": 2,
        "head_dim": 32,
        "num_experts": 32,
        "num_experts_per_tok": 8,
        "moe_routed_scaling_factor": 2.8284271247461903,
        "rms_norm_eps": 1e-12,
        "rope_theta": 1_000_000.0,
        "local_attention_window": 512,
        "global_attention_every_n_layers": 4,
    }
    hid = cfg["hidden_size"]
    vocab = cfg["vocab_size"]
    n_exp = cfg["num_experts"]
    inter = cfg["moe_intermediate_size"]
    qkv_out = (cfg["num_attention_heads"] + 2 * cfg["num_key_value_heads"]) * cfg["head_dim"]

    paths: dict[str, Path] = {}
    p1 = out_dir / "model-00001-of-00065.safetensors"
    _write_safetensors(
        p1,
        {
            "tok_embeddings.weight": ("F32", rng.normal(0, 0.02, (vocab, hid)).astype(np.float32)),
            "output.weight": ("BF16", rng.normal(0, 0.02, (vocab, hid)).astype(np.float32)),
            "norm.weight": ("F32", np.ones(hid, dtype=np.float32)),
        },
    )
    paths["emb_lm_head"] = p1

    def _attn_tensors(lidx: int) -> dict[str, tuple[str, np.ndarray]]:
        px = f"layers.{lidx}."
        return {
            px + "attention.wqkv.weight": ("BF16", rng.normal(0, 0.02, (qkv_out, hid)).astype(np.float32)),
            px + "attention.wo.weight": ("BF16", rng.normal(0, 0.02, (hid, hid)).astype(np.float32)),
            px + "attention.q_norm.weight": ("F32", np.ones(cfg["head_dim"], dtype=np.float32)),
            px + "attention.k_norm.weight": ("F32", np.ones(cfg["head_dim"], dtype=np.float32)),
            px + "attention_norm.weight": ("F32", np.ones(hid, dtype=np.float32)),
            px + "post_attention_norm.weight": ("F32", np.ones(hid, dtype=np.float32)),
            px + "post_attention_residual.scale": ("F32", np.ones(hid, dtype=np.float32)),
            px + "ffn_norm.weight": ("F32", np.ones(hid, dtype=np.float32)),
            px + "post_ffn_norm.weight": ("F32", np.ones(hid, dtype=np.float32)),
            px + "post_ffn_residual.scale": ("F32", np.ones(hid, dtype=np.float32)),
        }

    p2 = out_dir / "model-00002-of-00065.safetensors"
    d_inter = cfg["first_dense_intermediate_size"]
    t_l0 = _attn_tensors(0)
    t_l0["layers.0.feed_forward.up.weight"] = ("BF16", rng.normal(0, 0.02, (d_inter, hid)).astype(np.float32))
    t_l0["layers.0.feed_forward.down.weight"] = ("BF16", rng.normal(0, 0.02, (hid, d_inter)).astype(np.float32))
    _write_safetensors(p2, t_l0)
    paths["layer_00"] = p2

    for s_info in REAL_SHARDS[2:]:
        lidx = int(s_info["layer_idx"])
        px = f"layers.{lidx}."
        t_moe = _attn_tensors(lidx)
        t_moe[px + "feed_forward.shared_up_proj"] = ("BF16", rng.normal(0, 0.02, (hid, hid)).astype(np.float32))
        t_moe[px + "feed_forward.shared_down_proj"] = ("BF16", rng.normal(0, 0.02, (hid, hid)).astype(np.float32))
        t_moe[px + "feed_forward.shared_expert_output_norm.scale"] = ("F32", np.ones(hid, dtype=np.float32))
        t_moe[px + "feed_forward.gate_kernel"] = ("BF16", rng.normal(0, 0.05, (hid, n_exp)).astype(np.float32))
        t_moe[px + "feed_forward.router_bias"] = ("F32", np.linspace(0.3, -0.3, n_exp, dtype=np.float32))
        t_moe[px + "feed_forward.expert_output_norm.scale"] = ("F32", np.ones((n_exp, hid), dtype=np.float32))
        t_moe[px + "feed_forward.up_proj"] = ("BF16", rng.normal(0, 0.02, (n_exp, hid, inter)).astype(np.float32))
        t_moe[px + "feed_forward.down_proj"] = ("BF16", rng.normal(0, 0.02, (n_exp, inter, hid)).astype(np.float32))
        sp = out_dir / s_info["filename"]
        _write_safetensors(sp, t_moe)
        paths[s_info["id"]] = sp

    return cfg, paths


# ---------------------------------------------------------------------------
# Main Streaming Runner
# ---------------------------------------------------------------------------


def run_tournament(args: argparse.Namespace) -> dict[str, Any]:
    ensure_libfastquants()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(args.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    if args.mode == "synthetic":
        syn_dir = Path(args.synthetic_dir) if args.synthetic_dir else Path(tempfile.mkdtemp(prefix="ergo_syn_"))
        cfg, syn_paths = generate_synthetic_shards(syn_dir)
        cal_ids, hold_ids, tok_backend = build_real_or_synthetic_batches(
            None, args.n_cal_tokens, args.n_hold_tokens, args.seq_len, vocab_size_fallback=cfg["vocab_size"]
        )
    else:
        cfg_path = REPO_ROOT / "audit" / "config.json"
        with open(cfg_path, "r", encoding="utf-8") as f:
            cfg = json.load(f)
        tok_path = cache_dir / "tokenizer.json"
        cal_ids, hold_ids, tok_backend = build_real_or_synthetic_batches(
            tok_path, args.n_cal_tokens, args.n_hold_tokens, args.seq_len
        )
        syn_paths = {}

    summary: dict[str, Any] = {
        "mode": args.mode,
        "tokenizer_backend": tok_backend,
        "n_cal_tokens": int(cal_ids.size),
        "n_hold_tokens": int(hold_ids.size),
        "seq_len": int(args.seq_len),
        "shards": {},
    }

    x_bf16_c: np.ndarray | None = None
    x_bf16_h: np.ndarray | None = None
    x_seq_c: np.ndarray | None = None
    x_seq_h: np.ndarray | None = None

    act_dir = out_dir / "activations"
    act_dir.mkdir(parents=True, exist_ok=True)

    for s_info in REAL_SHARDS:
        sid = s_info["id"]
        ckpt_path = out_dir / f"{sid}.json"
        act_path = act_dir / f"{sid}_acts.npz"

        if ckpt_path.exists() and act_path.exists() and not args.force:
            print(f"[resume] Skipping completed shard {sid}", flush=True)
            with open(ckpt_path, "r", encoding="utf-8") as f:
                summary["shards"][sid] = json.load(f)
            npz = np.load(act_path)
            x_bf16_c = npz["x_bf16_c"]
            x_bf16_h = npz["x_bf16_h"]
            if "x_seq_c" in npz:
                x_seq_c = npz["x_seq_c"]
                x_seq_h = npz["x_seq_h"]
            else:
                x_seq_c = x_bf16_c
                x_seq_h = x_bf16_h
            continue

        if args.mode == "synthetic":
            shard_path = syn_paths[sid]
            should_delete = not args.keep_cache
        else:
            shard_path = cache_dir / s_info["filename"]
            should_delete = not args.keep_cache
            if not shard_path.exists():
                download_shard_range(args.hf_repo, s_info["filename"], shard_path, threads=args.threads)

        try:
            with SafetensorsMmap(shard_path) as reader:
                kind = s_info["kind"]
                if kind == "emb_lm_head":
                    res, x_bf16_c, x_bf16_h = evaluate_emb_lm_head(reader, cal_ids, hold_ids, cfg)
                    x_seq_c, x_seq_h = x_bf16_c, x_bf16_h
                elif kind == "dense":
                    assert x_bf16_c is not None and x_bf16_h is not None
                    res, x_bf16_c, x_bf16_h = evaluate_dense_layer0(reader, x_bf16_c, x_bf16_h, cfg)
                    x_seq_c, x_seq_h = x_bf16_c, x_bf16_h
                else:
                    assert x_bf16_c is not None and x_bf16_h is not None
                    assert x_seq_c is not None and x_seq_h is not None
                    # Match RMS scale when jumping skipped layers (1 -> 20 -> 40 -> 63)
                    x_seq_c = _match_rms(x_seq_c, float(np.sqrt(np.mean(x_bf16_c**2))))
                    x_seq_h = _match_rms(x_seq_h, float(np.sqrt(np.mean(x_bf16_h**2))))
                    res, x_bf16_c, x_bf16_h, x_seq_c, x_seq_h = evaluate_moe_layer(
                        reader,
                        int(s_info["layer_idx"]),
                        x_bf16_c,
                        x_bf16_h,
                        x_seq_c,
                        x_seq_h,
                        cfg,
                        float(s_info["seq_cut"]),
                    )
        finally:
            if should_delete and shard_path.exists():
                shard_path.unlink()
                print(f"[cleanup] Deleted {shard_path}", flush=True)

        summary["shards"][sid] = res
        with open(ckpt_path, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2)
        np.savez(act_path, x_bf16_c=x_bf16_c, x_bf16_h=x_bf16_h, x_seq_c=x_seq_c, x_seq_h=x_seq_h)
        gc.collect()

    summary_path = out_dir / "tournament_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"[done] Saved summary to {summary_path}", flush=True)
    return summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Streaming C-OpenMP + mmap Ergo-bf16 Phase 2 tournament")
    ap.add_argument("--mode", choices=["synthetic", "real"], default="synthetic")
    ap.add_argument("--hf-repo", default="Amazon-FMR/Ergo-bf16")
    ap.add_argument("--cache-dir", default=str(DEFAULT_CACHE_DIR))
    ap.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    ap.add_argument("--synthetic-dir", default="")
    ap.add_argument("--n-cal-tokens", type=int, default=512)
    ap.add_argument("--n-hold-tokens", type=int, default=256)
    ap.add_argument("--seq-len", type=int, default=64)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--keep-cache", action="store_true")
    ap.add_argument("--force", action="store_true")
    return ap.parse_args(argv)


if __name__ == "__main__":
    run_tournament(parse_args())
