#!/usr/bin/env python3
"""Phase 4 resumable GPU streaming pipeline for Amazon Ergo 1.1T (Candidate G + D013).

Implements:
1. Zero-disk RAM HTTP Range safetensors streamer (RemoteSafetensorsShard + SyntheticShardProvider).
2. Exact Ergo CUDA forward pass (rms_norm, ergo_mix, relu2, apply_interleaved_rope,
   attention_forward with SWA 3:1, sigmoid_topk_route) matching D007 / a100_tournament.py.
3. Stage 1 (--stage pass1): Resumable BF16 routing entropy profiling + SPARE allocation.
4. Stage 2 (--stage ewu-test): Fast local EWU + Token Rarity Weighting ablation on sample central layers.
5. Stage 3 (--stage pass2): Resumable 64-layer sequential GGUF assembly with damped imatrix,
   GPU packing via assembler.gpu_quant_pack.pack_tensor, and atomic GGUF finalization.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import sys
import threading
import time
from typing import Any, Callable, Dict, Iterable, List, Optional, Protocol, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

_LAB_ROOT = Path(__file__).resolve().parent.parent
if str(_LAB_ROOT) not in sys.path:
    sys.path.insert(0, str(_LAB_ROOT))

from assembler.build_compact_gguf import (  # noqa: E402
    ALIGNMENT,
    DEFAULT_CONFIG_PATH,
    GGUF_UINT32,
    LayerSpec,
    QTYPE_IDS,
    Recipe,
    TensorPlan,
    align,
    array_record,
    build_gguf_header,
    build_layout,
    build_metadata_records,
    make_synthetic_tokenizer,
)
from qa.calibration_data import build_phase4_token_batches  # noqa: E402

HF_REPO = "Amazon-FMR/Ergo-bf16"
HF_REVISION = "main"
HF_TOKEN_PATH = Path("/root/.cache/huggingface/token")
DEFAULT_CHUNK_BYTES = 16 * 1024 * 1024  # 16 MB
DEFAULT_HEADER_PREFETCH_BYTES = 65536
MIN_FREE_DISK_GB = 5.0

_SAFETENSORS_DTYPE_MAP: dict[str, tuple[torch.dtype, int]] = {
    "BF16": (torch.bfloat16, 2),
    "F16": (torch.float16, 2),
    "F32": (torch.float32, 4),
    "I32": (torch.int32, 4),
    "I64": (torch.int64, 8),
    "U8": (torch.uint8, 1),
}


def _get_pack_tensor() -> Callable[..., tuple[bytes, torch.Tensor | None]]:
    """Lazy import of GPU GGUF packer so module loads even before gpu_quant_pack is imported."""
    from assembler.gpu_quant_pack import pack_tensor

    return pack_tensor


# ---------------------------------------------------------------------------
# System / Disk / RAM Utilities
# ---------------------------------------------------------------------------


def get_tmp_free_gb(path: Path | str = "/tmp") -> float:
    p = Path(path)
    target = p if p.exists() else p.parent
    usage = shutil.disk_usage(target)
    return float(usage.free) / (1024.0**3)


def get_ram_available_gb() -> float:
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as fp:
            for line in fp:
                if line.startswith("MemAvailable:"):
                    kb = int(line.split()[1])
                    return float(kb) / (1024.0**2)
    except OSError:
        pass
    return -1.0


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp.replace(path)


def _atomic_torch_save(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def _read_hf_token(token: str | None = None) -> str | None:
    if token:
        return token.strip()
    env_tok = os.environ.get("HF_TOKEN")
    if env_tok:
        return env_tok.strip()
    if HF_TOKEN_PATH.is_file():
        return HF_TOKEN_PATH.read_text(encoding="utf-8").strip() or None
    return None


# ---------------------------------------------------------------------------
# 1. Zero-Disk RAM HTTP Range Safetensors Streamer
# ---------------------------------------------------------------------------


class ShardProvider(Protocol):
    """Protocol for zero-disk tensor and expert-slice streaming."""

    def has_tensor(self, name: str) -> bool: ...

    def tensor_names(self) -> list[str]: ...

    def fetch_tensor(self, name: str, n_threads: int = 32) -> torch.Tensor: ...

    def fetch_expert_slices(
        self,
        up_name: str,
        down_name: str,
        expert_indices: Sequence[int],
        n_threads: int = 32,
    ) -> tuple[dict[int, torch.Tensor], dict[int, torch.Tensor]]: ...


class RemoteSafetensorsShard:
    """Zero-disk HTTP Range streamer for a single remote HuggingFace safetensors shard."""

    def __init__(
        self,
        url: str,
        token: str | None = None,
        pool_size: int = 48,
        chunk_bytes: int = DEFAULT_CHUNK_BYTES,
        timeout: tuple[float, float] = (15.0, 120.0),
        max_retries: int = 6,
    ) -> None:
        import requests
        from requests.adapters import HTTPAdapter

        self.url = url
        self._token = _read_hf_token(token)
        self.chunk_bytes = int(chunk_bytes)
        self.timeout = timeout
        self.max_retries = int(max_retries)
        self._lock = threading.Lock()

        self.session = requests.Session()
        adapter = HTTPAdapter(pool_connections=pool_size, pool_maxsize=pool_size)
        self.session.mount("https://", adapter)
        self.session.mount("http://", adapter)
        self.session.headers.update({"User-Agent": "ergo-compact-lab/phase4"})

        self._resolved_url: str | None = None
        self._header: dict[str, Any] | None = None
        self._data_offset: int = 0

    def _auth_headers(self, target_url: str) -> dict[str, str]:
        if self._token and ("huggingface.co" in target_url or target_url == self.url):
            return {"Authorization": f"Bearer {self._token}"}
        return {}

    def _resolve_url(self, force: bool = False) -> str:
        with self._lock:
            if self._resolved_url is not None and not force:
                return self._resolved_url
            headers = self._auth_headers(self.url)
            last_exc: Exception | None = None
            for attempt in range(self.max_retries):
                try:
                    resp = self.session.head(
                        self.url,
                        headers=headers,
                        allow_redirects=True,
                        timeout=self.timeout,
                    )
                    if resp.status_code in (429, 500, 502, 503, 504):
                        time.sleep(min(30.0, 0.5 * (2**attempt)))
                        continue
                    resp.raise_for_status()
                    self._resolved_url = resp.url
                    return self._resolved_url
                except Exception as exc:
                    last_exc = exc
                    time.sleep(min(30.0, 0.5 * (2**attempt)))
            raise RuntimeError(f"Failed to resolve shard URL {self.url}: {last_exc}")

    def _range_get(self, start: int, end_inclusive: int, allow_short: bool = False) -> bytes:
        target = self._resolve_url(force=False)
        range_hdr = f"bytes={start}-{end_inclusive}"
        last_exc: Exception | None = None
        for attempt in range(self.max_retries):
            headers = {"Range": range_hdr, **self._auth_headers(target)}
            try:
                resp = self.session.get(target, headers=headers, timeout=self.timeout)
                if resp.status_code in (401, 403):
                    target = self._resolve_url(force=True)
                    continue
                if resp.status_code in (429, 500, 502, 503, 504):
                    time.sleep(min(30.0, 0.5 * (2**attempt)))
                    continue
                if resp.status_code not in (200, 206):
                    resp.raise_for_status()
                data = resp.content
                expected = end_inclusive - start + 1
                if resp.status_code == 200:
                    data = data[start : end_inclusive + 1]
                if len(data) == 0 or (not allow_short and len(data) != expected):
                    raise IOError(f"Range {range_hdr} returned {len(data)} bytes, expected {expected}")
                return data
            except Exception as exc:
                last_exc = exc
                time.sleep(min(30.0, 0.5 * (2**attempt)))
        raise RuntimeError(f"Failed HTTP Range GET {range_hdr} on {self.url}: {last_exc}")

    def _ensure_header(self) -> tuple[dict[str, Any], int]:
        with self._lock:
            if self._header is not None:
                return self._header, self._data_offset
        prefetch = self._range_get(0, DEFAULT_HEADER_PREFETCH_BYTES - 1, allow_short=True)
        header_len = int.from_bytes(prefetch[:8], byteorder="little", signed=False)
        data_offset = 8 + header_len
        if data_offset > len(prefetch):
            rest = self._range_get(len(prefetch), data_offset - 1)
            header_bytes = prefetch[8:] + rest
        else:
            header_bytes = prefetch[8:data_offset]
        parsed = json.loads(header_bytes.decode("utf-8"))
        with self._lock:
            self._header = parsed
            self._data_offset = data_offset
            return self._header, self._data_offset

    def has_tensor(self, name: str) -> bool:
        hdr, _ = self._ensure_header()
        return name in hdr and name != "__metadata__"

    def tensor_names(self) -> list[str]:
        hdr, _ = self._ensure_header()
        return [k for k in hdr.keys() if k != "__metadata__"]

    def _download_into_tensor(
        self,
        out: torch.Tensor,
        file_start: int,
        file_end: int,
        n_threads: int,
    ) -> None:
        total_bytes = file_end - file_start
        if total_bytes <= 0:
            return
        flat_u8 = out.reshape(-1).view(torch.uint8).numpy()
        if len(flat_u8) != total_bytes:
            raise ValueError(f"Buffer size {len(flat_u8)} != byte range {total_bytes}")

        chunks: list[tuple[int, int, int]] = []
        rel = 0
        while rel < total_bytes:
            c_len = min(self.chunk_bytes, total_bytes - rel)
            chunks.append((rel, file_start + rel, file_start + rel + c_len - 1))
            rel += c_len

        if len(chunks) == 1 or n_threads <= 1:
            for dst_off, s_b, e_b in chunks:
                raw = self._range_get(s_b, e_b)
                flat_u8[dst_off : dst_off + len(raw)] = np.frombuffer(raw, dtype=np.uint8)
            return

        with ThreadPoolExecutor(max_workers=min(n_threads, len(chunks))) as pool:
            futs = {pool.submit(self._range_get, s_b, e_b): dst_off for dst_off, s_b, e_b in chunks}
            for fut in as_completed(futs):
                dst_off = futs[fut]
                raw = fut.result()
                flat_u8[dst_off : dst_off + len(raw)] = np.frombuffer(raw, dtype=np.uint8)

    def fetch_tensor(self, name: str, n_threads: int = 32) -> torch.Tensor:
        hdr, data_offset = self._ensure_header()
        if name not in hdr:
            raise KeyError(f"Tensor {name!r} not found in shard {self.url}")
        meta = hdr[name]
        dtype_str = meta["dtype"]
        if dtype_str not in _SAFETENSORS_DTYPE_MAP:
            raise ValueError(f"Unsupported safetensors dtype {dtype_str!r} for {name}")
        torch_dtype, elem_bytes = _SAFETENSORS_DTYPE_MAP[dtype_str]
        shape = tuple(int(d) for d in meta["shape"])
        start_rel, end_rel = int(meta["data_offsets"][0]), int(meta["data_offsets"][1])
        expected_bytes = int(math.prod(shape)) * elem_bytes
        if end_rel - start_rel != expected_bytes:
            raise ValueError(f"Tensor {name} byte size mismatch: {end_rel - start_rel} vs {expected_bytes}")

        out = torch.empty(shape, dtype=torch_dtype, device="cpu")
        self._download_into_tensor(out, data_offset + start_rel, data_offset + end_rel, n_threads=n_threads)
        return out

    def fetch_expert_slices(
        self,
        up_name: str,
        down_name: str,
        expert_indices: Sequence[int],
        n_threads: int = 32,
    ) -> tuple[dict[int, torch.Tensor], dict[int, torch.Tensor]]:
        hdr, data_offset = self._ensure_header()
        indices = sorted({int(e) for e in expert_indices})
        up_out: dict[int, torch.Tensor] = {}
        down_out: dict[int, torch.Tensor] = {}
        if not indices:
            return up_out, down_out

        tasks: list[tuple[torch.Tensor, int, int, int]] = []
        for t_name, target_dict in ((up_name, up_out), (down_name, down_out)):
            meta = hdr[t_name]
            dtype_str = meta["dtype"]
            torch_dtype, elem_bytes = _SAFETENSORS_DTYPE_MAP[dtype_str]
            shape = tuple(int(d) for d in meta["shape"])
            if len(shape) != 3:
                raise ValueError(f"Expected 3D expert tensor for {t_name}, got {shape}")
            n_exp, d1, d2 = shape
            exp_bytes = d1 * d2 * elem_bytes
            base_off = data_offset + int(meta["data_offsets"][0])

            for e in indices:
                if e < 0 or e >= n_exp:
                    raise IndexError(f"Expert index {e} out of bounds [0, {n_exp}) for {t_name}")
                t_slice = torch.empty((d1, d2), dtype=torch_dtype, device="cpu")
                target_dict[e] = t_slice
                f_start = base_off + e * exp_bytes
                rel = 0
                while rel < exp_bytes:
                    c_len = min(self.chunk_bytes, exp_bytes - rel)
                    tasks.append((t_slice, rel, f_start + rel, f_start + rel + c_len - 1))
                    rel += c_len

        with ThreadPoolExecutor(max_workers=min(max(1, n_threads), len(tasks))) as pool:
            futs = {
                pool.submit(self._range_get, s_b, e_b): (t_slice, dst_off)
                for t_slice, dst_off, s_b, e_b in tasks
            }
            for fut in as_completed(futs):
                t_slice, dst_off = futs[fut]
                raw = fut.result()
                flat_u8 = t_slice.reshape(-1).view(torch.uint8).numpy()
                flat_u8[dst_off : dst_off + len(raw)] = np.frombuffer(raw, dtype=np.uint8)

        return up_out, down_out


class RemoteErgoShardProvider:
    """Maps Ergo stage (-1 for emb/lm_head, 0..N-1 for layers) to RemoteSafetensorsShard."""

    def __init__(
        self,
        repo_id: str = HF_REPO,
        revision: str = HF_REVISION,
        num_layers: int = 64,
        token: str | None = None,
    ) -> None:
        self.repo_id = repo_id
        self.revision = revision
        self.num_layers = num_layers
        self.token = token
        self.real_ergo_orientation: bool = True
        self._shards: dict[int, RemoteSafetensorsShard] = {}

    def shard_for_stage(self, stage_idx: int) -> RemoteSafetensorsShard:
        if stage_idx not in self._shards:
            # model-00001-of-00065.safetensors -> emb_lm_head (-1)
            # model-00002-of-00065.safetensors -> layer 0
            # model-00065-of-00065.safetensors -> layer 63
            total_shards = self.num_layers + 1
            shard_num = 1 if stage_idx < 0 else stage_idx + 2
            fname = f"model-{shard_num:05d}-of-{total_shards:05d}.safetensors"
            url = f"https://huggingface.co/{self.repo_id}/resolve/{self.revision}/{fname}"
            self._shards[stage_idx] = RemoteSafetensorsShard(url=url, token=self.token)
        return self._shards[stage_idx]


class SyntheticShardProvider:
    """In-memory deterministic synthetic Ergo shard provider for fast CPU/GPU unit tests.

    Produces weights in the exact real Ergo safetensors orientation:
    - wqkv: [out, in], wo: [out, in]
    - gate_kernel: [hid, E]
    - up_proj: [E, hid, mid], down_proj: [E, mid, hid]
    - shared_up_proj: [hid, shared], shared_down_proj: [shared, hid]
    """

    def __init__(self, config: dict[str, Any], seed: int = 42, real_ergo_orientation: bool = True) -> None:
        self.config = config
        self.seed = seed
        self.real_ergo_orientation = real_ergo_orientation
        self._cache: dict[int, dict[str, torch.Tensor]] = {}

    def _build_stage(self, stage_idx: int) -> dict[str, torch.Tensor]:
        if stage_idx in self._cache:
            return self._cache[stage_idx]

        cfg = self.config
        dim = int(cfg["hidden_size"])
        head = int(cfg["head_dim"])
        vocab = int(cfg["vocab_size"])
        nq = int(cfg["num_attention_heads"])
        nkv = int(cfg["num_key_value_heads"])
        dense_mid = int(cfg["first_dense_intermediate_size"])
        shared = int(cfg["shared_intermediate_size"])
        mid = int(cfg["moe_intermediate_size"])
        n_exp = int(cfg["num_experts"])

        gen = torch.Generator(device="cpu")
        gen.manual_seed(self.seed + 1009 * (stage_idx + 2))

        def rand_bf16(shape: tuple[int, ...], scale: float = 0.02) -> torch.Tensor:
            return (torch.randn(shape, generator=gen, dtype=torch.float32) * scale).to(torch.bfloat16)

        def ones_f32(shape: tuple[int, ...]) -> torch.Tensor:
            return torch.ones(shape, dtype=torch.float32)

        tensors: dict[str, torch.Tensor] = {}
        if stage_idx < 0:
            tensors["tok_embeddings.weight"] = rand_bf16((vocab, dim), 0.04)
            tensors["norm.weight"] = ones_f32((dim,))
            tensors["output.weight"] = rand_bf16((vocab, dim), 0.04)
        else:
            p = f"layers.{stage_idx}."
            tensors[p + "attention_norm.weight"] = ones_f32((dim,))
            tensors[p + "post_attention_norm.weight"] = ones_f32((dim,))
            tensors[p + "post_attention_residual.scale"] = torch.zeros((dim,), dtype=torch.float32)
            tensors[p + "ffn_norm.weight"] = ones_f32((dim,))
            tensors[p + "post_ffn_norm.weight"] = ones_f32((dim,))
            tensors[p + "post_ffn_residual.scale"] = torch.zeros((dim,), dtype=torch.float32)
            tensors[p + "attention.wqkv.weight"] = rand_bf16(((nq + 2 * nkv) * head, dim), 0.03)
            tensors[p + "attention.wo.weight"] = rand_bf16((dim, nq * head), 0.03)
            tensors[p + "attention.q_norm.weight"] = ones_f32((head,))
            tensors[p + "attention.k_norm.weight"] = ones_f32((head,))

            if stage_idx < int(cfg["num_dense_blocks"]):
                tensors[p + "feed_forward.up.weight"] = rand_bf16((dense_mid, dim), 0.03)
                tensors[p + "feed_forward.down.weight"] = rand_bf16((dim, dense_mid), 0.03)
            else:
                # Non-uniform router logits + varied expert norms so SPARE entropy varies per layer
                gate_scale = 0.05 + 0.04 * ((stage_idx % 5) / 4.0)
                if self.real_ergo_orientation:
                    tensors[p + "feed_forward.gate_kernel"] = rand_bf16((dim, n_exp), gate_scale)
                    tensors[p + "feed_forward.up_proj"] = rand_bf16((n_exp, dim, mid), 0.03)
                    tensors[p + "feed_forward.down_proj"] = rand_bf16((n_exp, mid, dim), 0.03)
                else:
                    tensors[p + "feed_forward.gate_kernel"] = rand_bf16((n_exp, dim), gate_scale)
                    tensors[p + "feed_forward.up_proj"] = rand_bf16((n_exp, mid, dim), 0.03)
                    tensors[p + "feed_forward.down_proj"] = rand_bf16((n_exp, dim, mid), 0.03)
                tensors[p + "feed_forward.router_bias"] = torch.randn((n_exp,), generator=gen, dtype=torch.float32) * 0.1
                tensors[p + "feed_forward.expert_output_norm.scale"] = ones_f32((n_exp, dim))
                tensors[p + "feed_forward.shared_expert_output_norm.scale"] = ones_f32((dim,))
                if self.real_ergo_orientation:
                    tensors[p + "feed_forward.shared_up_proj"] = rand_bf16((dim, shared), 0.03)
                    tensors[p + "feed_forward.shared_down_proj"] = rand_bf16((shared, dim), 0.03)
                else:
                    tensors[p + "feed_forward.shared_up_proj"] = rand_bf16((shared, dim), 0.03)
                    tensors[p + "feed_forward.shared_down_proj"] = rand_bf16((dim, shared), 0.03)

        self._cache[stage_idx] = tensors
        return tensors

    def shard_for_stage(self, stage_idx: int) -> "_SyntheticStageShard":
        return _SyntheticStageShard(self._build_stage(stage_idx))


class _SyntheticStageShard:
    def __init__(self, tensors: dict[str, torch.Tensor]) -> None:
        self._tensors = tensors

    def has_tensor(self, name: str) -> bool:
        return name in self._tensors

    def tensor_names(self) -> list[str]:
        return list(self._tensors.keys())

    def fetch_tensor(self, name: str, n_threads: int = 32) -> torch.Tensor:
        return self._tensors[name].clone()

    def fetch_expert_slices(
        self,
        up_name: str,
        down_name: str,
        expert_indices: Sequence[int],
        n_threads: int = 32,
    ) -> tuple[dict[int, torch.Tensor], dict[int, torch.Tensor]]:
        up_t = self._tensors[up_name]
        down_t = self._tensors[down_name]
        up_out = {int(e): up_t[int(e)].clone() for e in expert_indices}
        down_out = {int(e): down_t[int(e)].clone() for e in expert_indices}
        return up_out, down_out


# ---------------------------------------------------------------------------
# 2. Exact Ergo Forward Pass & Orientation Helpers
# ---------------------------------------------------------------------------


def orient_linear_torch(w: torch.Tensor, in_features: int, out_features: int) -> torch.Tensor:
    """Return 2D weight in [out_features, in_features] contiguous layout."""
    if w.ndim != 2:
        raise ValueError(f"Expected 2D linear weight, got {tuple(w.shape)}")
    if tuple(w.shape) == (out_features, in_features):
        return w.contiguous()
    if tuple(w.shape) == (in_features, out_features):
        return w.T.contiguous()
    raise ValueError(f"Cannot orient weight {tuple(w.shape)} to ({out_features}, {in_features})")


def orient_gate_kernel_torch(w: torch.Tensor, num_experts: int, hidden_size: int) -> torch.Tensor:
    """Return gate_kernel in [num_experts, hidden_size] contiguous layout for GGUF."""
    return orient_linear_torch(w, in_features=hidden_size, out_features=num_experts)


def orient_moe_expert_torch(w_e: torch.Tensor, in_features: int, out_features: int) -> torch.Tensor:
    """Return single 2D expert matrix in [out_features, in_features] contiguous layout."""
    return orient_linear_torch(w_e, in_features=in_features, out_features=out_features)


def orient_shared_proj_torch(
    w: torch.Tensor, in_features: int, out_features: int, transpose_square: bool = True
) -> torch.Tensor:
    """Return shared expert projection in [out_features, in_features] contiguous layout.

    In Amazon-FMR/Ergo-bf16, shared_up_proj and shared_down_proj are stored in
    [in_features, out_features] layout. When hidden_size == shared_intermediate_size
    (e.g. 8192x8192), shape alone is ambiguous, so square weights must be transposed
    unconditionally when transpose_square=True.
    """
    if w.ndim != 2:
        raise ValueError(f"Expected 2D shared proj weight, got {tuple(w.shape)}")
    if in_features == out_features and transpose_square:
        if tuple(w.shape) != (in_features, out_features):
            raise ValueError(
                f"Cannot orient shared proj {tuple(w.shape)} to ({out_features}, {in_features})"
            )
        return w.T.contiguous()
    return orient_linear_torch(w, in_features=in_features, out_features=out_features)


@torch.no_grad()
def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    xf = x.float()
    wf = weight.to(device=xf.device, dtype=torch.float32)
    inv_rms = torch.rsqrt((xf * xf).mean(dim=-1, keepdim=True) + eps)
    return xf * inv_rms * wf


@torch.no_grad()
def ergo_mix(
    branch_out: torch.Tensor,
    post_norm_w: torch.Tensor,
    residual: torch.Tensor,
    g_scale: torch.Tensor,
    eps: float = 1e-12,
) -> torch.Tensor:
    """EXACT match to metal/ergo.metal:258-260 ERGO_MIX residual blend."""
    g = g_scale.to(device=branch_out.device, dtype=torch.float32)
    branch = torch.sigmoid(g)
    res_scale = torch.sqrt((1.0 + branch) * torch.sigmoid(-g))
    normed = rms_norm(branch_out, post_norm_w, eps=eps)
    return normed * branch + residual.float() * res_scale


@torch.no_grad()
def relu2(x: torch.Tensor) -> torch.Tensor:
    y = F.relu(x.float())
    return y * y


@torch.no_grad()
def apply_interleaved_rope(x: torch.Tensor, theta: float = 1_000_000.0) -> torch.Tensor:
    """Interleaved RoPE matching metal/ergo.metal:302-313 (`2*i, 2*i+1`). `x` is `[B, S, H, D]`."""
    bsz, seq_len, n_heads, head_dim = x.shape
    half = head_dim // 2
    inv_freq = 1.0 / (theta ** (torch.arange(0, half, dtype=torch.float32, device=x.device) * (2.0 / head_dim)))
    pos = torch.arange(seq_len, dtype=torch.float32, device=x.device).unsqueeze(1)
    freqs = pos * inv_freq.unsqueeze(0)
    cos = torch.cos(freqs)[None, :, None, :]
    sin = torch.sin(freqs)[None, :, None, :]

    x_pairs = x.float().view(bsz, seq_len, n_heads, half, 2)
    a = x_pairs[..., 0]
    b = x_pairs[..., 1]
    out_a = a * cos - b * sin
    out_b = b * cos + a * sin
    return torch.stack([out_a, out_b], dim=-1).view(bsz, seq_len, n_heads, head_dim)


@torch.no_grad()
def attention_forward(
    x: torch.Tensor,
    attn_norm_w: torch.Tensor,
    wqkv: torch.Tensor,
    wo: torch.Tensor,
    q_norm_w: torch.Tensor,
    k_norm_w: torch.Tensor,
    post_attn_norm_w: torch.Tensor,
    post_attn_res_scale: torch.Tensor,
    cfg: dict[str, Any],
    layer_idx: int,
    return_branch_only: bool = False,
    return_intermediates: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, ...]:
    """Exact Ergo GQA Attention + Sandwich Norms + ERGO_MIX."""
    bsz, seq_len, hidden = x.shape
    n_q = int(cfg["num_attention_heads"])
    n_kv = int(cfg["num_key_value_heads"])
    head_dim = int(cfg["head_dim"])
    eps = float(cfg["rms_norm_eps"])
    rope_theta = float(cfg["rope_theta"])
    swa_window = int(cfg["local_attention_window"])
    global_every = int(cfg["global_attention_every_n_layers"])
    is_local = ((layer_idx + 1) % global_every) != 0

    wqkv_mat = orient_linear_torch(wqkv, hidden, (n_q + 2 * n_kv) * head_dim).to(device=x.device, dtype=torch.float32)
    wo_mat = orient_linear_torch(wo, n_q * head_dim, hidden).to(device=x.device, dtype=torch.float32)

    h = rms_norm(x, attn_norm_w, eps=eps).view(bsz * seq_len, hidden)
    qkv = (h @ wqkv_mat.T).view(bsz, seq_len, n_q * head_dim + 2 * n_kv * head_dim)
    q_end = n_q * head_dim
    k_end = q_end + n_kv * head_dim

    q = rms_norm(qkv[..., :q_end].view(bsz, seq_len, n_q, head_dim), q_norm_w, eps=eps)
    k = rms_norm(qkv[..., q_end:k_end].view(bsz, seq_len, n_kv, head_dim), k_norm_w, eps=eps)
    v = qkv[..., k_end:].view(bsz, seq_len, n_kv, head_dim).float()

    if is_local:
        q = apply_interleaved_rope(q, theta=rope_theta)
        k = apply_interleaved_rope(k, theta=rope_theta)

    rep = n_q // n_kv
    k = k.repeat_interleave(rep, dim=2)
    v = v.repeat_interleave(rep, dim=2)

    q_t = q.permute(0, 2, 1, 3)
    k_t = k.permute(0, 2, 1, 3)
    v_t = v.permute(0, 2, 1, 3)

    scores = torch.matmul(q_t, k_t.transpose(-2, -1)) / math.sqrt(head_dim)
    idx = torch.arange(seq_len, device=x.device)
    diff = idx.unsqueeze(1) - idx.unsqueeze(0)
    if is_local:
        mask = (diff < 0) | (diff >= swa_window)
    else:
        mask = diff < 0
    scores = scores.masked_fill(mask.unsqueeze(0).unsqueeze(0), -1e9)
    probs = F.softmax(scores, dim=-1)
    ctx = torch.matmul(probs, v_t).permute(0, 2, 1, 3).contiguous().view(bsz * seq_len, n_q * head_dim)
    proj = (ctx @ wo_mat.T).view(bsz, seq_len, hidden)
    mixed = ergo_mix(proj, post_attn_norm_w, x, post_attn_res_scale, eps=eps)

    if return_intermediates:
        return mixed, h, ctx
    if return_branch_only:
        return proj, mixed
    return mixed


@torch.no_grad()
def sigmoid_topk_route(
    x_2d: torch.Tensor,
    gate_kernel: torch.Tensor,
    router_bias: torch.Tensor,
    top_k: int = 8,
    scaling_factor: float = 2.8284271247461903,
    allowed_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sigmoid top-k routing; accepts gate_kernel as [hid, E] (Ergo) or [E, hid] (GGUF)."""
    hid = x_2d.shape[1]
    gk = gate_kernel.to(device=x_2d.device, dtype=torch.float32)
    if gk.shape[0] == hid:
        logits = x_2d.float() @ gk
    elif gk.shape[1] == hid:
        logits = x_2d.float() @ gk.T
    else:
        raise ValueError(f"gate_kernel shape {tuple(gk.shape)} incompatible with hidden_size={hid}")

    probs = torch.sigmoid(logits)
    scores = probs + router_bias.to(device=x_2d.device, dtype=torch.float32).unsqueeze(0)
    if allowed_mask is not None:
        scores = scores.masked_fill(~allowed_mask.to(device=x_2d.device).unsqueeze(0), -1e9)
    k = min(top_k, scores.shape[1])
    _, topk_idx = torch.topk(scores, k, dim=-1, largest=True, sorted=True)
    topk_w = probs.gather(1, topk_idx)
    topk_w = topk_w / topk_w.sum(dim=-1, keepdim=True).clamp(min=1e-20)
    topk_w = topk_w * scaling_factor
    return topk_idx, topk_w, logits


@torch.no_grad()
def compute_routing_entropy(topk_w: torch.Tensor, top_k: int) -> tuple[float, float]:
    """Return `(H_bar, S_gap)` where `S_gap = log(top_k) - H_bar`."""
    p = topk_w.float() / topk_w.float().sum(dim=-1, keepdim=True).clamp(min=1e-20)
    h_t = -(p * torch.log(p.clamp(min=1e-12))).sum(dim=-1)
    h_bar = float(h_t.mean().item())
    s_gap = math.log(max(1, min(top_k, topk_w.shape[1]))) - h_bar
    return h_bar, s_gap


# ---------------------------------------------------------------------------
# SPARE Allocation + Token Rarity Weighting + Damped Imatrix + EWU
# ---------------------------------------------------------------------------


def compute_spare_allocation(
    s_gap_by_layer: dict[int, float] | Sequence[float],
    central_layers: Sequence[int] = tuple(range(5, 60)),
    target_sum: int = 8470,
    k_min: int = 112,
    k_max: int = 224,
    num_layers: int = 64,
    num_dense: int = 1,
    full_experts: int = 256,
) -> dict[int, int]:
    """SPARE (arXiv:2610.29662) water-filling allocation over `central_layers`."""
    central = list(central_layers)
    n_c = len(central)
    if n_c == 0:
        raise ValueError("central_layers cannot be empty")
    if target_sum < n_c * k_min or target_sum > n_c * k_max:
        raise ValueError(
            f"target_sum={target_sum} infeasible for {n_c} layers with bounds [{k_min}, {k_max}]"
        )

    def _get_s(l_idx: int) -> float:
        val = s_gap_by_layer[l_idx] if isinstance(s_gap_by_layer, dict) else s_gap_by_layer[l_idx]
        return max(0.0, float(val))

    s_vals = [_get_s(l_idx) for l_idx in central]
    out: dict[int, int] = {}
    for l_idx in range(num_layers):
        if l_idx < num_dense:
            out[l_idx] = 0
        else:
            out[l_idx] = full_experts

    # Degenerate uniform fallback if all S_l are identical or near-zero
    if max(s_vals) - min(s_vals) < 1e-9 or sum(s_vals) <= 1e-12:
        base = target_sum // n_c
        rem = target_sum % n_c
        for idx, l_idx in enumerate(central):
            out[l_idx] = base + (1 if idx < rem else 0)
        return out

    # Water-filling binary search for alpha > 0: sum(clip(alpha * S_l, k_min, k_max)) == target_sum
    lo = 0.0
    hi = 1.0
    while sum(min(float(k_max), max(float(k_min), hi * s)) for s in s_vals) < float(target_sum):
        hi *= 2.0
        if hi > 1e12:
            break

    for _ in range(80):
        mid = 0.5 * (lo + hi)
        tot = sum(min(float(k_max), max(float(k_min), mid * s)) for s in s_vals)
        if tot < float(target_sum):
            lo = mid
        else:
            hi = mid

    alpha = 0.5 * (lo + hi)
    raw = [min(float(k_max), max(float(k_min), alpha * s)) for s in s_vals]
    floors = [int(math.floor(r)) for r in raw]
    rem = target_sum - sum(floors)

    if rem > 0:
        order = sorted(range(n_c), key=lambda i: (-(raw[i] - floors[i]), -s_vals[i], i))
        for i in order:
            if rem == 0:
                break
            if floors[i] < k_max:
                floors[i] += 1
                rem -= 1
    elif rem < 0:
        need = -rem
        order = sorted(range(n_c), key=lambda i: ((raw[i] - floors[i]), s_vals[i], i))
        for i in order:
            if need == 0:
                break
            if floors[i] > k_min:
                floors[i] -= 1
                need -= 1

    for i, l_idx in enumerate(central):
        out[l_idx] = floors[i]
    return out


def compute_token_rarity_weights(
    token_ids_flat: np.ndarray | torch.Tensor,
    token_freq: dict[int, int],
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    """Compute r_tok[t] = clamp((mean_freq / (tok_freq[tok_id[t]] + 1.0)) ** 0.5, 0.5, 4.0)."""
    if isinstance(token_ids_flat, torch.Tensor):
        tids = token_ids_flat.reshape(-1).detach().cpu().tolist()
    else:
        tids = np.asarray(token_ids_flat, dtype=np.int64).reshape(-1).tolist()

    mean_freq = float(np.mean(list(token_freq.values()))) if token_freq else 1.0
    weights = [
        min(4.0, max(0.5, math.sqrt(mean_freq / (float(token_freq.get(int(tid), 0)) + 1.0))))
        for tid in tids
    ]
    return torch.tensor(weights, dtype=torch.float32, device=device)


def compute_reap_scores(
    routed_norms_sum_vanilla: np.ndarray,
    routed_norms_sum_rarity: np.ndarray,
    routed_counts: np.ndarray,
    use_rarity: bool = True,
) -> np.ndarray:
    """Return vanilla REAP or Token+Expert Rarity Weighted REAP scores."""
    if not use_rarity:
        return routed_norms_sum_vanilla.copy()
    r_exp = np.power(routed_counts.astype(np.float64) + 8.0, -0.25)
    return routed_norms_sum_rarity * r_exp


def compute_damped_imatrix(
    raw_imat: torch.Tensor,
    global_mean_imat: torch.Tensor,
    count_e: int,
) -> torch.Tensor:
    """D009 damped imatrix: alpha = max(0.10, 16 / (count_e + 16))."""
    if count_e <= 0:
        return global_mean_imat.clamp(min=1e-8)
    alpha_damp = max(0.10, 16.0 / (float(count_e) + 16.0))
    return ((1.0 - alpha_damp) * raw_imat + alpha_damp * global_mean_imat).clamp(min=1e-8)


@torch.no_grad()
def apply_local_ewu_down_proj(
    w_down_kept: dict[int, torch.Tensor],
    w_up_kept: dict[int, torch.Tensor],
    exp_norm_kept: dict[int, torch.Tensor],
    x_cal: torch.Tensor,
    y_moe_ref_cal: torch.Tensor,
    topk_idx_pruned: torch.Tensor,
    topk_w_pruned: torch.Tensor,
    eps: float = 1e-12,
    lam: float = 0.1,
    eta: float = 0.5,
    max_rel_norm: float = 0.15,
) -> dict[int, torch.Tensor]:
    """Local Expert Weight Update (EWU, arXiv:2610.27123) on surviving `down_proj` matrices."""
    device = x_cal.device
    n_tok, hid = x_cal.shape
    keep_list = sorted(w_down_kept.keys())
    if not keep_list:
        return w_down_kept

    # Build token -> (expert, weight) routing map on pruned router
    idx_np = topk_idx_pruned.detach().cpu().numpy()
    w_np = topk_w_pruned.detach().cpu().numpy()
    w_sq_sum = (topk_w_pruned.float() ** 2).sum(dim=-1).clamp(min=1e-12)  # [n_tok]

    routed_toks: dict[int, list[int]] = {e: [] for e in keep_list}
    routed_ws: dict[int, list[float]] = {e: [] for e in keep_list}
    for t in range(n_tok):
        for j in range(idx_np.shape[1]):
            e = int(idx_np[t, j])
            if e in routed_toks:
                routed_toks[e].append(t)
                routed_ws[e].append(float(w_np[t, j]))

    # Compute y_pruned_bf16 before EWU
    y_pruned = torch.zeros((n_tok, hid), dtype=torch.float32, device=device)
    cached_h: dict[int, torch.Tensor] = {}
    cached_s: dict[int, torch.Tensor] = {}
    for e in keep_list:
        t_list = routed_toks[e]
        if not t_list:
            continue
        t_arr = torch.tensor(t_list, dtype=torch.long, device=device)
        w_arr = torch.tensor(routed_ws[e], dtype=torch.float32, device=device)
        up_e = w_up_kept[e].to(device=device, dtype=torch.float32)
        down_e = w_down_kept[e].to(device=device, dtype=torch.float32)
        en_e = exp_norm_kept[e].to(device=device, dtype=torch.float32)

        h_e = relu2(x_cal[t_arr] @ up_e.T)  # [|T_e|, mid]
        u_e = h_e @ down_e.T  # [|T_e|, hid]
        inv_rms = torch.rsqrt((u_e * u_e).mean(dim=-1, keepdim=True) + eps)
        s_e = inv_rms * en_e.unsqueeze(0)  # [|T_e|, hid]
        y_e = u_e * s_e
        y_pruned.index_add_(0, t_arr, w_arr.unsqueeze(1) * y_e)
        cached_h[e] = h_e
        cached_s[e] = s_e

    res_all = y_moe_ref_cal.float() - y_pruned  # [n_tok, hid]
    updated: dict[int, torch.Tensor] = {}
    for e in keep_list:
        down_e = w_down_kept[e].to(device=device, dtype=torch.float32)
        t_list = routed_toks[e]
        if len(t_list) < 2:
            updated[e] = down_e
            continue
        t_arr = torch.tensor(t_list, dtype=torch.long, device=device)
        w_arr = torch.tensor(routed_ws[e], dtype=torch.float32, device=device)
        coeff = (w_arr / w_sq_sum[t_arr]).unsqueeze(1)
        r_post = res_all[t_arr] * coeff
        s_e = cached_s[e]
        safe_s = torch.where(s_e.abs() >= 1e-6, s_e, torch.sign(s_e) * 1e-6 + (s_e == 0).float() * 1e-6)
        r_pre = r_post / safe_s  # [|T_e|, hid]
        h_e = cached_h.pop(e)  # [|T_e|, mid]
        mid = h_e.shape[1]

        a_mat = h_e.T @ h_e  # [mid, mid]
        b_mat = r_pre.T @ h_e  # [hid, mid]
        tr_mean = max(float(torch.trace(a_mat).item()) / max(mid, 1), 1e-8)
        reg = lam * tr_mean * torch.eye(mid, device=device, dtype=torch.float32)
        delta_w = eta * torch.linalg.solve(a_mat + reg, b_mat.T).T

        norm_dw = float(torch.linalg.norm(delta_w).item())
        norm_w = float(torch.linalg.norm(down_e).item())
        if norm_dw > max_rel_norm * norm_w and norm_dw > 0.0:
            delta_w = delta_w * (max_rel_norm * norm_w / norm_dw)
        updated[e] = (down_e + delta_w).to(device=w_down_kept[e].device, dtype=w_down_kept[e].dtype)
        del down_e, delta_w, a_mat, b_mat, reg, h_e, s_e, r_pre, r_post, t_arr, w_arr, coeff

    return updated


def compute_metrics(ref: torch.Tensor, comp: torch.Tensor) -> dict[str, float]:
    r = ref.float().reshape(-1)
    c = comp.float().reshape(-1)
    r_norm = float(torch.linalg.norm(r).item())
    c_norm = float(torch.linalg.norm(c).item())
    diff_norm = float(torch.linalg.norm(r - c).item())
    cos = float(torch.dot(r, c).item() / max(r_norm * c_norm, 1e-30))
    rel_l2 = float(diff_norm / max(r_norm, 1e-30))
    sqnr_db = float(20.0 * math.log10(max(r_norm, 1e-30) / max(diff_norm, 1e-30)))
    return {
        "cos": round(cos, 6),
        "rel_l2": round(rel_l2, 6),
        "sqnr_db": round(sqnr_db, 3),
    }


# ---------------------------------------------------------------------------
# Helpers for MoE Layer Evaluation
# ---------------------------------------------------------------------------


@torch.no_grad()
def _eval_moe_subset(
    x_2d: torch.Tensor,
    up_dict: dict[int, torch.Tensor],
    down_dict: dict[int, torch.Tensor],
    exp_norm: torch.Tensor,
    topk_idx: torch.Tensor,
    topk_w: torch.Tensor,
    eps: float,
    device: torch.device,
) -> torch.Tensor:
    n_tok, hid = x_2d.shape
    out = torch.zeros((n_tok, hid), dtype=torch.float32, device=device)
    idx_np = topk_idx.detach().cpu().numpy()
    w_np = topk_w.detach().cpu().numpy()
    by_exp_t: dict[int, list[int]] = {}
    by_exp_w: dict[int, list[float]] = {}
    for t in range(n_tok):
        for j in range(idx_np.shape[1]):
            e = int(idx_np[t, j])
            if e in up_dict:
                by_exp_t.setdefault(e, []).append(t)
                by_exp_w.setdefault(e, []).append(float(w_np[t, j]))

    for e, t_list in by_exp_t.items():
        t_arr = torch.tensor(t_list, dtype=torch.long, device=device)
        w_arr = torch.tensor(by_exp_w[e], dtype=torch.float32, device=device)
        up_e = up_dict[e].to(device=device, dtype=torch.float32)
        down_e = down_dict[e].to(device=device, dtype=torch.float32)
        en_e = exp_norm[e].to(device=device, dtype=torch.float32)
        mid_e = relu2(x_2d[t_arr] @ up_e.T)
        y_e = rms_norm(mid_e @ down_e.T, en_e, eps=eps)
        out.index_add_(0, t_arr, w_arr.unsqueeze(1) * y_e)
    return out


def _build_candidate_g_spare_recipe(config: dict[str, Any], spare_alloc: dict[int, int]) -> Recipe:
    num_layers = int(config["num_hidden_layers"])
    num_dense = int(config["num_dense_blocks"])
    full_exp = int(config["num_experts"])
    specs: dict[int, LayerSpec] = {}
    for l_idx in range(num_layers):
        if l_idx < num_dense:
            specs[l_idx] = LayerSpec(
                layer_idx=l_idx,
                is_dense=True,
                num_experts=0,
                method="dense",
                up_qtype="BF16",
                down_qtype="BF16",
            )
            continue
        k_l = int(spare_alloc.get(l_idx, full_exp))
        is_edge = k_l >= full_exp
        specs[l_idx] = LayerSpec(
            layer_idx=l_idx,
            is_dense=False,
            num_experts=k_l,
            method="reap",
            up_qtype="IQ2_XXS",
            down_qtype="Q2_K" if is_edge else "IQ2_XXS",
        )
    return Recipe(
        token_embd_qtype="Q8_0",
        output_qtype="Q8_0",
        attn_qkv_qtype="Q8_0",
        attn_output_qtype="Q8_0",
        ffn_up_qtype="Q8_0",
        ffn_down_qtype="Q8_0",
        ffn_up_shexp_qtype="Q4_K",
        ffn_down_shexp_qtype="Q4_K",
        layer_specs=specs,
    )


def _build_recipe_from_json(config: dict[str, Any], recipe_json_path: Path) -> Recipe:
    """Build a Recipe from a Candidate H recipe JSON (k_per_layer, up_qtype, down_qtype)."""
    raw = json.loads(recipe_json_path.read_text(encoding="utf-8"))
    num_layers = int(config["num_hidden_layers"])
    num_dense = int(config["num_dense_blocks"])
    k_per_layer = [int(k) for k in raw["k_per_layer"]]
    up_qtype = list(raw["up_qtype"])
    down_qtype = list(raw["down_qtype"])
    specs: dict[int, LayerSpec] = {}
    for l_idx in range(num_layers):
        if l_idx < num_dense:
            specs[l_idx] = LayerSpec(
                layer_idx=l_idx,
                is_dense=True,
                num_experts=0,
                method="dense",
                up_qtype="BF16",
                down_qtype="BF16",
            )
        else:
            specs[l_idx] = LayerSpec(
                layer_idx=l_idx,
                is_dense=False,
                num_experts=k_per_layer[l_idx],
                method="reap",
                up_qtype=str(up_qtype[l_idx]),
                down_qtype=str(down_qtype[l_idx]),
            )
    return Recipe(
        token_embd_qtype="Q8_0",
        output_qtype="Q8_0",
        attn_qkv_qtype="Q8_0",
        attn_output_qtype="Q8_0",
        ffn_up_qtype="Q8_0",
        ffn_down_qtype="Q8_0",
        ffn_up_shexp_qtype="Q4_K",
        ffn_down_shexp_qtype="Q4_K",
        layer_specs=specs,
    )


# ---------------------------------------------------------------------------
# 3. Stage 1 (--stage pass1): Resumable BF16 Routing Entropy Profiling + SPARE
# ---------------------------------------------------------------------------


def _remap_fallback_token_batches(
    batches: dict[str, Any],
    vocab_size: int,
    tokenizer_json_path: str | None,
) -> dict[str, Any]:
    """Clamp fallback tokenizer IDs (vocab 4096) to config vocab_size when < 4096."""
    if tokenizer_json_path is not None or vocab_size >= 4096:
        return batches
    cal = np.asarray(batches["calibration"], dtype=np.int64) % vocab_size
    hold = np.asarray(batches["holdout"], dtype=np.int64) % vocab_size
    remapped_freq: dict[int, int] = {}
    for tid, cnt in batches.get("token_freq", {}).items():
        new_id = int(tid) % vocab_size
        remapped_freq[new_id] = remapped_freq.get(new_id, 0) + int(cnt)
    return {
        **batches,
        "calibration": cal,
        "holdout": hold,
        "token_freq": remapped_freq,
    }


@torch.no_grad()
def run_pass1(
    config: dict[str, Any],
    provider: Any,
    work_dir: Path,
    pass1_tokens: int = 256,
    seq_len: int = 64,
    tokenizer_json_path: str | None = None,
    device: str | torch.device = "cpu",
    n_threads: int = 32,
    central_layers: Sequence[int] | None = None,
    target_sum: int | None = None,
    k_min: int = 112,
    k_max: int = 224,
    save_ewu_layers: Sequence[int] = (19, 39),
) -> dict[str, Any]:
    """Run resumable BF16 Pass 1 to collect routing entropy H_bar, S_gap, and SPARE allocation."""
    work_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device(device)
    dim = int(config["hidden_size"])
    head = int(config["head_dim"])
    nq = int(config["num_attention_heads"])
    nkv = int(config["num_key_value_heads"])
    dense_mid = int(config["first_dense_intermediate_size"])
    shared = int(config["shared_intermediate_size"])
    mid = int(config["moe_intermediate_size"])
    num_layers = int(config["num_hidden_layers"])
    num_dense = int(config["num_dense_blocks"])
    full_exp = int(config["num_experts"])
    top_k = int(config["num_experts_per_tok"])
    scaling_factor = float(config["moe_routed_scaling_factor"])
    eps = float(config["rms_norm_eps"])

    batches = _remap_fallback_token_batches(
        build_phase4_token_batches(
            tokenizer_json_path=tokenizer_json_path,
            cal_tokens=pass1_tokens,
            holdout_tokens=seq_len,
            seq_len=seq_len,
        ),
        vocab_size=int(config["vocab_size"]),
        tokenizer_json_path=tokenizer_json_path,
    )
    tok_ids = torch.from_numpy(batches["calibration"]).long()
    bsz, s_len = tok_ids.shape

    state_path = work_dir / "pass1_state.json"
    h_path = work_dir / "pass1_h.pt"

    if state_path.exists() and h_path.exists():
        state = json.loads(state_path.read_text(encoding="utf-8"))
        last_completed = int(state["last_completed_layer"])
        h_bar_map: dict[int, float] = {int(k): float(v) for k, v in state["H_bar"].items()}
        s_gap_map: dict[int, float] = {int(k): float(v) for k, v in state["S_gap"].items()}
        active_map: dict[int, int] = {int(k): int(v) for k, v in state["active_experts"].items()}
        h_curr = torch.load(h_path, map_location="cpu", weights_only=True)
    else:
        last_completed = -2
        h_bar_map = {}
        s_gap_map = {}
        active_map = {}
        h_curr = None

    if last_completed < -1:
        emb_shard = provider.shard_for_stage(-1)
        tok_emb = emb_shard.fetch_tensor("tok_embeddings.weight", n_threads=n_threads)
        h_curr = tok_emb[tok_ids].to(dtype=torch.float32)
        del tok_emb
        _atomic_torch_save(h_path, h_curr.cpu())
        last_completed = -1
        _atomic_write_json(
            state_path,
            {
                "last_completed_layer": last_completed,
                "H_bar": h_bar_map,
                "S_gap": s_gap_map,
                "active_experts": active_map,
            },
        )

    assert h_curr is not None
    ewu_save_set = set(int(x) for x in save_ewu_layers)

    for l_idx in range(last_completed + 1, num_layers):
        t0 = time.monotonic()
        shard = provider.shard_for_stage(l_idx)
        p = f"layers.{l_idx}."
        h_dev = h_curr.to(device=dev, dtype=torch.float32)

        attn_norm = shard.fetch_tensor(p + "attention_norm.weight", n_threads=n_threads).to(dev)
        post_attn_norm = shard.fetch_tensor(p + "post_attention_norm.weight", n_threads=n_threads).to(dev)
        attn_res = shard.fetch_tensor(p + "post_attention_residual.scale", n_threads=n_threads).to(dev)
        ffn_norm = shard.fetch_tensor(p + "ffn_norm.weight", n_threads=n_threads).to(dev)
        post_ffn_norm = shard.fetch_tensor(p + "post_ffn_norm.weight", n_threads=n_threads).to(dev)
        ffn_res = shard.fetch_tensor(p + "post_ffn_residual.scale", n_threads=n_threads).to(dev)
        wqkv = shard.fetch_tensor(p + "attention.wqkv.weight", n_threads=n_threads).to(dev)
        wo = shard.fetch_tensor(p + "attention.wo.weight", n_threads=n_threads).to(dev)
        qn = shard.fetch_tensor(p + "attention.q_norm.weight", n_threads=n_threads).to(dev)
        kn = shard.fetch_tensor(p + "attention.k_norm.weight", n_threads=n_threads).to(dev)

        h_attn = attention_forward(
            h_dev, attn_norm, wqkv, wo, qn, kn, post_attn_norm, attn_res, config, l_idx
        )
        del wqkv, wo, qn, kn, attn_norm, post_attn_norm, attn_res

        x_ffn = rms_norm(h_attn.view(-1, dim), ffn_norm, eps=eps)

        if l_idx < num_dense:
            f_up = orient_linear_torch(
                shard.fetch_tensor(p + "feed_forward.up.weight", n_threads=n_threads), dim, dense_mid
            ).to(device=dev, dtype=torch.float32)
            f_down = orient_linear_torch(
                shard.fetch_tensor(p + "feed_forward.down.weight", n_threads=n_threads), dense_mid, dim
            ).to(device=dev, dtype=torch.float32)
            ffn_out = relu2(x_ffn @ f_up.T) @ f_down.T
            h_next = ergo_mix(ffn_out.view(bsz, s_len, dim), post_ffn_norm, h_attn, ffn_res, eps=eps)
            h_bar = 0.0
            s_gap = 0.0
            n_active = 0
            h_bar_map[l_idx] = 0.0
            s_gap_map[l_idx] = 0.0
            active_map[l_idx] = 0
            del f_up, f_down
        else:
            gate_k = shard.fetch_tensor(p + "feed_forward.gate_kernel", n_threads=n_threads).to(dev)
            r_bias = shard.fetch_tensor(p + "feed_forward.router_bias", n_threads=n_threads).to(dev)
            exp_norm = shard.fetch_tensor(p + "feed_forward.expert_output_norm.scale", n_threads=n_threads).to(dev)
            sh_norm = shard.fetch_tensor(p + "feed_forward.shared_expert_output_norm.scale", n_threads=n_threads).to(dev)
            sh_up = orient_shared_proj_torch(
                shard.fetch_tensor(p + "feed_forward.shared_up_proj", n_threads=n_threads),
                dim,
                shared,
                transpose_square=getattr(provider, "real_ergo_orientation", True),
            ).to(device=dev, dtype=torch.float32)
            sh_down = orient_shared_proj_torch(
                shard.fetch_tensor(p + "feed_forward.shared_down_proj", n_threads=n_threads),
                shared,
                dim,
                transpose_square=getattr(provider, "real_ergo_orientation", True),
            ).to(device=dev, dtype=torch.float32)

            topk_idx, topk_w, _ = sigmoid_topk_route(
                x_ffn, gate_k, r_bias, top_k=top_k, scaling_factor=scaling_factor
            )
            h_bar, s_gap = compute_routing_entropy(topk_w, top_k=top_k)
            active_experts = sorted({int(e) for e in topk_idx.reshape(-1).cpu().tolist()})

            up_raw, down_raw = shard.fetch_expert_slices(
                p + "feed_forward.up_proj",
                p + "feed_forward.down_proj",
                active_experts,
                n_threads=n_threads,
            )
            up_oriented = {e: orient_moe_expert_torch(t, dim, mid) for e, t in up_raw.items()}
            down_oriented = {e: orient_moe_expert_torch(t, mid, dim) for e, t in down_raw.items()}

            y_moe = _eval_moe_subset(x_ffn, up_oriented, down_oriented, exp_norm, topk_idx, topk_w, eps, dev)
            y_sh = rms_norm(relu2(x_ffn @ sh_up.T) @ sh_down.T, sh_norm, eps=eps)
            h_next = ergo_mix((y_moe + y_sh).view(bsz, s_len, dim), post_ffn_norm, h_attn, ffn_res, eps=eps)

            h_bar_map[l_idx] = round(h_bar, 6)
            s_gap_map[l_idx] = round(s_gap, 6)
            n_active = len(active_experts)
            active_map[l_idx] = n_active
            del gate_k, r_bias, exp_norm, sh_norm, sh_up, sh_down, up_raw, down_raw, up_oriented, down_oriented

        h_curr = h_next.cpu()
        _atomic_torch_save(h_path, h_curr)
        if l_idx in ewu_save_set:
            _atomic_torch_save(work_dir / f"pass1_h_layer_{l_idx}.pt", h_curr)

        last_completed = l_idx
        _atomic_write_json(
            state_path,
            {
                "last_completed_layer": last_completed,
                "H_bar": h_bar_map,
                "S_gap": s_gap_map,
                "active_experts": active_map,
            },
        )
        dt = time.monotonic() - t0
        print(
            f"[pass1] L{l_idx:02d}/{num_layers-1} H_bar={h_bar:.4f} S_gap={s_gap:.4f} "
            f"active={n_active}/{full_exp} dt={dt:.1f}s ram_avail={get_ram_available_gb():.1f}GiB",
            flush=True,
        )
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    if central_layers is None:
        if num_layers == 64:
            central_layers = list(range(5, 60))
        else:
            # For synthetic 8L (or N-layer): edge is first & last MoE layer, central is middle
            moe_layers = list(range(num_dense, num_layers))
            central_layers = moe_layers[1:-1] if len(moe_layers) > 2 else moe_layers

    if target_sum is None:
        if num_layers == 64 and len(central_layers) == 55:
            target_sum = 8470
        else:
            avg_k = max(k_min, min(k_max, round(full_exp * 0.6)))
            target_sum = len(central_layers) * avg_k

    k_alloc = compute_spare_allocation(
        s_gap_map,
        central_layers=central_layers,
        target_sum=target_sum,
        k_min=k_min,
        k_max=k_max,
        num_layers=num_layers,
        num_dense=num_dense,
        full_experts=full_exp,
    )
    spare_payload = {
        "H_bar": [h_bar_map.get(l, 0.0) for l in range(num_layers)],
        "S_gap": [s_gap_map.get(l, 0.0) for l in range(num_layers)],
        "k_per_layer": [k_alloc[l] for l in range(num_layers)],
        "central_layers": list(central_layers),
        "central_sum": sum(k_alloc[l] for l in central_layers),
        "active_experts_per_layer": [active_map.get(l, 0) for l in range(num_layers)],
    }
    _atomic_write_json(work_dir / "spare_allocation.json", spare_payload)
    return spare_payload


# ---------------------------------------------------------------------------
# 4. Stage 2 (--stage ewu-test): Fast Local EWU + Token Rarity Ablation
# ---------------------------------------------------------------------------


def _init_activations_for_layer(
    work_dir: Path,
    layer_idx: int,
    shape: tuple[int, int, int],
    seed: int = 42,
) -> torch.Tensor:
    prev_path = work_dir / f"pass1_h_layer_{layer_idx - 1}.pt"
    if not prev_path.exists():
        prev_path = work_dir / "pass1_h.pt"
    rms_target = 1.0
    if prev_path.exists():
        h_prev = torch.load(prev_path, map_location="cpu", weights_only=True).float()
        if tuple(h_prev.shape) == shape:
            return h_prev
        rms_target = float(torch.sqrt((h_prev * h_prev).mean()).item())
    gen = torch.Generator(device="cpu").manual_seed(seed + layer_idx)
    return torch.randn(shape, generator=gen, dtype=torch.float32) * max(rms_target, 1e-3)


@torch.no_grad()
def run_ewu_test(
    config: dict[str, Any],
    provider: Any,
    work_dir: Path,
    ewu_layers: Sequence[int] = (20, 40),
    cal_tokens: int = 4096,
    hold_tokens: int = 1024,
    seq_len: int = 128,
    tokenizer_json_path: str | None = None,
    device: str | torch.device = "cpu",
    n_threads: int = 32,
    keep_k: int | None = None,
    lam: float = 0.1,
    eta: float = 0.5,
    cal_source: str = "default",
) -> dict[str, Any]:
    """Evaluate Token Rarity Weighting & Local EWU before IQ2_XXS on 1-2 central layers."""
    work_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device(device)
    pack_tensor = _get_pack_tensor()

    dim = int(config["hidden_size"])
    mid = int(config["moe_intermediate_size"])
    full_exp = int(config["num_experts"])
    top_k = int(config["num_experts_per_tok"])
    scaling_factor = float(config["moe_routed_scaling_factor"])
    eps = float(config["rms_norm_eps"])

    spare_path = work_dir / "spare_allocation.json"
    spare_k = None
    if spare_path.exists():
        spare_k = json.loads(spare_path.read_text(encoding="utf-8"))["k_per_layer"]

    if cal_source == "candidate_h":
        from qa.calibration_h_data import build_candidate_h_token_batches  # noqa: E402

        raw_batches = build_candidate_h_token_batches(
            tokenizer_json_path=tokenizer_json_path,
            cal_tokens=cal_tokens,
            hold_tokens=hold_tokens,
            seq_len=seq_len,
        )
    else:
        raw_batches = build_phase4_token_batches(
            tokenizer_json_path=tokenizer_json_path,
            cal_tokens=cal_tokens,
            holdout_tokens=hold_tokens,
            seq_len=seq_len,
        )

    batches = _remap_fallback_token_batches(
        raw_batches,
        vocab_size=int(config["vocab_size"]),
        tokenizer_json_path=tokenizer_json_path,
    )
    cal_ids = batches["calibration"]
    token_freq = batches["token_freq"]
    n_cal_seq = cal_ids.shape[0]
    n_hold_seq = batches["holdout"].shape[0]
    n_tok_c = n_cal_seq * seq_len

    r_tok = compute_token_rarity_weights(cal_ids, token_freq, device=dev)
    per_layer_results: list[dict[str, Any]] = []

    for l_idx in ewu_layers:
        t0 = time.monotonic()
        shard = provider.shard_for_stage(l_idx)
        p = f"layers.{l_idx}."

        h_c = _init_activations_for_layer(work_dir, l_idx, (n_cal_seq, seq_len, dim), seed=101).to(dev)
        h_h = _init_activations_for_layer(work_dir, l_idx, (n_hold_seq, seq_len, dim), seed=202).to(dev)

        attn_norm = shard.fetch_tensor(p + "attention_norm.weight", n_threads=n_threads).to(dev)
        post_attn_norm = shard.fetch_tensor(p + "post_attention_norm.weight", n_threads=n_threads).to(dev)
        attn_res = shard.fetch_tensor(p + "post_attention_residual.scale", n_threads=n_threads).to(dev)
        ffn_norm = shard.fetch_tensor(p + "ffn_norm.weight", n_threads=n_threads).to(dev)
        wqkv = shard.fetch_tensor(p + "attention.wqkv.weight", n_threads=n_threads).to(dev)
        wo = shard.fetch_tensor(p + "attention.wo.weight", n_threads=n_threads).to(dev)
        qn = shard.fetch_tensor(p + "attention.q_norm.weight", n_threads=n_threads).to(dev)
        kn = shard.fetch_tensor(p + "attention.k_norm.weight", n_threads=n_threads).to(dev)

        ha_c = attention_forward(h_c, attn_norm, wqkv, wo, qn, kn, post_attn_norm, attn_res, config, l_idx)
        ha_h = attention_forward(h_h, attn_norm, wqkv, wo, qn, kn, post_attn_norm, attn_res, config, l_idx)
        x_c = rms_norm(ha_c.view(-1, dim), ffn_norm, eps=eps)
        x_h = rms_norm(ha_h.view(-1, dim), ffn_norm, eps=eps)

        gate_k = shard.fetch_tensor(p + "feed_forward.gate_kernel", n_threads=n_threads).to(dev)
        r_bias = shard.fetch_tensor(p + "feed_forward.router_bias", n_threads=n_threads).to(dev)
        exp_norm = shard.fetch_tensor(p + "feed_forward.expert_output_norm.scale", n_threads=n_threads).to(dev)

        all_exps = list(range(full_exp))
        up_raw, down_raw = shard.fetch_expert_slices(
            p + "feed_forward.up_proj", p + "feed_forward.down_proj", all_exps, n_threads=n_threads
        )
        dl_dt = time.monotonic() - t0
        print(
            f"[ewu-test] L{l_idx:02d} downloaded {full_exp} experts in {dl_dt:.1f}s "
            f"(ram_avail={get_ram_available_gb():.1f}GiB)",
            flush=True,
        )
        up_all = {e: orient_moe_expert_torch(t, dim, mid) for e, t in up_raw.items()}
        down_all = {e: orient_moe_expert_torch(t, mid, dim) for e, t in down_raw.items()}
        del up_raw, down_raw

        x_all = torch.cat([x_c, x_h], dim=0)
        ti_all, tw_all, _ = sigmoid_topk_route(x_all, gate_k, r_bias, top_k=top_k, scaling_factor=scaling_factor)

        y_ref_all = torch.zeros((x_all.shape[0], dim), dtype=torch.float32, device=dev)
        vanilla_sal = np.zeros(full_exp, dtype=np.float64)
        rarity_sal = np.zeros(full_exp, dtype=np.float64)
        counts = np.zeros(full_exp, dtype=np.int64)
        raw_imat_up: dict[int, torch.Tensor] = {}
        raw_imat_down: dict[int, torch.Tensor] = {}

        idx_np = ti_all.cpu().numpy()
        w_np = tw_all.cpu().numpy()
        by_e_t: list[list[int]] = [[] for _ in range(full_exp)]
        by_e_w: list[list[float]] = [[] for _ in range(full_exp)]
        for t in range(x_all.shape[0]):
            for j in range(top_k):
                ee = int(idx_np[t, j])
                by_e_t[ee].append(t)
                by_e_w[ee].append(float(w_np[t, j]))

        global_imat_up = (x_c * x_c).mean(dim=0).clamp(min=1e-8)
        down_imats_active: list[torch.Tensor] = []

        for e in range(full_exp):
            t_list = by_e_t[e]
            if not t_list:
                continue
            t_arr = torch.tensor(t_list, dtype=torch.long, device=dev)
            w_arr = torch.tensor(by_e_w[e], dtype=torch.float32, device=dev)
            up_e = up_all[e].to(device=dev, dtype=torch.float32)
            down_e = down_all[e].to(device=dev, dtype=torch.float32)
            en_e = exp_norm[e]

            mid_e = relu2(x_all[t_arr] @ up_e.T)
            y_e = rms_norm(mid_e @ down_e.T, en_e, eps=eps)
            y_ref_all.index_add_(0, t_arr, w_arr.unsqueeze(1) * y_e)

            cal_mask = t_arr < n_tok_c
            if cal_mask.any():
                tc = t_arr[cal_mask]
                wc = w_arr[cal_mask]
                yc = y_e[cal_mask]
                mc = mid_e[cal_mask]
                xc = x_all[tc]
                counts[e] = int(cal_mask.sum().item())
                norms = torch.linalg.norm(yc, dim=-1)
                vanilla_sal[e] = float((wc * norms).sum().item())
                rarity_sal[e] = float((r_tok[tc] * wc * norms).sum().item())
                raw_imat_up[e] = (xc * xc).mean(dim=0)
                d_im = (mc * mc).mean(dim=0)
                raw_imat_down[e] = d_im
                down_imats_active.append(d_im)

        global_imat_down = (
            torch.stack(down_imats_active, dim=0).mean(dim=0).clamp(min=1e-8)
            if down_imats_active
            else torch.ones(mid, dtype=torch.float32, device=dev)
        )
        y_ref_c, y_ref_h = y_ref_all[:n_tok_c], y_ref_all[n_tok_c:]

        k_l = keep_k if keep_k is not None else (int(spare_k[l_idx]) if spare_k is not None else max(top_k, round(full_exp * 0.6)))
        k_l = max(top_k, min(full_exp, k_l))

        # (a) Vanilla REAP vs REAP + Token Rarity Weighting (BF16)
        ablation_scores = {
            "vanilla_reap": compute_reap_scores(vanilla_sal, rarity_sal, counts, use_rarity=False),
            "rarity_reap": compute_reap_scores(vanilla_sal, rarity_sal, counts, use_rarity=True),
        }
        pruning_cos: dict[str, dict[str, float]] = {}
        keep_rarity: list[int] = []
        for mode_name, scores in ablation_scores.items():
            k_idx = np.argsort(-scores, kind="stable")[:k_l].tolist()
            if mode_name == "rarity_reap":
                keep_rarity = k_idx
            mask = torch.zeros(full_exp, dtype=torch.bool, device=dev)
            mask[torch.tensor(k_idx, dtype=torch.long, device=dev)] = True
            ti_p, tw_p, _ = sigmoid_topk_route(x_all, gate_k, r_bias, top_k=top_k, scaling_factor=scaling_factor, allowed_mask=mask)
            up_k = {e: up_all[e] for e in k_idx}
            dn_k = {e: down_all[e] for e in k_idx}
            y_p = _eval_moe_subset(x_all, up_k, dn_k, exp_norm, ti_p, tw_p, eps, dev)
            pruning_cos[mode_name] = {
                "cal_cos": compute_metrics(y_ref_c, y_p[:n_tok_c])["cos"],
                "hold_cos": compute_metrics(y_ref_h, y_p[n_tok_c:])["cos"],
            }
        print(
            f"[ewu-test] L{l_idx:02d} k={k_l} "
            f"vanilla_reap_cos={pruning_cos['vanilla_reap']['hold_cos']:.5f} "
            f"rarity_reap_cos={pruning_cos['rarity_reap']['hold_cos']:.5f}",
            flush=True,
        )

        # (b) Local EWU on down_proj before IQ2_XXS (streamed 1 expert at a time on GPU)
        mask_r = torch.zeros(full_exp, dtype=torch.bool, device=dev)
        mask_r[torch.tensor(keep_rarity, dtype=torch.long, device=dev)] = True
        ti_r, tw_r, _ = sigmoid_topk_route(x_all, gate_k, r_bias, top_k=top_k, scaling_factor=scaling_factor, allowed_mask=mask_r)

        up_kept = {e: up_all[e] for e in keep_rarity}
        dn_kept = {e: down_all[e] for e in keep_rarity}
        en_kept = {e: exp_norm[e] for e in keep_rarity}

        ti_rh_np = ti_r[n_tok_c:].cpu().numpy()
        tw_rh_np = tw_r[n_tok_c:].cpu().numpy()
        hold_t: dict[int, list[int]] = {e: [] for e in keep_rarity}
        hold_w: dict[int, list[float]] = {e: [] for e in keep_rarity}
        for t in range(x_h.shape[0]):
            for j in range(top_k):
                ee = int(ti_rh_np[t, j])
                if ee in hold_t:
                    hold_t[ee].append(t)
                    hold_w[ee].append(float(tw_rh_np[t, j]))

        y_before_h = torch.zeros((x_h.shape[0], dim), dtype=torch.float32, device=dev)
        for e in keep_rarity:
            if not hold_t[e]:
                continue
            cnt = int(counts[e])
            im_u = compute_damped_imatrix(raw_imat_up.get(e, global_imat_up), global_imat_up, cnt)
            im_d = compute_damped_imatrix(raw_imat_down.get(e, global_imat_down), global_imat_down, cnt)
            _, uq = pack_tensor(up_kept[e].to(dev), "IQ2_XXS", imatrix=im_u, return_dequant=True)
            _, dq = pack_tensor(dn_kept[e].to(dev), "IQ2_XXS", imatrix=im_d, return_dequant=True)
            assert uq is not None and dq is not None
            t_arr = torch.tensor(hold_t[e], dtype=torch.long, device=dev)
            w_arr = torch.tensor(hold_w[e], dtype=torch.float32, device=dev)
            y_e = rms_norm(relu2(x_h[t_arr] @ uq.T) @ dq.T, exp_norm[e], eps=eps)
            y_before_h.index_add_(0, t_arr, w_arr.unsqueeze(1) * y_e)
            del uq, dq, t_arr, w_arr, y_e

        hold_before = compute_metrics(y_ref_h, y_before_h)["cos"]
        del y_before_h

        t_ewu_start = time.monotonic()
        dn_ewu = apply_local_ewu_down_proj(
            dn_kept,
            up_kept,
            en_kept,
            x_c,
            y_ref_c,
            ti_r[:n_tok_c],
            tw_r[:n_tok_c],
            eps=eps,
            lam=lam,
            eta=eta,
        )
        y_after_h = torch.zeros((x_h.shape[0], dim), dtype=torch.float32, device=dev)
        for e in keep_rarity:
            if not hold_t[e]:
                continue
            cnt = int(counts[e])
            im_u = compute_damped_imatrix(raw_imat_up.get(e, global_imat_up), global_imat_up, cnt)
            im_d = compute_damped_imatrix(raw_imat_down.get(e, global_imat_down), global_imat_down, cnt)
            _, uq = pack_tensor(up_kept[e].to(dev), "IQ2_XXS", imatrix=im_u, return_dequant=True)
            _, dq = pack_tensor(dn_ewu[e].to(dev), "IQ2_XXS", imatrix=im_d, return_dequant=True)
            assert uq is not None and dq is not None
            t_arr = torch.tensor(hold_t[e], dtype=torch.long, device=dev)
            w_arr = torch.tensor(hold_w[e], dtype=torch.float32, device=dev)
            y_e = rms_norm(relu2(x_h[t_arr] @ uq.T) @ dq.T, exp_norm[e], eps=eps)
            y_after_h.index_add_(0, t_arr, w_arr.unsqueeze(1) * y_e)
            del uq, dq, t_arr, w_arr, y_e
        ewu_elapsed = time.monotonic() - t_ewu_start

        hold_after = compute_metrics(y_ref_h, y_after_h)["cos"]
        delta_hold = round(hold_after - hold_before, 6)
        del y_after_h, up_all, down_all, up_kept, dn_kept, dn_ewu
        print(
            f"[ewu-test] L{l_idx:02d} iq2_before={hold_before:.5f} iq2_after={hold_after:.5f} "
            f"delta={delta_hold:+.6f} ewu_dt={ewu_elapsed:.2f}s total_dt={time.monotonic() - t0:.1f}s",
            flush=True,
        )

        per_layer_results.append({
            "layer": l_idx,
            "keep_k": k_l,
            "pruning": pruning_cos,
            "hold_cos_iq2_before_ewu": hold_before,
            "hold_cos_iq2_after_ewu": hold_after,
            "delta_holdout_cos": delta_hold,
            "ewu_elapsed_s": round(ewu_elapsed, 3),
            "total_elapsed_s": round(time.monotonic() - t0, 3),
        })
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    mean_delta = float(np.mean([r["delta_holdout_cos"] for r in per_layer_results])) if per_layer_results else 0.0
    max_ewu_s = max((r["ewu_elapsed_s"] for r in per_layer_results), default=0.0)
    recommend_ewu = bool(mean_delta >= 0.0005 and max_ewu_s < 30.0)

    payload = {
        "layers": per_layer_results,
        "mean_delta_holdout_cos": round(mean_delta, 6),
        "max_ewu_elapsed_s": round(max_ewu_s, 3),
        "recommend_ewu": recommend_ewu,
    }
    _atomic_write_json(work_dir / "ewu_ablation.json", payload)
    return payload


# ---------------------------------------------------------------------------
# 5. Stage 3 (--stage pass2): Resumable 64-Layer Sequential GGUF Assembly
# ---------------------------------------------------------------------------


def _write_tensor_bytes(fp: Any, file_offset: int, data: bytes, expected_len: int) -> None:
    if len(data) != expected_len:
        raise ValueError(f"Tensor byte length mismatch: got {len(data)}, expected {expected_len}")
    fp.seek(file_offset)
    fp.write(data)


@torch.no_grad()
def run_pass2(
    config: dict[str, Any],
    provider: Any,
    output_path: Path,
    work_dir: Path,
    cal_tokens: int = 4096,
    hold_tokens: int = 1024,
    seq_len: int = 128,
    tokenizer_json_path: str | None = None,
    chat_template_path: str | None = None,
    device: str | torch.device = "cpu",
    n_threads: int = 32,
    enable_ewu: bool = False,
    stop_after_layer: int | None = None,
    min_free_gb: float = MIN_FREE_DISK_GB,
    spare_alloc: dict[int, int] | None = None,
    recipe_json_path: Path | None = None,
    cal_source: str = "default",
) -> Path:
    """Run resumable sequential GGUF assembly from L-1, L0, L1..num_layers-1."""
    work_dir.mkdir(parents=True, exist_ok=True)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    dev = torch.device(device)
    pack_tensor = _get_pack_tensor()

    dim = int(config["hidden_size"])
    head = int(config["head_dim"])
    nq = int(config["num_attention_heads"])
    nkv = int(config["num_key_value_heads"])
    dense_mid = int(config["first_dense_intermediate_size"])
    shared = int(config["shared_intermediate_size"])
    mid = int(config["moe_intermediate_size"])
    num_layers = int(config["num_hidden_layers"])
    num_dense = int(config["num_dense_blocks"])
    full_exp = int(config["num_experts"])
    top_k = int(config["num_experts_per_tok"])
    scaling_factor = float(config["moe_routed_scaling_factor"])
    eps = float(config["rms_norm_eps"])

    if spare_alloc is None:
        spare_path = work_dir / "spare_allocation.json"
        if spare_path.exists():
            spare_json = json.loads(spare_path.read_text(encoding="utf-8"))
            spare_alloc = {int(i): int(k) for i, k in enumerate(spare_json["k_per_layer"])}
            h_bar_list = spare_json.get("H_bar", [0.0] * num_layers)
        else:
            spare_alloc = {l: (0 if l < num_dense else full_exp) for l in range(num_layers)}
            h_bar_list = [0.0] * num_layers
    else:
        h_bar_list = [0.0] * num_layers

    if recipe_json_path is not None:
        recipe = _build_recipe_from_json(config, recipe_json_path)
    else:
        recipe = _build_candidate_g_spare_recipe(config, spare_alloc)
    recipe.validate(config)
    plan = build_layout(config, recipe)
    by_name: dict[str, TensorPlan] = {t.name: t for t in plan}

    if tokenizer_json_path and Path(tokenizer_json_path).is_file():
        tok_data = json.loads(Path(tokenizer_json_path).read_text(encoding="utf-8"))
    else:
        tok_data, default_chat = make_synthetic_tokenizer(int(config["vocab_size"]))
    if chat_template_path and Path(chat_template_path).is_file():
        chat_template = Path(chat_template_path).read_text(encoding="utf-8")
    else:
        _, chat_template = make_synthetic_tokenizer(int(config["vocab_size"]))

    if cal_source == "candidate_h":
        from qa.calibration_h_data import build_candidate_h_token_batches  # noqa: E402

        raw_batches = build_candidate_h_token_batches(
            tokenizer_json_path=tokenizer_json_path,
            cal_tokens=cal_tokens,
            hold_tokens=hold_tokens,
            seq_len=seq_len,
        )
    else:
        raw_batches = build_phase4_token_batches(
            tokenizer_json_path=tokenizer_json_path,
            cal_tokens=cal_tokens,
            holdout_tokens=hold_tokens,
            seq_len=seq_len,
        )

    batches = _remap_fallback_token_batches(
        raw_batches,
        vocab_size=int(config["vocab_size"]),
        tokenizer_json_path=tokenizer_json_path,
    )
    cal_ids = torch.from_numpy(batches["calibration"]).long()
    hold_ids = torch.from_numpy(batches["holdout"]).long()
    cal_sha256 = str(batches["metadata"]["sha256"])
    token_freq = batches["token_freq"]
    n_tok_c = cal_ids.shape[0] * cal_ids.shape[1]
    r_tok = compute_token_rarity_weights(cal_ids, token_freq, device=dev)

    records = build_metadata_records(config, recipe, tok_data, chat_template, cal_sha256)
    moe_sum = sum(
        recipe.layer_specs[l].num_experts
        for l in range(num_layers)
        if not recipe.layer_specs[l].is_dense
    )
    preload_capacity = min(2048, max(1, moe_sum))
    preload_key = "ergo.expert_preload_order"
    initial_preload = [0xFFFFFFFF] * preload_capacity
    header = build_gguf_header(plan, [*records, array_record(preload_key, GGUF_UINT32, initial_preload)])
    base = align(len(header), ALIGNMENT)
    total_size = base + plan[-1].offset + align(plan[-1].nbytes, ALIGNMENT)
    header_sha = hashlib.sha256(header).hexdigest()

    partial_path = Path(str(output_path) + ".partial")
    ckpt_path = work_dir / "checkpoint.json"
    metrics_path = work_dir / "layer_metrics.jsonl"
    act_cal_path = work_dir / "activations_cal.pt"
    act_hold_path = work_dir / "activations_hold.pt"

    if ckpt_path.exists() and partial_path.exists():
        ckpt = json.loads(ckpt_path.read_text(encoding="utf-8"))
        if ckpt.get("header_sha256") != header_sha or ckpt.get("total_size") != total_size:
            raise ValueError("Checkpoint header mismatch with current recipe/config")
        last_completed = int(ckpt["last_completed_layer"])
        preload_counts: dict[str, int] = dict(ckpt.get("preload_counts", {}))
    else:
        with open(partial_path, "wb") as fp:
            fp.write(header)
            fp.truncate(total_size)
            fp.flush()
            os.fsync(fp.fileno())
        last_completed = -2
        preload_counts = {}

    def _check_disk_guard(stage_label: str) -> float:
        free_gb = get_tmp_free_gb(output_path.parent)
        if free_gb < min_free_gb:
            raise RuntimeError(
                f"Aborting at {stage_label}: free disk {free_gb:.2f} GB < {min_free_gb:.2f} GB"
            )
        return free_gb

    max_experts = max((s.num_experts for s in recipe.layer_specs.values() if not s.is_dense), default=0)

    with open(partial_path, "r+b") as fp:
        # Stage -1: Embeddings & LM Head
        if last_completed < -1:
            t0 = time.monotonic()
            free_gb = _check_disk_guard("emb")
            shard = provider.shard_for_stage(-1)
            chunk_rows = 16384

            tok_emb = shard.fetch_tensor("tok_embeddings.weight", n_threads=n_threads)
            h_ref_c = tok_emb[cal_ids].float()
            h_ref_h = tok_emb[hold_ids].float()

            # Quantize/dequantize only unique used token rows for h_c / h_h
            all_used_ids = torch.unique(torch.cat([cal_ids.reshape(-1), hold_ids.reshape(-1)]))
            _, uniq_dq = pack_tensor(
                tok_emb[all_used_ids].to(dev, torch.float32),
                recipe.token_embd_qtype,
                return_dequant=True,
            )
            assert uniq_dq is not None
            uniq_dq_cpu = uniq_dq.cpu().float()
            del uniq_dq
            h_c = uniq_dq_cpu[torch.searchsorted(all_used_ids, cal_ids)]
            h_h = uniq_dq_cpu[torch.searchsorted(all_used_ids, hold_ids)]
            del all_used_ids, uniq_dq_cpu

            te_plan = by_name["token_embd.weight"]
            fp.seek(base + te_plan.offset)
            written = 0
            for start in range(0, tok_emb.shape[0], chunk_rows):
                raw_b, _ = pack_tensor(
                    tok_emb[start : start + chunk_rows].to(dev, torch.float32),
                    recipe.token_embd_qtype,
                    return_dequant=False,
                )
                fp.write(raw_b)
                written += len(raw_b)
                del raw_b
            if written != te_plan.nbytes:
                raise ValueError(f"token_embd.weight wrote {written} != {te_plan.nbytes}")
            del tok_emb
            gc.collect()
            if dev.type == "cuda":
                torch.cuda.empty_cache()

            out_norm = shard.fetch_tensor("norm.weight", n_threads=n_threads)
            on_plan = by_name["output_norm.weight"]
            on_b, _ = pack_tensor(out_norm.to(dev, torch.float32), "F32", return_dequant=False)
            _write_tensor_bytes(fp, base + on_plan.offset, on_b, on_plan.nbytes)
            del out_norm, on_b

            out_head = shard.fetch_tensor("output.weight", n_threads=n_threads)
            oh_plan = by_name["output.weight"]
            fp.seek(base + oh_plan.offset)
            oh_written = 0
            for start in range(0, out_head.shape[0], chunk_rows):
                raw_b, _ = pack_tensor(
                    out_head[start : start + chunk_rows].to(dev, torch.float32),
                    recipe.output_qtype,
                    return_dequant=False,
                )
                fp.write(raw_b)
                oh_written += len(raw_b)
                del raw_b
            if oh_written != oh_plan.nbytes:
                raise ValueError(f"output.weight wrote {oh_written} != {oh_plan.nbytes}")
            del out_head
            gc.collect()
            if dev.type == "cuda":
                torch.cuda.empty_cache()

            fp.flush()
            os.fsync(fp.fileno())
            _atomic_torch_save(act_cal_path, h_c)
            _atomic_torch_save(act_hold_path, h_h)

            m_c = compute_metrics(h_ref_c, h_c)
            m_h = compute_metrics(h_ref_h, h_h)
            rec = {
                "stage": "emb",
                "layer": -1,
                "cos_cal": m_c["cos"],
                "cos_hold": m_h["cos"],
                "rel_l2": m_h["rel_l2"],
                "sqnr_db": m_h["sqnr_db"],
                "H_bar": 0.0,
                "k_l": 0,
                "elapsed_s": round(time.monotonic() - t0, 3),
                "df_tmp_free_gb": round(free_gb, 2),
                "ram_avail_gb": round(get_ram_available_gb(), 2),
            }
            with open(metrics_path, "a", encoding="utf-8") as mf:
                mf.write(json.dumps(rec) + "\n")
            print(
                f"[pass2] L-1/{num_layers-1} emb "
                f"cos_cal={rec['cos_cal']:.5f} cos_hold={rec['cos_hold']:.5f} "
                f"rel_l2={rec['rel_l2']:.5f} sqnr={rec['sqnr_db']:.2f}dB "
                f"dt={rec['elapsed_s']:.1f}s tmp_free={rec['df_tmp_free_gb']:.1f}GB "
                f"ram={rec['ram_avail_gb']:.1f}GiB",
                flush=True,
            )

            last_completed = -1
            _atomic_write_json(
                ckpt_path,
                {
                    "header_sha256": header_sha,
                    "total_size": total_size,
                    "last_completed_layer": last_completed,
                    "preload_counts": preload_counts,
                },
            )
            if stop_after_layer == -1:
                return partial_path

        h_c = torch.load(act_cal_path, map_location="cpu", weights_only=True)
        h_h = torch.load(act_hold_path, map_location="cpu", weights_only=True)

        for l_idx in range(last_completed + 1, num_layers):
            t0 = time.monotonic()
            free_gb = _check_disk_guard(f"layer-{l_idx}")
            spec = recipe.layer_specs[l_idx]
            shard = provider.shard_for_stage(l_idx)
            p = f"layers.{l_idx}."

            hc_dev = h_c.to(device=dev, dtype=torch.float32)
            hh_dev = h_h.to(device=dev, dtype=torch.float32)

            attn_norm = shard.fetch_tensor(p + "attention_norm.weight", n_threads=n_threads).to(dev)
            post_attn_norm = shard.fetch_tensor(p + "post_attention_norm.weight", n_threads=n_threads).to(dev)
            attn_res = shard.fetch_tensor(p + "post_attention_residual.scale", n_threads=n_threads).to(dev)
            ffn_norm = shard.fetch_tensor(p + "ffn_norm.weight", n_threads=n_threads).to(dev)
            post_ffn_norm = shard.fetch_tensor(p + "post_ffn_norm.weight", n_threads=n_threads).to(dev)
            ffn_res = shard.fetch_tensor(p + "post_ffn_residual.scale", n_threads=n_threads).to(dev)
            wqkv = orient_linear_torch(
                shard.fetch_tensor(p + "attention.wqkv.weight", n_threads=n_threads),
                dim,
                (nq + 2 * nkv) * head,
            ).to(dev)
            wo = orient_linear_torch(
                shard.fetch_tensor(p + "attention.wo.weight", n_threads=n_threads),
                nq * head,
                dim,
            ).to(dev)
            qn = shard.fetch_tensor(p + "attention.q_norm.weight", n_threads=n_threads).to(dev)
            kn = shard.fetch_tensor(p + "attention.k_norm.weight", n_threads=n_threads).to(dev)

            ha_ref_c, x_attn_norm_c, attn_ctx_c = attention_forward(
                hc_dev, attn_norm, wqkv, wo, qn, kn, post_attn_norm, attn_res, config, l_idx, return_intermediates=True
            )
            ha_ref_h = attention_forward(hh_dev, attn_norm, wqkv, wo, qn, kn, post_attn_norm, attn_res, config, l_idx)

            im_qkv = (x_attn_norm_c * x_attn_norm_c).mean(dim=0).clamp(min=1e-8)
            im_wo = (attn_ctx_c * attn_ctx_c).mean(dim=0).clamp(min=1e-8)
            qkv_b, wqkv_q = pack_tensor(wqkv, recipe.attn_qkv_qtype, imatrix=im_qkv, return_dequant=True)
            wo_b, wo_q = pack_tensor(wo, recipe.attn_output_qtype, imatrix=im_wo, return_dequant=True)
            assert wqkv_q is not None and wo_q is not None

            ha_comp_c = attention_forward(hc_dev, attn_norm, wqkv_q, wo_q, qn, kn, post_attn_norm, attn_res, config, l_idx)
            ha_comp_h = attention_forward(hh_dev, attn_norm, wqkv_q, wo_q, qn, kn, post_attn_norm, attn_res, config, l_idx)

            for dst_key, arr in (
                ("attn_norm", attn_norm),
                ("post_attn_norm", post_attn_norm),
                ("attn_residual", attn_res),
                ("ffn_norm", ffn_norm),
                ("post_ffn_norm", post_ffn_norm),
                ("ffn_residual", ffn_res),
                ("attn_q_norm", qn),
                ("attn_k_norm", kn),
            ):
                tp = by_name[f"blk.{l_idx}.{dst_key}.weight"]
                raw_b, _ = pack_tensor(arr, "F32", return_dequant=False)
                _write_tensor_bytes(fp, base + tp.offset, raw_b, tp.nbytes)

            tp_qkv = by_name[f"blk.{l_idx}.attn_qkv.weight"]
            _write_tensor_bytes(fp, base + tp_qkv.offset, qkv_b, tp_qkv.nbytes)
            tp_wo = by_name[f"blk.{l_idx}.attn_output.weight"]
            _write_tensor_bytes(fp, base + tp_wo.offset, wo_b, tp_wo.nbytes)
            del wqkv, wo, wqkv_q, wo_q, qkv_b, wo_b, x_attn_norm_c, attn_ctx_c

            x_ref_c = rms_norm(ha_ref_c.view(-1, dim), ffn_norm, eps=eps)
            x_ref_h = rms_norm(ha_ref_h.view(-1, dim), ffn_norm, eps=eps)
            x_comp_c = rms_norm(ha_comp_c.view(-1, dim), ffn_norm, eps=eps)
            x_comp_h = rms_norm(ha_comp_h.view(-1, dim), ffn_norm, eps=eps)

            if l_idx < num_dense:
                f_up = orient_linear_torch(
                    shard.fetch_tensor(p + "feed_forward.up.weight", n_threads=n_threads), dim, dense_mid
                ).to(dev)
                f_dn = orient_linear_torch(
                    shard.fetch_tensor(p + "feed_forward.down.weight", n_threads=n_threads), dense_mid, dim
                ).to(dev)
                y_ref_c = relu2(x_ref_c @ f_up.float().T) @ f_dn.float().T
                y_ref_h = relu2(x_ref_h @ f_up.float().T) @ f_dn.float().T
                h_ref_out_c = ergo_mix(y_ref_c.view(hc_dev.shape), post_ffn_norm, ha_ref_c, ffn_res, eps=eps)
                h_ref_out_h = ergo_mix(y_ref_h.view(hh_dev.shape), post_ffn_norm, ha_ref_h, ffn_res, eps=eps)

                h_act_c = relu2(x_comp_c @ f_up.float().T)
                im_up = (x_comp_c * x_comp_c).mean(dim=0).clamp(min=1e-8)
                im_dn = (h_act_c * h_act_c).mean(dim=0).clamp(min=1e-8)
                up_b, up_q = pack_tensor(f_up, recipe.ffn_up_qtype, imatrix=im_up, return_dequant=True)
                dn_b, dn_q = pack_tensor(f_dn, recipe.ffn_down_qtype, imatrix=im_dn, return_dequant=True)
                assert up_q is not None and dn_q is not None

                y_comp_c = relu2(x_comp_c @ up_q.T) @ dn_q.T
                y_comp_h = relu2(x_comp_h @ up_q.T) @ dn_q.T
                h_next_c = ergo_mix(y_comp_c.view(hc_dev.shape), post_ffn_norm, ha_comp_c, ffn_res, eps=eps)
                h_next_h = ergo_mix(y_comp_h.view(hh_dev.shape), post_ffn_norm, ha_comp_h, ffn_res, eps=eps)

                tp_up = by_name[f"blk.{l_idx}.ffn_up.weight"]
                _write_tensor_bytes(fp, base + tp_up.offset, up_b, tp_up.nbytes)
                tp_dn = by_name[f"blk.{l_idx}.ffn_down.weight"]
                _write_tensor_bytes(fp, base + tp_dn.offset, dn_b, tp_dn.nbytes)
                h_bar_l = 0.0
                del f_up, f_dn, up_q, dn_q, up_b, dn_b
            else:
                gate_k_raw = shard.fetch_tensor(p + "feed_forward.gate_kernel", n_threads=n_threads).to(dev)
                gate_k_gguf = orient_gate_kernel_torch(gate_k_raw, full_exp, dim)
                r_bias = shard.fetch_tensor(p + "feed_forward.router_bias", n_threads=n_threads).to(dev)
                exp_norm = shard.fetch_tensor(p + "feed_forward.expert_output_norm.scale", n_threads=n_threads).to(dev)
                sh_norm = shard.fetch_tensor(p + "feed_forward.shared_expert_output_norm.scale", n_threads=n_threads).to(dev)
                sh_up = orient_shared_proj_torch(
                    shard.fetch_tensor(p + "feed_forward.shared_up_proj", n_threads=n_threads),
                    dim,
                    shared,
                    transpose_square=getattr(provider, "real_ergo_orientation", True),
                ).to(dev)
                sh_dn = orient_shared_proj_torch(
                    shard.fetch_tensor(p + "feed_forward.shared_down_proj", n_threads=n_threads),
                    shared,
                    dim,
                    transpose_square=getattr(provider, "real_ergo_orientation", True),
                ).to(dev)

                # Route first so central layers only fetch active experts (+ extra up to k_l if needed)
                x_ref_all = torch.cat([x_ref_c, x_ref_h], dim=0)
                ti_ref, tw_ref, _ = sigmoid_topk_route(
                    x_ref_all, gate_k_gguf, r_bias, top_k=top_k, scaling_factor=scaling_factor
                )
                ti_comp, tw_comp, logits_comp = sigmoid_topk_route(
                    x_comp_c, gate_k_gguf, r_bias, top_k=top_k, scaling_factor=scaling_factor
                )
                h_bar_l, _ = compute_routing_entropy(tw_comp, top_k=top_k)

                k_l = spec.num_experts
                active_ref = set(ti_ref.reshape(-1).detach().cpu().tolist())
                active_comp = set(ti_comp.reshape(-1).detach().cpu().tolist())
                extra_exps: list[int] = []
                if k_l >= full_exp:
                    fetch_exps = list(range(full_exp))
                else:
                    if len(active_comp) < k_l:
                        need = k_l - len(active_comp)
                        fallback_score = (
                            logits_comp.mean(dim=0)
                            + r_bias.to(device=logits_comp.device, dtype=torch.float32)
                        ).detach().cpu()
                        inactive = [e for e in range(full_exp) if e not in active_comp]
                        extra_exps = sorted(
                            inactive, key=lambda e: (-float(fallback_score[e].item()), e)
                        )[:need]
                    fetch_exps = sorted(active_ref | active_comp | set(extra_exps))

                up_raw, dn_raw = shard.fetch_expert_slices(
                    p + "feed_forward.up_proj", p + "feed_forward.down_proj", fetch_exps, n_threads=n_threads
                )
                up_all = {e: orient_moe_expert_torch(t, dim, mid) for e, t in up_raw.items()}
                dn_all = {e: orient_moe_expert_torch(t, mid, dim) for e, t in dn_raw.items()}
                del up_raw, dn_raw

                # Reference output (BF16 on ha_ref)
                y_moe_ref = _eval_moe_subset(x_ref_all, up_all, dn_all, exp_norm, ti_ref, tw_ref, eps, dev)
                y_sh_ref = rms_norm(relu2(x_ref_all @ sh_up.float().T) @ sh_dn.float().T, sh_norm, eps=eps)
                y_ffn_ref = y_moe_ref + y_sh_ref
                h_ref_out_c = ergo_mix(y_ffn_ref[:n_tok_c].view(hc_dev.shape), post_ffn_norm, ha_ref_c, ffn_res, eps=eps)
                h_ref_out_h = ergo_mix(y_ffn_ref[n_tok_c:].view(hh_dev.shape), post_ffn_norm, ha_ref_h, ffn_res, eps=eps)

                # REAP + Token Rarity Weighting on x_comp_c
                vanilla_sal = np.zeros(full_exp, dtype=np.float64)
                rarity_sal = np.zeros(full_exp, dtype=np.float64)
                counts = np.zeros(full_exp, dtype=np.int64)
                idx_np = ti_comp.cpu().numpy()
                w_np = tw_comp.cpu().numpy()
                by_e_t: list[list[int]] = [[] for _ in range(full_exp)]
                by_e_w: list[list[float]] = [[] for _ in range(full_exp)]
                for t in range(n_tok_c):
                    for j in range(top_k):
                        ee = int(idx_np[t, j])
                        by_e_t[ee].append(t)
                        by_e_w[ee].append(float(w_np[t, j]))

                y_moe_comp_bf16 = torch.zeros((n_tok_c, dim), dtype=torch.float32, device=dev)
                for e in range(full_exp):
                    t_list = by_e_t[e]
                    if not t_list:
                        continue
                    t_arr = torch.tensor(t_list, dtype=torch.long, device=dev)
                    w_arr = torch.tensor(by_e_w[e], dtype=torch.float32, device=dev)
                    up_e = up_all[e].to(device=dev, dtype=torch.float32)
                    dn_e = dn_all[e].to(device=dev, dtype=torch.float32)
                    y_e = rms_norm(relu2(x_comp_c[t_arr] @ up_e.T) @ dn_e.T, exp_norm[e], eps=eps)
                    y_moe_comp_bf16.index_add_(0, t_arr, w_arr.unsqueeze(1) * y_e)
                    counts[e] = len(t_list)
                    norms = torch.linalg.norm(y_e, dim=-1)
                    vanilla_sal[e] = float((w_arr * norms).sum().item())
                    rarity_sal[e] = float((r_tok[t_arr] * w_arr * norms).sum().item())

                if k_l >= full_exp:
                    keep_orig = list(range(full_exp))
                elif len(active_comp) >= k_l:
                    scores = compute_reap_scores(vanilla_sal, rarity_sal, counts, use_rarity=True)
                    active_sorted = sorted(active_comp, key=lambda e: (-float(scores[e]), e))
                    keep_orig = sorted(active_sorted[:k_l])
                else:
                    keep_orig = sorted(list(active_comp) + extra_exps)

                keep_tensor = torch.tensor(keep_orig, dtype=torch.long, device=dev)
                c_gate = gate_k_gguf[keep_tensor].contiguous()
                c_bias = r_bias[keep_tensor].contiguous()
                c_expn = exp_norm[keep_tensor].contiguous()

                # Route on compressed router for imatrix, preload counts, and optional EWU
                x_comp_all = torch.cat([x_comp_c, x_comp_h], dim=0)
                ti_p, tw_p, _ = sigmoid_topk_route(
                    x_comp_all, c_gate, c_bias, top_k=top_k, scaling_factor=scaling_factor
                )

                ti_pc_np = ti_p[:n_tok_c].cpu().numpy()
                tw_pc_np = tw_p[:n_tok_c].cpu().numpy()
                kept_t: list[list[int]] = [[] for _ in range(k_l)]
                kept_w: list[list[float]] = [[] for _ in range(k_l)]
                for t in range(n_tok_c):
                    for j in range(top_k):
                        ee = int(ti_pc_np[t, j])
                        kept_t[ee].append(t)
                        kept_w[ee].append(float(tw_pc_np[t, j]))

                raw_im_up: dict[int, torch.Tensor] = {}
                raw_im_dn: dict[int, torch.Tensor] = {}
                dn_im_active: list[torch.Tensor] = []
                up_kept: dict[int, torch.Tensor] = {}
                dn_kept: dict[int, torch.Tensor] = {}
                en_kept: dict[int, torch.Tensor] = {}

                for new_e, orig_e in enumerate(keep_orig):
                    up_kept[new_e] = up_all[orig_e]
                    dn_kept[new_e] = dn_all[orig_e]
                    en_kept[new_e] = c_expn[new_e]
                    t_list = kept_t[new_e]
                    if t_list:
                        t_arr = torch.tensor(t_list, dtype=torch.long, device=dev)
                        raw_im_up[new_e] = (x_comp_c[t_arr] ** 2).mean(dim=0)
                        h_e = relu2(x_comp_c[t_arr] @ up_all[orig_e].to(dev).float().T)
                        d_im = (h_e * h_e).mean(dim=0)
                        raw_im_dn[new_e] = d_im
                        dn_im_active.append(d_im)
                        key_id = str(l_idx * max_experts + new_e)
                        preload_counts[key_id] = preload_counts.get(key_id, 0) + len(t_list)

                del up_all, dn_all
                global_im_up = (x_comp_c * x_comp_c).mean(dim=0).clamp(min=1e-8)
                global_im_dn = (
                    torch.stack(dn_im_active, dim=0).mean(dim=0).clamp(min=1e-8)
                    if dn_im_active
                    else torch.ones(mid, dtype=torch.float32, device=dev)
                )

                if enable_ewu and k_l < full_exp:
                    dn_kept = apply_local_ewu_down_proj(
                        dn_kept,
                        up_kept,
                        en_kept,
                        x_comp_c,
                        y_moe_comp_bf16,
                        ti_p[:n_tok_c],
                        tw_p[:n_tok_c],
                        eps=eps,
                    )

                # Shared expert quantization
                im_sh_up = global_im_up
                sh_act = relu2(x_comp_c @ sh_up.float().T)
                im_sh_dn = (sh_act * sh_act).mean(dim=0).clamp(min=1e-8)
                sh_up_b, sh_up_q = pack_tensor(sh_up, recipe.ffn_up_shexp_qtype, imatrix=im_sh_up, return_dequant=True)
                sh_dn_b, sh_dn_q = pack_tensor(sh_dn, recipe.ffn_down_shexp_qtype, imatrix=im_sh_dn, return_dequant=True)
                assert sh_up_q is not None and sh_dn_q is not None

                # Write router, norms, shared experts
                for dst_key, tensor_val, q_name, b_override in (
                    ("ffn_gate_inp", c_gate, "BF16", None),
                    ("exp_probs_b", c_bias, "F32", None),
                    ("ffn_exp_norm", c_expn, "F32", None),
                    ("ffn_shexp_norm", sh_norm, "F32", None),
                    ("ffn_up_shexp", sh_up, recipe.ffn_up_shexp_qtype, sh_up_b),
                    ("ffn_down_shexp", sh_dn, recipe.ffn_down_shexp_qtype, sh_dn_b),
                ):
                    tp = by_name[f"blk.{l_idx}.{dst_key}.weight"]
                    if b_override is None:
                        raw_b, _ = pack_tensor(tensor_val, q_name, return_dequant=False)
                    else:
                        raw_b = b_override
                    _write_tensor_bytes(fp, base + tp.offset, raw_b, tp.nbytes)

                # Pack & write routed experts in order 0..k_l-1 (stream 1 expert at a time to bound VRAM)
                tp_upx = by_name[f"blk.{l_idx}.ffn_up_exps.weight"]
                tp_dnx = by_name[f"blk.{l_idx}.ffn_down_exps.weight"]
                up_exp_bytes = tp_upx.nbytes // k_l
                dn_exp_bytes = tp_dnx.nbytes // k_l
                assert tp_upx.nbytes == up_exp_bytes * k_l
                assert tp_dnx.nbytes == dn_exp_bytes * k_l

                y_moe_q = torch.zeros((x_comp_all.shape[0], dim), dtype=torch.float32, device=dev)
                ti_pall_np = ti_p.cpu().numpy()
                tw_pall_np = tw_p.cpu().numpy()
                all_t: list[list[int]] = [[] for _ in range(k_l)]
                all_w: list[list[float]] = [[] for _ in range(k_l)]
                for t in range(x_comp_all.shape[0]):
                    for j in range(top_k):
                        ee = int(ti_pall_np[t, j])
                        all_t[ee].append(t)
                        all_w[ee].append(float(tw_pall_np[t, j]))

                for new_e in range(k_l):
                    cnt = len(kept_t[new_e])
                    im_u = compute_damped_imatrix(raw_im_up.get(new_e, global_im_up), global_im_up, cnt)
                    im_d = compute_damped_imatrix(raw_im_dn.get(new_e, global_im_dn), global_im_dn, cnt)
                    u_cpu = up_kept.pop(new_e)
                    d_cpu = dn_kept.pop(new_e)
                    ub, uq = pack_tensor(u_cpu.to(dev), spec.up_qtype, imatrix=im_u, return_dequant=True)
                    db, dq = pack_tensor(d_cpu.to(dev), spec.down_qtype, imatrix=im_d, return_dequant=True)
                    assert uq is not None and dq is not None
                    _write_tensor_bytes(fp, base + tp_upx.offset + new_e * up_exp_bytes, ub, up_exp_bytes)
                    _write_tensor_bytes(fp, base + tp_dnx.offset + new_e * dn_exp_bytes, db, dn_exp_bytes)
                    if all_t[new_e]:
                        t_arr = torch.tensor(all_t[new_e], dtype=torch.long, device=dev)
                        w_arr = torch.tensor(all_w[new_e], dtype=torch.float32, device=dev)
                        y_e = rms_norm(relu2(x_comp_all[t_arr] @ uq.T) @ dq.T, c_expn[new_e], eps=eps)
                        y_moe_q.index_add_(0, t_arr, w_arr.unsqueeze(1) * y_e)
                        del t_arr, w_arr, y_e
                    del u_cpu, d_cpu, ub, db, uq, dq

                del up_kept, dn_kept
                y_sh_q = rms_norm(relu2(x_comp_all @ sh_up_q.T) @ sh_dn_q.T, sh_norm, eps=eps)
                y_ffn_q = y_moe_q + y_sh_q
                h_next_c = ergo_mix(y_ffn_q[:n_tok_c].view(hc_dev.shape), post_ffn_norm, ha_comp_c, ffn_res, eps=eps)
                h_next_h = ergo_mix(y_ffn_q[n_tok_c:].view(hh_dev.shape), post_ffn_norm, ha_comp_h, ffn_res, eps=eps)
                del sh_up_q, sh_dn_q, sh_up, sh_dn
                del gate_k_raw, gate_k_gguf, r_bias, exp_norm, sh_norm
                del c_gate, c_bias, c_expn, raw_im_up, raw_im_dn, dn_im_active
                del x_ref_all, x_comp_all, y_moe_ref, y_sh_ref, y_ffn_ref, y_moe_comp_bf16, y_moe_q, y_sh_q, y_ffn_q

            fp.flush()
            os.fsync(fp.fileno())

            h_c = h_next_c.cpu()
            h_h = h_next_h.cpu()
            _atomic_torch_save(act_cal_path, h_c)
            _atomic_torch_save(act_hold_path, h_h)

            m_c = compute_metrics(h_ref_out_c.cpu(), h_c)
            m_h = compute_metrics(h_ref_out_h.cpu(), h_h)
            rec = {
                "stage": "dense" if l_idx < num_dense else "moe",
                "layer": l_idx,
                "cos_cal": m_c["cos"],
                "cos_hold": m_h["cos"],
                "rel_l2": m_h["rel_l2"],
                "sqnr_db": m_h["sqnr_db"],
                "H_bar": round(float(h_bar_l if h_bar_l else h_bar_list[l_idx]), 6),
                "k_l": spec.num_experts,
                "up_qtype": spec.up_qtype,
                "down_qtype": spec.down_qtype,
                "elapsed_s": round(time.monotonic() - t0, 3),
                "df_tmp_free_gb": round(get_tmp_free_gb(output_path.parent), 2),
                "ram_avail_gb": round(get_ram_available_gb(), 2),
            }
            with open(metrics_path, "a", encoding="utf-8") as mf:
                mf.write(json.dumps(rec) + "\n")
            print(
                f"[pass2] L{l_idx:02d}/{num_layers-1} k={spec.num_experts} "
                f"cos_cal={rec['cos_cal']:.5f} cos_hold={rec['cos_hold']:.5f} "
                f"rel_l2={rec['rel_l2']:.5f} sqnr={rec['sqnr_db']:.2f}dB "
                f"dt={rec['elapsed_s']:.1f}s tmp_free={rec['df_tmp_free_gb']:.1f}GB "
                f"ram={rec['ram_avail_gb']:.1f}GiB",
                flush=True,
            )

            last_completed = l_idx
            _atomic_write_json(
                ckpt_path,
                {
                    "header_sha256": header_sha,
                    "total_size": total_size,
                    "last_completed_layer": last_completed,
                    "preload_counts": preload_counts,
                },
            )
            gc.collect()
            if dev.type == "cuda":
                torch.cuda.empty_cache()

            if stop_after_layer is not None and l_idx == stop_after_layer:
                return partial_path

        # Finalize header with populated ergo.expert_preload_order
        sorted_preload = [
            int(k)
            for k, _ in sorted(preload_counts.items(), key=lambda kv: (-kv[1], int(kv[0])))[:preload_capacity]
        ]
        sorted_preload += [0xFFFFFFFF] * (preload_capacity - len(sorted_preload))
        final_header = build_gguf_header(plan, [*records, array_record(preload_key, GGUF_UINT32, sorted_preload)])
        if align(len(final_header), ALIGNMENT) != base:
            raise RuntimeError("Final GGUF header alignment shifted")
        fp.seek(0)
        fp.write(final_header)
        fp.flush()
        os.fsync(fp.fileno())

    partial_path.replace(output_path)
    return output_path


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Phase 4 GPU streaming GGUF assembler for Ergo 1.1T")
    parser.add_argument("--stage", required=True, choices=["pass1", "ewu-test", "pass2"])
    parser.add_argument("--mode", default="real", choices=["real", "synthetic"])
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--work-dir", type=Path, default=Path("/tmp/ergo-phase4-work"))
    parser.add_argument("--output", type=Path, default=Path("/tmp/ergo-compact.gguf"))
    parser.add_argument("--tokenizer-json", type=str, default=None)
    parser.add_argument("--chat-template", type=str, default=None)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--threads", type=int, default=32)
    parser.add_argument("--pass1-tokens", type=int, default=256)
    parser.add_argument("--cal-tokens", type=int, default=4096)
    parser.add_argument("--hold-tokens", type=int, default=1024)
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument("--ewu-layers", type=str, default="20,40")
    parser.add_argument("--enable-ewu", action="store_true")
    parser.add_argument("--stop-after-layer", type=int, default=None)
    parser.add_argument("--min-free-gb", type=float, default=MIN_FREE_DISK_GB)
    parser.add_argument("--recipe-json", type=Path, default=None)
    parser.add_argument("--cal-source", default="default", choices=["default", "candidate_h"])
    args = parser.parse_args(argv)

    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    provider: Any = (
        RemoteErgoShardProvider(num_layers=int(cfg["num_hidden_layers"]))
        if args.mode == "real"
        else SyntheticShardProvider(cfg)
    )

    if args.stage == "pass1":
        num_layers = int(cfg["num_hidden_layers"])
        num_dense = int(cfg["num_dense_blocks"])
        full_exp = int(cfg["num_experts"])
        top_k = int(cfg["num_experts_per_tok"])
        if full_exp == 256 and num_layers == 64:
            central_layers = list(range(5, 60))
            k_min = 112
            k_max = 224
            target_sum = 8470
        else:
            moe_layers = list(range(num_dense, num_layers))
            central_layers = moe_layers[1:-1] if len(moe_layers) > 2 else moe_layers
            k_min = max(top_k, round(112 * full_exp / 256))
            k_max = min(full_exp, round(224 * full_exp / 256))
            target_sum = len(central_layers) * max(k_min, min(k_max, round(154 * full_exp / 256)))

        res = run_pass1(
            cfg,
            provider,
            args.work_dir,
            pass1_tokens=args.pass1_tokens,
            seq_len=args.seq_len if args.pass1_tokens % args.seq_len == 0 else 64,
            tokenizer_json_path=args.tokenizer_json,
            device=args.device,
            n_threads=args.threads,
            central_layers=central_layers,
            target_sum=target_sum,
            k_min=k_min,
            k_max=k_max,
        )
        print(json.dumps({"stage": "pass1", "central_sum": res["central_sum"]}, indent=2))
    elif args.stage == "ewu-test":
        layers = [int(x.strip()) for x in args.ewu_layers.split(",") if x.strip()]
        res = run_ewu_test(
            cfg,
            provider,
            args.work_dir,
            ewu_layers=layers,
            cal_tokens=args.cal_tokens,
            hold_tokens=args.hold_tokens,
            seq_len=args.seq_len,
            tokenizer_json_path=args.tokenizer_json,
            device=args.device,
            n_threads=args.threads,
            cal_source=args.cal_source,
        )
        print(json.dumps(res, indent=2))
    else:
        out = run_pass2(
            cfg,
            provider,
            args.output,
            args.work_dir,
            cal_tokens=args.cal_tokens,
            hold_tokens=args.hold_tokens,
            seq_len=args.seq_len,
            tokenizer_json_path=args.tokenizer_json,
            chat_template_path=args.chat_template,
            device=args.device,
            n_threads=args.threads,
            enable_ewu=args.enable_ewu,
            stop_after_layer=args.stop_after_layer,
            min_free_gb=args.min_free_gb,
            recipe_json_path=args.recipe_json,
            cal_source=args.cal_source,
        )
        print(json.dumps({"stage": "pass2", "output": str(out)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
