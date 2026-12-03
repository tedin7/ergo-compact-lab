#!/usr/bin/env python3
"""FASE 4 resumable 1-layer-at-a-time streaming GGUF assembler for Amazon Ergo.

Streams 1 BF16 shard at a time from Amazon-FMR/Ergo-bf16 (or generates
deterministic synthetic shards), propagates sequential calibration activations,
applies per-layer REAP/REAM expert reduction + quants.c encoding with imatrix,
writes tensors directly to pre-computed GGUF v3 offsets (ALIGNMENT=16384),
and checkpoints per-layer state for instant resume after interruption.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import ctypes
from dataclasses import dataclass, field
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple
import urllib.error
import urllib.request

import numpy as np

# Allow running directly as a script from any cwd
_LAB_ROOT = Path(__file__).resolve().parent.parent
if str(_LAB_ROOT) not in sys.path:
    sys.path.insert(0, str(_LAB_ROOT))

from tournament.compressors import (  # noqa: E402
    compress_ream,
    compress_reap,
    cosine_similarity,
    dense_ffn_forward,
    moe_ffn_forward,
    orient_gate_kernel,
    orient_linear,
    orient_moe_experts,
    relu2,
    rms_norm,
    sigmoid_topk_route,
)

# ---------------------------------------------------------------------------
# GGUF v3 & Quantization Constants
# ---------------------------------------------------------------------------

ALIGNMENT = 16384
GGUF_MAGIC = b"GGUF"
GGUF_VERSION = 3

GGUF_UINT8 = 0
GGUF_INT8 = 1
GGUF_UINT16 = 2
GGUF_INT16 = 3
GGUF_UINT32 = 4
GGUF_INT32 = 5
GGUF_FLOAT32 = 6
GGUF_BOOL = 7
GGUF_STRING = 8
GGUF_ARRAY = 9
GGUF_UINT64 = 10
GGUF_INT64 = 11
GGUF_FLOAT64 = 12

QTYPE_F32 = 0
QTYPE_F16 = 1
QTYPE_Q4_0 = 2
QTYPE_Q4_1 = 3
QTYPE_Q8_0 = 8
QTYPE_Q2_K = 10
QTYPE_Q4_K = 12
QTYPE_Q8_K = 15
QTYPE_IQ2_XXS = 16
QTYPE_BF16 = 30

QTYPE_IDS: Dict[str, int] = {
    "F32": QTYPE_F32,
    "F16": QTYPE_F16,
    "Q8_0": QTYPE_Q8_0,
    "Q2_K": QTYPE_Q2_K,
    "Q4_K": QTYPE_Q4_K,
    "Q8_K": QTYPE_Q8_K,
    "IQ2_XXS": QTYPE_IQ2_XXS,
    "BF16": QTYPE_BF16,
}

QTYPE_NAMES: Dict[int, str] = {v: k for k, v in QTYPE_IDS.items()}

QTYPE_LAYOUT: Dict[int, Tuple[int, int]] = {
    QTYPE_F32: (1, 4),
    QTYPE_F16: (1, 2),
    QTYPE_Q8_0: (32, 34),
    QTYPE_Q2_K: (256, 84),
    QTYPE_Q4_K: (256, 144),
    QTYPE_Q8_K: (256, 292),
    QTYPE_IQ2_XXS: (256, 66),
    QTYPE_BF16: (1, 2),
}

HF_REPO = "Amazon-FMR/Ergo-bf16"
REVISION = "5700ec7df58ec686f71aff5705e640c03aa530f9"
DEFAULT_CONFIG_PATH = _LAB_ROOT / "audit" / "config.json"
DEFAULT_INDEX_PATH = _LAB_ROOT / "audit" / "model.safetensors.index.json"
DEFAULT_QUANTS_C = Path("/tmp/ds4-runtime/gguf-tools/quants.c")
DEFAULT_BUILD_DIR = Path(__file__).resolve().parent / "_build"

SUPPORTED_TOKEN_EMBD_QTYPES = {"F32", "Q8_0", "Q4_K"}
SUPPORTED_NON_ROUTED_QTYPES = {"BF16", "Q8_0", "Q4_K"}
SUPPORTED_ROUTED_QTYPES = {"IQ2_XXS", "Q2_K", "Q4_K", "Q8_0", "BF16"}


def align(value: int, alignment: int = ALIGNMENT) -> int:
    return (value + alignment - 1) // alignment * alignment


def qtype_nbytes(qtype: int, shape: Sequence[int]) -> int:
    block, block_bytes = QTYPE_LAYOUT[qtype]
    if not shape or shape[0] % block != 0:
        raise ValueError(f"shape {tuple(shape)} is incompatible with {QTYPE_NAMES.get(qtype, qtype)}")
    prod = 1
    for dim in shape[1:]:
        prod *= int(dim)
    return (int(shape[0]) // block) * block_bytes * prod


# ---------------------------------------------------------------------------
# GGUF Binary Packing & Parsing
# ---------------------------------------------------------------------------


def pack_string(value: str | bytes) -> bytes:
    data = value.encode("utf-8") if isinstance(value, str) else value
    return struct.pack("<Q", len(data)) + data


def kv_string(key: str, value: str) -> bytes:
    return pack_string(key) + struct.pack("<I", GGUF_STRING) + pack_string(value)


def kv_u32(key: str, value: int) -> bytes:
    return pack_string(key) + struct.pack("<II", GGUF_UINT32, int(value))


def kv_f32(key: str, value: float) -> bytes:
    return pack_string(key) + struct.pack("<If", GGUF_FLOAT32, float(value))


def kv_bool(key: str, value: bool) -> bytes:
    return pack_string(key) + struct.pack("<IB", GGUF_BOOL, int(bool(value)))


def array_record(key: str, kind: int, values: Sequence[Any]) -> bytes:
    header = pack_string(key) + struct.pack("<IIQ", GGUF_ARRAY, kind, len(values))
    if kind == GGUF_STRING:
        return header + b"".join(pack_string(v) for v in values)
    fmt = {
        GGUF_UINT32: "I",
        GGUF_INT32: "i",
        GGUF_FLOAT32: "f",
        GGUF_UINT64: "Q",
    }[kind]
    return header + struct.pack(f"<{len(values)}{fmt}", *values)


def _read_exact(fp: Any, n: int) -> bytes:
    data = fp.read(n)
    if len(data) != n:
        raise EOFError(f"Unexpected EOF: wanted {n} bytes, got {len(data)}")
    return data


def _read_gguf_str(fp: Any) -> str:
    n = struct.unpack("<Q", _read_exact(fp, 8))[0]
    return _read_exact(fp, n).decode("utf-8")


def _read_gguf_scalar(fp: Any, vtype: int) -> Any:
    if vtype == GGUF_UINT8:
        return struct.unpack("<B", _read_exact(fp, 1))[0]
    if vtype == GGUF_INT8:
        return struct.unpack("<b", _read_exact(fp, 1))[0]
    if vtype == GGUF_UINT16:
        return struct.unpack("<H", _read_exact(fp, 2))[0]
    if vtype == GGUF_INT16:
        return struct.unpack("<h", _read_exact(fp, 2))[0]
    if vtype == GGUF_UINT32:
        return struct.unpack("<I", _read_exact(fp, 4))[0]
    if vtype == GGUF_INT32:
        return struct.unpack("<i", _read_exact(fp, 4))[0]
    if vtype == GGUF_FLOAT32:
        return struct.unpack("<f", _read_exact(fp, 4))[0]
    if vtype == GGUF_BOOL:
        return bool(struct.unpack("<B", _read_exact(fp, 1))[0])
    if vtype == GGUF_STRING:
        return _read_gguf_str(fp)
    if vtype == GGUF_UINT64:
        return struct.unpack("<Q", _read_exact(fp, 8))[0]
    if vtype == GGUF_INT64:
        return struct.unpack("<q", _read_exact(fp, 8))[0]
    if vtype == GGUF_FLOAT64:
        return struct.unpack("<d", _read_exact(fp, 8))[0]
    raise ValueError(f"Unsupported GGUF value type: {vtype}")


def parse_gguf_file(path: Path | str) -> Dict[str, Any]:
    """Parse a GGUF v3 file header, metadata KVs, and tensor descriptors."""
    p = Path(path)
    file_size = p.stat().st_size
    with open(p, "rb") as fp:
        magic = _read_exact(fp, 4)
        if magic != GGUF_MAGIC:
            raise ValueError(f"Invalid GGUF magic: {magic!r}")
        version, n_tensors, n_kv = struct.unpack("<IQQ", _read_exact(fp, 20))
        if version != GGUF_VERSION:
            raise ValueError(f"Unsupported GGUF version: {version}")
        kv: Dict[str, Any] = {}
        for _ in range(n_kv):
            key = _read_gguf_str(fp)
            vtype = struct.unpack("<I", _read_exact(fp, 4))[0]
            if vtype == GGUF_ARRAY:
                elem_type, count = struct.unpack("<IQ", _read_exact(fp, 12))
                kv[key] = [_read_gguf_scalar(fp, elem_type) for _ in range(count)]
            else:
                kv[key] = _read_gguf_scalar(fp, vtype)
        tensors: List[Dict[str, Any]] = []
        for _ in range(n_tensors):
            name = _read_gguf_str(fp)
            ndim = struct.unpack("<I", _read_exact(fp, 4))[0]
            shape = struct.unpack(f"<{ndim}Q", _read_exact(fp, 8 * ndim))
            qtype, offset = struct.unpack("<IQ", _read_exact(fp, 12))
            tensors.append({
                "name": name,
                "shape": shape,
                "qtype": qtype,
                "qtype_name": QTYPE_NAMES.get(qtype, str(qtype)),
                "offset": offset,
                "nbytes": qtype_nbytes(qtype, shape),
            })
        header_end = fp.tell()
        alignment = int(kv.get("general.alignment", 32))
        data_offset = align(header_end, alignment)
    return {
        "version": version,
        "n_tensors": n_tensors,
        "n_kv": n_kv,
        "kv": kv,
        "tensors": tensors,
        "header_end": header_end,
        "alignment": alignment,
        "data_offset": data_offset,
        "file_size": file_size,
    }


# ---------------------------------------------------------------------------
# Compiled quants.c ctypes Wrapper
# ---------------------------------------------------------------------------


class QuantsEncoder:
    """Thread-safe wrapper around ds4-runtime/gguf-tools/quants.c."""

    def __init__(
        self,
        quants_c_path: Path = DEFAULT_QUANTS_C,
        build_dir: Path = DEFAULT_BUILD_DIR,
    ) -> None:
        self.lib = self._compile_and_load(Path(quants_c_path), Path(build_dir))
        self.lib.ds4q_quantize_init(QTYPE_IQ2_XXS)

    @staticmethod
    def _compile_and_load(src: Path, build_dir: Path) -> ctypes.CDLL:
        if not src.is_file():
            raise FileNotFoundError(f"quants.c not found at {src}")
        build_dir.mkdir(parents=True, exist_ok=True)
        so_path = build_dir / "libds4quants.so"
        if not so_path.exists() or so_path.stat().st_mtime < src.stat().st_mtime:
            cc = shutil.which("cc") or shutil.which("gcc")
            if cc is None:
                raise RuntimeError("No C compiler (cc/gcc) found to compile quants.c")
            tmp_so = build_dir / f"libds4quants.{os.getpid()}.so"
            cmd = [cc, "-O3", "-shared", "-fPIC", "-std=c11", str(src), "-lm", "-pthread", "-o", str(tmp_so)]
            res = subprocess.run(cmd, capture_output=True, text=True)
            if res.returncode != 0:
                raise RuntimeError(f"Failed compiling quants.c: {res.stderr}")
            tmp_so.replace(so_path)

        lib = ctypes.CDLL(str(so_path))
        lib.ds4q_quantize_init.argtypes = [ctypes.c_int]
        lib.ds4q_quantize_init.restype = None
        lib.ds4q_quantize_chunk.argtypes = [
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_float),
        ]
        lib.ds4q_quantize_chunk.restype = ctypes.c_size_t
        return lib

    def encode_2d(
        self,
        array: np.ndarray,
        qtype: int,
        imatrix: Optional[np.ndarray] = None,
    ) -> bytes:
        """Encode a 2D (or 1D for F32/BF16) float32 array to GGUF tensor bytes."""
        if qtype == QTYPE_F32:
            return np.ascontiguousarray(array, dtype="<f4").tobytes()
        if qtype == QTYPE_F16:
            return np.ascontiguousarray(array, dtype="<f2").tobytes()
        if qtype == QTYPE_BF16:
            values = np.ascontiguousarray(array, dtype="<f4")
            bits = values.view(np.uint32)
            rounded = bits + np.uint32(0x7FFF) + ((bits >> 16) & 1)
            return (rounded >> 16).astype("<u2").tobytes()
        if array.ndim < 2:
            raise ValueError(f"Cannot quantize rank-{array.ndim} tensor as {QTYPE_NAMES[qtype]}")

        ncols = int(array.shape[-1])
        nrows = int(array.size // ncols)
        expected = qtype_nbytes(qtype, (ncols, nrows))
        arr = np.ascontiguousarray(array.reshape(nrows, ncols), dtype=np.float32)

        if qtype == QTYPE_IQ2_XXS and (imatrix is None or not np.any(imatrix > 0.0)):
            imatrix = np.square(arr, dtype=np.float32).sum(axis=0, dtype=np.float32)
            if not np.any(imatrix > 0.0):
                imatrix = np.ones(ncols, dtype=np.float32)

        if imatrix is not None:
            imp = np.ascontiguousarray(imatrix, dtype=np.float32)
            if imp.size != ncols:
                raise ValueError(f"imatrix size {imp.size} != ncols {ncols}")
            if not np.all(np.isfinite(imp)):
                raise ValueError("Non-finite imatrix values")
            imp = np.maximum(imp, 1e-12)
            imp_ptr = imp.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        else:
            imp_ptr = None

        output = np.empty(expected, dtype=np.uint8)
        written = self.lib.ds4q_quantize_chunk(
            qtype,
            arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            output.ctypes.data,
            0,
            nrows,
            ncols,
            imp_ptr,
        )
        if written != expected:
            raise RuntimeError(f"ds4q_quantize_chunk wrote {written} bytes, expected {expected}")
        return output.tobytes()

    def encode_experts(
        self,
        experts: np.ndarray,
        qtype: int,
        imatrix_per_expert: Optional[np.ndarray] = None,
        threads: int = 4,
    ) -> bytes:
        """Encode 3D expert tensor [n_experts, rows, cols] in parallel."""
        n_exp = int(experts.shape[0])
        if n_exp == 0:
            return b""

        def _encode_one(i: int) -> bytes:
            imp = imatrix_per_expert[i] if imatrix_per_expert is not None else None
            return self.encode_2d(experts[i], qtype, imatrix=imp)

        if threads <= 1 or n_exp == 1:
            return b"".join(_encode_one(i) for i in range(n_exp))

        chunks: List[bytes] = []
        with ThreadPoolExecutor(max_workers=min(threads, n_exp)) as pool:
            for data in pool.map(_encode_one, range(n_exp)):
                chunks.append(data)
        return b"".join(chunks)


# ---------------------------------------------------------------------------
# Recipe & Layout Planning
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LayerSpec:
    layer_idx: int
    is_dense: bool
    num_experts: int
    method: str  # "reap" or "ream"
    up_qtype: str
    down_qtype: str


@dataclass
class Recipe:
    token_embd_qtype: str = "Q8_0"
    output_qtype: str = "Q8_0"
    attn_qkv_qtype: str = "Q4_K"
    attn_output_qtype: str = "Q4_K"
    ffn_up_qtype: str = "Q8_0"
    ffn_down_qtype: str = "Q8_0"
    ffn_up_shexp_qtype: str = "Q4_K"
    ffn_down_shexp_qtype: str = "Q4_K"
    layer_specs: Dict[int, LayerSpec] = field(default_factory=dict)

    def validate(self, config: Dict[str, Any]) -> None:
        if self.token_embd_qtype not in SUPPORTED_TOKEN_EMBD_QTYPES:
            raise ValueError(f"Unsupported token_embd qtype: {self.token_embd_qtype}")
        for qt_name in (
            self.output_qtype,
            self.attn_qkv_qtype,
            self.attn_output_qtype,
            self.ffn_up_qtype,
            self.ffn_down_qtype,
            self.ffn_up_shexp_qtype,
            self.ffn_down_shexp_qtype,
        ):
            if qt_name not in SUPPORTED_NON_ROUTED_QTYPES:
                raise ValueError(f"Unsupported non-routed qtype: {qt_name}")
        num_layers = int(config["num_hidden_layers"])
        num_dense = int(config["num_dense_blocks"])
        top_k = int(config["num_experts_per_tok"])
        for l_idx in range(num_layers):
            spec = self.layer_specs[l_idx]
            if l_idx < num_dense:
                if not spec.is_dense:
                    raise ValueError(f"Layer {l_idx} must be dense")
            else:
                if spec.is_dense:
                    raise ValueError(f"Layer {l_idx} must be MoE")
                if spec.num_experts < top_k:
                    raise ValueError(
                        f"Layer {l_idx} num_experts ({spec.num_experts}) < top_k ({top_k})"
                    )
                if spec.method not in ("reap", "ream"):
                    raise ValueError(f"Layer {l_idx} invalid method {spec.method!r}")
                if spec.up_qtype not in SUPPORTED_ROUTED_QTYPES:
                    raise ValueError(f"Layer {l_idx} invalid up_qtype {spec.up_qtype}")
                if spec.down_qtype not in SUPPORTED_ROUTED_QTYPES:
                    raise ValueError(f"Layer {l_idx} invalid down_qtype {spec.down_qtype}")


def is_edge_layer(layer_idx: int, num_hidden_layers: int, num_dense_blocks: int) -> bool:
    if layer_idx < num_dense_blocks:
        return False
    if num_hidden_layers >= 10:
        return (1 <= layer_idx <= 4) or (num_hidden_layers - 4 <= layer_idx < num_hidden_layers)
    return layer_idx == num_dense_blocks or layer_idx == num_hidden_layers - 1


def _resolve_expert_count(zone_cfg: Dict[str, Any], full_experts: int, top_k: int) -> int:
    if "num_experts" in zone_cfg:
        return max(top_k, min(full_experts, int(zone_cfg["num_experts"])))
    if "keep_k_256" in zone_cfg:
        k256 = int(zone_cfg["keep_k_256"])
        if full_experts == 256:
            return max(top_k, min(256, k256))
        scaled = round(k256 * full_experts / 256.0)
        return max(top_k, min(full_experts, scaled))
    return full_experts


def _normalize_method(method: str) -> str:
    m = method.strip().lower()
    if m.startswith("reap"):
        return "reap"
    if m.startswith("ream"):
        return "ream"
    raise ValueError(f"Unsupported compression method {method!r}; expected 'reap' or 'ream'")


def load_recipe(
    recipe_path: Optional[Path | str],
    config: Dict[str, Any],
    cli_overrides: Optional[Dict[str, Any]] = None,
) -> Recipe:
    """Load recipe from Phase 2 results.json or explicit recipe JSON + CLI overrides."""
    raw: Dict[str, Any] = {}
    if recipe_path is not None:
        data = json.loads(Path(recipe_path).read_text(encoding="utf-8"))
        if "decision" in data and isinstance(data["decision"], dict):
            winner = data["decision"].get("winner")
            if not winner:
                raise ValueError("Phase 2 results.json has no decision.winner")
            raw = dict(winner)
            if "layer_overrides" in data:
                raw["layer_overrides"] = data["layer_overrides"]
        else:
            raw = data

    if cli_overrides:
        for k, v in cli_overrides.items():
            if v is not None:
                raw[k] = v

    policy = raw.get("non_routed_policy", "hybrid_q4k_q80")
    if policy == "all_q80":
        defaults = ("Q8_0", "Q8_0", "Q8_0", "Q8_0", "Q8_0", "Q8_0", "Q8_0", "Q8_0")
    elif policy == "hybrid_q4k_q80":
        defaults = ("Q8_0", "Q8_0", "Q4_K", "Q4_K", "Q8_0", "Q8_0", "Q4_K", "Q4_K")
    elif policy == "candidate_g":
        defaults = ("Q8_0", "Q8_0", "Q8_0", "Q8_0", "Q8_0", "Q8_0", "Q4_K", "Q4_K")
    elif policy == "all_q4k":
        defaults = ("Q4_K", "Q4_K", "Q4_K", "Q4_K", "Q4_K", "Q4_K", "Q4_K", "Q4_K")
    elif policy in ("bf16", "unquantized"):
        defaults = ("F32", "BF16", "BF16", "BF16", "BF16", "BF16", "BF16", "BF16")
    else:
        raise ValueError(f"Unknown non_routed_policy: {policy!r}")

    edge_cfg = dict(raw.get("edge", {}))
    central_cfg = dict(raw.get("central", {}))

    if "edge_experts" in raw:
        edge_cfg["num_experts"] = raw["edge_experts"]
    if "central_experts" in raw:
        central_cfg["num_experts"] = raw["central_experts"]
    if "edge_method" in raw:
        edge_cfg["method"] = raw["edge_method"]
    if "central_method" in raw:
        central_cfg["method"] = raw["central_method"]
    if "up_qtype" in raw:
        edge_cfg.setdefault("up_qtype", raw["up_qtype"])
        central_cfg.setdefault("up_qtype", raw["up_qtype"])
    if "down_qtype" in raw:
        edge_cfg.setdefault("down_qtype", raw["down_qtype"])
        central_cfg.setdefault("down_qtype", raw["down_qtype"])

    full_exp = int(config["num_experts"])
    top_k = int(config["num_experts_per_tok"])
    num_layers = int(config["num_hidden_layers"])
    num_dense = int(config["num_dense_blocks"])

    edge_n = _resolve_expert_count(edge_cfg, full_exp, top_k)
    central_n = _resolve_expert_count(central_cfg, full_exp, top_k)
    edge_method = _normalize_method(edge_cfg.get("method", "reap"))
    central_method = _normalize_method(central_cfg.get("method", "ream"))
    edge_up = edge_cfg.get("up_qtype", "IQ2_XXS")
    edge_down = edge_cfg.get("down_qtype", "Q2_K")
    central_up = central_cfg.get("up_qtype", "IQ2_XXS")
    central_down = central_cfg.get("down_qtype", "Q2_K")

    overrides_raw = raw.get("layer_overrides", {})
    overrides: Dict[int, Dict[str, Any]] = {int(k): v for k, v in overrides_raw.items()}

    layer_specs: Dict[int, LayerSpec] = {}
    for l_idx in range(num_layers):
        if l_idx < num_dense:
            layer_specs[l_idx] = LayerSpec(
                layer_idx=l_idx,
                is_dense=True,
                num_experts=0,
                method="dense",
                up_qtype="BF16",
                down_qtype="BF16",
            )
            continue
        edge = is_edge_layer(l_idx, num_layers, num_dense)
        n_exp = edge_n if edge else central_n
        meth = edge_method if edge else central_method
        uqt = edge_up if edge else central_up
        dqt = edge_down if edge else central_down

        if l_idx in overrides:
            ov = overrides[l_idx]
            if "num_experts" in ov:
                n_exp = int(ov["num_experts"])
            elif "keep_k_256" in ov:
                n_exp = _resolve_expert_count(ov, full_exp, top_k)
            if "method" in ov:
                meth = _normalize_method(ov["method"])
            if "up_qtype" in ov:
                uqt = ov["up_qtype"]
            if "down_qtype" in ov:
                dqt = ov["down_qtype"]

        layer_specs[l_idx] = LayerSpec(
            layer_idx=l_idx,
            is_dense=False,
            num_experts=n_exp,
            method=meth,
            up_qtype=uqt,
            down_qtype=dqt,
        )

    recipe = Recipe(
        token_embd_qtype=raw.get("token_embd_qtype", defaults[0]),
        output_qtype=raw.get("output_qtype", defaults[1]),
        attn_qkv_qtype=raw.get("attn_qkv_qtype", defaults[2]),
        attn_output_qtype=raw.get("attn_output_qtype", defaults[3]),
        ffn_up_qtype=raw.get("ffn_up_qtype", defaults[4]),
        ffn_down_qtype=raw.get("ffn_down_qtype", defaults[5]),
        ffn_up_shexp_qtype=raw.get("ffn_up_shexp_qtype", defaults[6]),
        ffn_down_shexp_qtype=raw.get("ffn_down_shexp_qtype", defaults[7]),
        layer_specs=layer_specs,
    )
    recipe.validate(config)
    return recipe


@dataclass
class TensorPlan:
    name: str
    shape: Tuple[int, ...]  # GGUF shape order (ne[0], ne[1], ...)
    qtype: int
    role: str  # "dense" or "experts"
    source: str
    layer_idx: int  # -1 for global/emb/lm_head, >=0 for blk.L
    expert_part: Optional[str] = None  # "up" or "down"
    expert_count: Optional[int] = None
    offset: int = 0
    nbytes: int = 0

    @property
    def is_expert(self) -> bool:
        return self.expert_part is not None


def build_layout(config: Dict[str, Any], recipe: Recipe) -> List[TensorPlan]:
    """Build exact ds4 GGUF tensor layout: resident tensors first, routed experts after."""
    dim = int(config["hidden_size"])
    head = int(config["head_dim"])
    vocab = int(config["vocab_size"])
    nq = int(config["num_attention_heads"])
    nkv = int(config["num_key_value_heads"])
    dense = int(config["first_dense_intermediate_size"])
    shared = int(config["shared_intermediate_size"])
    mid = int(config["moe_intermediate_size"])
    num_layers = int(config["num_hidden_layers"])
    num_dense = int(config["num_dense_blocks"])

    resident: List[TensorPlan] = []
    routed: List[TensorPlan] = []

    def add_res(src: str, dst: str, np_shape: Tuple[int, ...], qtype_name: str, layer_idx: int) -> None:
        resident.append(
            TensorPlan(
                name=dst,
                shape=tuple(reversed(np_shape)),
                qtype=QTYPE_IDS[qtype_name],
                role="dense",
                source=src,
                layer_idx=layer_idx,
            )
        )

    add_res("tok_embeddings.weight", "token_embd.weight", (vocab, dim), recipe.token_embd_qtype, -1)
    add_res("norm.weight", "output_norm.weight", (dim,), "F32", -1)
    add_res("output.weight", "output.weight", (vocab, dim), recipe.output_qtype, -1)

    for i in range(num_layers):
        spec = recipe.layer_specs[i]

        def layer_res(src: str, dst: str, np_shape: Tuple[int, ...], qt: str) -> None:
            add_res(f"layers.{i}.{src}", f"blk.{i}.{dst}.weight", np_shape, qt, i)

        for src, dst in (
            ("attention_norm.weight", "attn_norm"),
            ("post_attention_norm.weight", "post_attn_norm"),
            ("post_attention_residual.scale", "attn_residual"),
            ("ffn_norm.weight", "ffn_norm"),
            ("post_ffn_norm.weight", "post_ffn_norm"),
            ("post_ffn_residual.scale", "ffn_residual"),
        ):
            layer_res(src, dst, (dim,), "F32")

        layer_res("attention.wqkv.weight", "attn_qkv", ((nq + 2 * nkv) * head, dim), recipe.attn_qkv_qtype)
        layer_res("attention.wo.weight", "attn_output", (dim, nq * head), recipe.attn_output_qtype)
        layer_res("attention.q_norm.weight", "attn_q_norm", (head,), "F32")
        layer_res("attention.k_norm.weight", "attn_k_norm", (head,), "F32")

        if i < num_dense:
            layer_res("feed_forward.up.weight", "ffn_up", (dense, dim), recipe.ffn_up_qtype)
            layer_res("feed_forward.down.weight", "ffn_down", (dim, dense), recipe.ffn_down_qtype)
            continue

        n_exp = spec.num_experts
        layer_res("feed_forward.gate_kernel", "ffn_gate_inp", (n_exp, dim), "BF16")
        layer_res("feed_forward.router_bias", "exp_probs_b", (n_exp,), "F32")
        layer_res("feed_forward.expert_output_norm.scale", "ffn_exp_norm", (n_exp, dim), "F32")
        layer_res("feed_forward.shared_expert_output_norm.scale", "ffn_shexp_norm", (dim,), "F32")
        layer_res("feed_forward.shared_up_proj", "ffn_up_shexp", (shared, dim), recipe.ffn_up_shexp_qtype)
        layer_res("feed_forward.shared_down_proj", "ffn_down_shexp", (dim, shared), recipe.ffn_down_shexp_qtype)

        routed.append(
            TensorPlan(
                name=f"blk.{i}.ffn_up_exps.weight",
                shape=(dim, mid, n_exp),
                qtype=QTYPE_IDS[spec.up_qtype],
                role="experts",
                source=f"layers.{i}.feed_forward.up_proj",
                layer_idx=i,
                expert_part="up",
                expert_count=n_exp,
            )
        )
        routed.append(
            TensorPlan(
                name=f"blk.{i}.ffn_down_exps.weight",
                shape=(mid, dim, n_exp),
                qtype=QTYPE_IDS[spec.down_qtype],
                role="experts",
                source=f"layers.{i}.feed_forward.down_proj",
                layer_idx=i,
                expert_part="down",
                expert_count=n_exp,
            )
        )

    plan = resident + routed
    offset = 0
    for t in plan:
        t.offset = offset
        t.nbytes = qtype_nbytes(t.qtype, t.shape)
        offset += align(t.nbytes, ALIGNMENT)
    return plan


def tensor_header(item: TensorPlan) -> bytes:
    return (
        pack_string(item.name)
        + struct.pack("<I", len(item.shape))
        + struct.pack(f"<{len(item.shape)}Q", *item.shape)
        + struct.pack("<IQ", item.qtype, item.offset)
    )


def build_metadata_records(
    config: Dict[str, Any],
    recipe: Recipe,
    tokenizer_data: Dict[str, Any],
    chat_template: str,
    calibration_sha256: str,
) -> List[bytes]:
    vocab: Dict[str, int] = tokenizer_data["model"]["vocab"]
    tokens = sorted(vocab, key=vocab.get)
    if len(tokens) != config["vocab_size"] or any(vocab[s] != i for i, s in enumerate(tokens)):
        raise ValueError("Tokenizer vocabulary does not cover 0..vocab_size-1")
    merges = [" ".join(pair) if isinstance(pair, (list, tuple)) else str(pair) for pair in tokenizer_data["model"]["merges"]]

    moe_counts = [
        recipe.layer_specs[l].num_experts
        for l in range(int(config["num_hidden_layers"]))
        if not recipe.layer_specs[l].is_dense
    ]
    max_experts = max(moe_counts) if moe_counts else int(config["num_experts"])
    per_layer_counts = [
        0 if recipe.layer_specs[l].is_dense else recipe.layer_specs[l].num_experts
        for l in range(int(config["num_hidden_layers"]))
    ]

    records: List[bytes] = [
        kv_string("general.architecture", "ergo"),
        kv_string("general.name", "Amazon Ergo Compact"),
        kv_u32("general.alignment", ALIGNMENT),
        kv_u32("general.quantization_version", 2),
        kv_string("general.source.url", f"https://huggingface.co/{HF_REPO}/tree/{REVISION}"),
        kv_string("ergo.calibration.sha256", calibration_sha256),
        kv_u32("ergo.block_count", config["num_hidden_layers"]),
        kv_u32("ergo.context_length", config["max_position_embeddings"]),
        kv_u32("ergo.embedding_length", config["hidden_size"]),
        kv_u32("ergo.feed_forward_length", config["first_dense_intermediate_size"]),
        kv_u32("ergo.leading_dense_block_count", config["num_dense_blocks"]),
        kv_u32("ergo.expert_count", max_experts),
        kv_u32("ergo.expert_used_count", config["num_experts_per_tok"]),
        kv_u32("ergo.expert_feed_forward_length", config["moe_intermediate_size"]),
        kv_u32("ergo.expert_shared_feed_forward_length", config["shared_intermediate_size"]),
        kv_u32("ergo.attention.head_count", config["num_attention_heads"]),
        kv_u32("ergo.attention.head_count_kv", config["num_key_value_heads"]),
        kv_u32("ergo.attention.key_length", config["head_dim"]),
        kv_u32("ergo.attention.sliding_window", config["local_attention_window"]),
        kv_u32("ergo.attention.global_period", config["global_attention_every_n_layers"]),
        kv_f32("ergo.rope.freq_base", config["rope_theta"]),
        kv_f32("ergo.attention.layer_norm_rms_epsilon", config["rms_norm_eps"]),
        kv_f32("ergo.expert_weights_scale", config["moe_routed_scaling_factor"]),
        array_record("ergo.layer_expert_counts", GGUF_UINT32, per_layer_counts),
        kv_string("tokenizer.ggml.model", "bpe"),
        kv_string("tokenizer.ggml.pre", "ergo"),
        array_record("tokenizer.ggml.tokens", GGUF_STRING, tokens),
        array_record("tokenizer.ggml.merges", GGUF_STRING, merges),
        kv_u32("tokenizer.ggml.bos_token_id", vocab.get("<bos>", config.get("bos_token_id", 2))),
        kv_u32("tokenizer.ggml.eos_token_id", vocab.get("<ctrl100>", config.get("eos_token_id", 1))),
        kv_u32("tokenizer.ggml.eot_token_id", vocab.get("<ctrl100>", config.get("eos_token_id", 1))),
        kv_u32("tokenizer.ggml.padding_token_id", vocab.get("<pad>", config.get("pad_token_id", 0))),
        kv_u32("tokenizer.ggml.unknown_token_id", vocab.get("<unk>", 3)),
        kv_bool("tokenizer.ggml.add_bos_token", False),
        kv_string("tokenizer.chat_template", chat_template),
    ]

    token_types = [1] * len(tokens)
    for s, i in vocab.items():
        if len(s) == 6 and s.startswith("<0x") and s[-1] == ">":
            token_types[i] = 6
    for item in tokenizer_data.get("added_tokens", []):
        if vocab.get(item["content"]) == item["id"]:
            token_types[item["id"]] = 3 if item.get("special") else 4
    records.append(array_record("tokenizer.ggml.token_type", GGUF_INT32, token_types))
    return records


def build_gguf_header(plan: Sequence[TensorPlan], records: Sequence[bytes]) -> bytes:
    return (
        struct.pack("<4sIQQ", GGUF_MAGIC, GGUF_VERSION, len(plan), len(records))
        + b"".join(records)
        + b"".join(tensor_header(t) for t in plan)
    )


# ---------------------------------------------------------------------------
# HuggingFace Streaming & Safetensors Loading
# ---------------------------------------------------------------------------


def download_hf_file(
    filename: str,
    dest_path: Path,
    repo_id: str = HF_REPO,
    max_retries: int = 6,
) -> Path:
    """Stream one file from HF with exponential backoff on 429/5xx. Never prints HF_TOKEN."""
    token = os.environ.get("HF_TOKEN")
    url = f"https://huggingface.co/{repo_id}/resolve/main/{filename}"
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest_path.with_suffix(".part")

    headers = {"User-Agent": "ergo-compact-lab/1.0"}
    if token:
        headers["Authorization"] = f"Bearer {token}"

    for attempt in range(max_retries):
        req = urllib.request.Request(url, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=180) as resp, open(tmp_path, "wb") as out:
                while True:
                    chunk = resp.read(8 * 1024 * 1024)
                    if not chunk:
                        break
                    out.write(chunk)
            tmp_path.replace(dest_path)
            return dest_path
        except urllib.error.HTTPError as exc:
            if exc.code in (429, 500, 502, 503, 504) and attempt + 1 < max_retries:
                wait = min(60.0, 2.0 ** attempt)
                print(f"[hf] HTTP {exc.code} downloading {filename}; retrying in {wait:.1f}s", flush=True)
                time.sleep(wait)
                continue
            raise RuntimeError(f"Failed downloading {filename}: HTTP {exc.code}") from None
        except urllib.error.URLError as exc:
            if attempt + 1 < max_retries:
                wait = min(60.0, 2.0 ** attempt)
                print(f"[hf] Network error downloading {filename}; retrying in {wait:.1f}s", flush=True)
                time.sleep(wait)
                continue
            raise RuntimeError(f"Failed downloading {filename}: {exc.reason}") from None
    raise RuntimeError(f"Exhausted retries downloading {filename}")


def load_safetensors_numpy(path: Path) -> Dict[str, np.ndarray]:
    """Load safetensors shard into float32 NumPy arrays."""
    with open(path, "rb") as fp:
        header_len = struct.unpack("<Q", fp.read(8))[0]
        header = json.loads(fp.read(header_len).decode("utf-8"))
        data_offset = 8 + header_len
        tensors: Dict[str, np.ndarray] = {}
        for name, meta in header.items():
            if name == "__metadata__":
                continue
            dtype_str = meta["dtype"]
            shape = tuple(meta["shape"])
            start, end = meta["data_offsets"]
            fp.seek(data_offset + start)
            raw = fp.read(end - start)
            if dtype_str == "BF16":
                u16 = np.frombuffer(raw, dtype="<u2").reshape(shape)
                tensors[name] = (u16.astype(np.uint32) << 16).view(np.float32)
            elif dtype_str == "F16":
                tensors[name] = np.frombuffer(raw, dtype="<f2").reshape(shape).astype(np.float32)
            elif dtype_str == "F32":
                tensors[name] = np.frombuffer(raw, dtype="<f4").reshape(shape).copy()
            else:
                raise ValueError(f"Unsupported safetensors dtype {dtype_str} for {name}")
        return tensors


def log_df_tmp(prefix: str = "[disk]") -> None:
    res = subprocess.run(["df", "-h", "/tmp"], capture_output=True, text=True)
    if res.returncode == 0:
        lines = [line.strip() for line in res.stdout.strip().splitlines()]
        summary = lines[-1] if lines else ""
        print(f"{prefix} df -h /tmp: {summary}", flush=True)


# ---------------------------------------------------------------------------
# Synthetic Tokenizer & Shard Generators (for synthetic mode + mini-ergo)
# ---------------------------------------------------------------------------


def make_synthetic_tokenizer(vocab_size: int) -> Tuple[Dict[str, Any], str]:
    """Build a valid BPE tokenizer.json structure covering 0..vocab_size-1."""
    specials = ["<pad>", "<ctrl100>", "<bos>", "<unk>"]
    vocab: Dict[str, int] = {}
    added_tokens: List[Dict[str, Any]] = []
    for idx, tok in enumerate(specials):
        if idx < vocab_size:
            vocab[tok] = idx
            added_tokens.append({"id": idx, "content": tok, "special": True})

    idx = len(vocab)
    for b in range(256):
        if idx >= vocab_size:
            break
        tok = f"<0x{b:02X}>"
        vocab[tok] = idx
        idx += 1

    base_chars = ["\u2581", "a", "b", "c", "d", "e", "i", "n", "o", "r", "s", "t", "0", "1", "2", " "]
    for ch in base_chars:
        if idx >= vocab_size:
            break
        if ch not in vocab:
            vocab[ch] = idx
            idx += 1

    merges: List[str] = []
    pair_i = 0
    while idx < vocab_size:
        a = base_chars[pair_i % len(base_chars)]
        b = base_chars[(pair_i // len(base_chars)) % len(base_chars)]
        merged = f"{a}{b}" if pair_i < len(base_chars) ** 2 else f"t{idx}"
        if merged not in vocab:
            vocab[merged] = idx
            if pair_i < len(base_chars) ** 2:
                merges.append(f"{a} {b}")
            idx += 1
        pair_i += 1

    tok_json = {
        "model": {
            "type": "BPE",
            "vocab": vocab,
            "merges": merges,
        },
        "added_tokens": added_tokens,
    }
    chat_template = "{% for message in messages %}{{ message.content }}{% endfor %}"
    return tok_json, chat_template


def make_synthetic_shard(
    layer_idx: int,
    config: Dict[str, Any],
    seed: int = 1234,
) -> Dict[str, np.ndarray]:
    """Deterministically generate BF16-range float32 weights for one Ergo shard."""
    rng = np.random.default_rng(seed + (layer_idx + 2) * 1009)
    dim = int(config["hidden_size"])
    head = int(config["head_dim"])
    nq = int(config["num_attention_heads"])
    nkv = int(config["num_key_value_heads"])
    vocab = int(config["vocab_size"])
    dense = int(config["first_dense_intermediate_size"])
    shared = int(config["shared_intermediate_size"])
    mid = int(config["moe_intermediate_size"])
    exp = int(config["num_experts"])
    num_dense = int(config["num_dense_blocks"])
    scale = 1.0 / math.sqrt(dim)

    def _w(shape: Tuple[int, ...], s: float = scale) -> np.ndarray:
        return (rng.standard_normal(shape, dtype=np.float32) * s).astype(np.float32)

    def _ones(shape: Tuple[int, ...]) -> np.ndarray:
        return np.ones(shape, dtype=np.float32)

    if layer_idx == -1:
        return {
            "tok_embeddings.weight": _w((vocab, dim), 0.05),
            "norm.weight": _ones((dim,)),
            "output.weight": _w((vocab, dim), 0.05),
        }

    p = f"layers.{layer_idx}."
    out: Dict[str, np.ndarray] = {
        p + "attention_norm.weight": _ones((dim,)),
        p + "post_attention_norm.weight": _ones((dim,)),
        p + "post_attention_residual.scale": _ones((dim,)),
        p + "ffn_norm.weight": _ones((dim,)),
        p + "post_ffn_norm.weight": _ones((dim,)),
        p + "post_ffn_residual.scale": _ones((dim,)),
        p + "attention.wqkv.weight": _w(((nq + 2 * nkv) * head, dim)),
        p + "attention.wo.weight": _w((dim, nq * head)),
        p + "attention.q_norm.weight": _ones((head,)),
        p + "attention.k_norm.weight": _ones((head,)),
    }
    if layer_idx < num_dense:
        out[p + "feed_forward.up.weight"] = _w((dense, dim))
        out[p + "feed_forward.down.weight"] = _w((dim, dense), 1.0 / math.sqrt(dense))
    else:
        out[p + "feed_forward.gate_kernel"] = _w((exp, dim), 0.1)
        out[p + "feed_forward.router_bias"] = np.zeros((exp,), dtype=np.float32)
        out[p + "feed_forward.expert_output_norm.scale"] = _ones((exp, dim))
        out[p + "feed_forward.shared_expert_output_norm.scale"] = _ones((dim,))
        out[p + "feed_forward.shared_up_proj"] = _w((shared, dim))
        out[p + "feed_forward.shared_down_proj"] = _w((dim, shared), 1.0 / math.sqrt(shared))
        out[p + "feed_forward.up_proj"] = _w((exp, mid, dim))
        out[p + "feed_forward.down_proj"] = _w((exp, dim, mid), 1.0 / math.sqrt(mid))
    return out


# ---------------------------------------------------------------------------
# Quantization Dequant-Sim Helper & Attention Forward
# ---------------------------------------------------------------------------


def _quant_dequant_2d(
    w: np.ndarray,
    qtype_name: str,
    imatrix: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Fast NumPy quantize+dequantize approximation for activation propagation & L2 eval."""
    if qtype_name == "F32":
        return np.asarray(w, dtype=np.float32)
    if qtype_name == "BF16":
        u16 = (np.asarray(w, dtype=np.float32).view(np.uint32) >> 16).astype(np.uint16)
        return (u16.astype(np.uint32) << 16).view(np.float32)
    from tournament.quant_sim import quantize_dequantize

    return np.asarray(quantize_dequantize(w, qtype_name, imatrix=imatrix), dtype=np.float32)


def _apply_rope(x: np.ndarray, theta: float) -> np.ndarray:
    """Apply rotary position embeddings to [B, S, H, D]."""
    _, seq_len, _, head_dim = x.shape
    half = head_dim // 2
    freqs = 1.0 / (theta ** (np.arange(0, half, dtype=np.float32) / half))
    pos = np.arange(seq_len, dtype=np.float32)[:, None]
    angles = pos * freqs[None, :]
    cos = np.cos(angles)[None, :, None, :]
    sin = np.sin(angles)[None, :, None, :]
    x1 = x[..., :half]
    x2 = x[..., half:]
    return np.concatenate([x1 * cos - x2 * sin, x1 * sin + x2 * cos], axis=-1)


def attention_forward(
    h: np.ndarray,
    wqkv: np.ndarray,
    wo: np.ndarray,
    attn_norm: np.ndarray,
    q_norm: np.ndarray,
    k_norm: np.ndarray,
    post_attn_norm: np.ndarray,
    attn_residual: np.ndarray,
    layer_idx: int,
    config: Dict[str, Any],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Ergo GQA attention block forward pass on [B, S, D].

    Returns (h_after_attn, x_norm_flat, attn_ctx_flat).
    """
    bsz, seq_len, dim = h.shape
    nq = int(config["num_attention_heads"])
    nkv = int(config["num_key_value_heads"])
    hd = int(config["head_dim"])
    eps = float(config.get("rms_norm_eps", 1e-12))
    theta = float(config.get("rope_theta", 1000000.0))
    swa_window = int(config.get("local_attention_window", 512))
    global_period = int(config.get("global_attention_every_n_layers", 4))
    is_global = ((layer_idx + 1) % global_period) == 0

    x_norm = rms_norm(h, attn_norm, eps=eps)
    qkv = x_norm @ orient_linear(wqkv, dim, (nq + 2 * nkv) * hd).T
    q_end = nq * hd
    k_end = q_end + nkv * hd
    q = qkv[..., :q_end].reshape(bsz, seq_len, nq, hd)
    k = qkv[..., q_end:k_end].reshape(bsz, seq_len, nkv, hd)
    v = qkv[..., k_end:].reshape(bsz, seq_len, nkv, hd)

    q = _apply_rope(rms_norm(q, q_norm, eps=eps), theta)
    k = _apply_rope(rms_norm(k, k_norm, eps=eps), theta)

    if nq != nkv:
        rep = nq // nkv
        k = np.repeat(k, rep, axis=2)
        v = np.repeat(v, rep, axis=2)

    q_t = np.transpose(q, (0, 2, 1, 3))
    k_t = np.transpose(k, (0, 2, 1, 3))
    v_t = np.transpose(v, (0, 2, 1, 3))

    scores = (q_t @ np.swapaxes(k_t, -1, -2)) / math.sqrt(hd)
    idx = np.arange(seq_len)
    causal = idx[:, None] >= idx[None, :]
    if not is_global:
        causal = causal & ((idx[:, None] - idx[None, :]) < swa_window)
    scores = np.where(causal[None, None, :, :], scores, -1e9)
    scores = scores - np.max(scores, axis=-1, keepdims=True)
    probs = np.exp(scores)
    probs = probs / np.maximum(np.sum(probs, axis=-1, keepdims=True), 1e-20)

    ctx = np.transpose(probs @ v_t, (0, 2, 1, 3)).reshape(bsz, seq_len, nq * hd)
    attn_out = ctx @ orient_linear(wo, nq * hd, dim).T
    h_next = h + rms_norm(attn_out, post_attn_norm, eps=eps) * attn_residual[None, None, :]
    return h_next, x_norm.reshape(-1, dim), ctx.reshape(-1, nq * hd)


def _compute_metrics(ref: np.ndarray, comp: np.ndarray) -> Dict[str, float]:
    r = ref.astype(np.float64).ravel()
    c = comp.astype(np.float64).ravel()
    diff_norm = float(np.linalg.norm(r - c))
    ref_norm = float(np.linalg.norm(r))
    rel_l2 = diff_norm / max(ref_norm, 1e-12)
    cos = cosine_similarity(ref, comp)
    sqnr = 20.0 * math.log10(max(ref_norm, 1e-12) / max(diff_norm, 1e-12))
    return {
        "rel_l2_err": round(rel_l2, 6),
        "cos_sim": round(cos, 6),
        "sqnr_db": round(sqnr, 3),
    }


# ---------------------------------------------------------------------------
# Resumable 1-Layer-at-a-Time Streaming Assembler
# ---------------------------------------------------------------------------


@dataclass
class AssembleConfig:
    output_path: Path
    checkpoint_dir: Path
    recipe: Recipe
    config: Dict[str, Any]
    index_map: Optional[Dict[str, str]] = None
    mode: str = "synthetic"
    threads: int = 8
    seed: int = 1234
    cal_batch: int = 4
    cal_seq_len: int = 16
    simulate_interrupt_after_layer: Optional[int] = None


def _atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp.replace(path)


def _atomic_save_npy(path: Path, array: np.ndarray) -> None:
    tmp = path.with_name(path.name + ".tmp.npy")
    np.save(tmp, array)
    tmp.replace(path)


def _write_tensor_bytes(fp: Any, file_offset: int, data: bytes, expected_len: int) -> None:
    if len(data) != expected_len:
        raise ValueError(f"Tensor byte length mismatch: got {len(data)}, expected {expected_len}")
    fp.seek(file_offset)
    fp.write(data)


def assemble_compact_gguf(cfg: AssembleConfig) -> Path:
    """Run resumable 1-shard-at-a-time streaming GGUF assembly."""
    cfg.output_path.parent.mkdir(parents=True, exist_ok=True)
    cfg.checkpoint_dir.mkdir(parents=True, exist_ok=True)

    plan = build_layout(cfg.config, cfg.recipe)
    by_name: Dict[str, TensorPlan] = {t.name: t for t in plan}

    if cfg.mode == "real":
        tok_path = cfg.checkpoint_dir / "tokenizer.json"
        chat_path = cfg.checkpoint_dir / "chat_template.jinja"
        if not tok_path.exists():
            download_hf_file("tokenizer.json", tok_path)
        if not chat_path.exists():
            download_hf_file("chat_template.jinja", chat_path)
        tok_data = json.loads(tok_path.read_text(encoding="utf-8"))
        chat_template = chat_path.read_text(encoding="utf-8")
    else:
        tok_data, chat_template = make_synthetic_tokenizer(int(cfg.config["vocab_size"]))

    # Deterministic calibration token IDs
    rng = np.random.default_rng(cfg.seed)
    cal_tokens = rng.integers(
        0, int(cfg.config["vocab_size"]), size=(cfg.cal_batch, cfg.cal_seq_len), dtype=np.int64
    )
    cal_sha256 = hashlib.sha256(cal_tokens.tobytes()).hexdigest()

    records = build_metadata_records(cfg.config, cfg.recipe, tok_data, chat_template, cal_sha256)
    moe_sum = sum(
        cfg.recipe.layer_specs[l].num_experts
        for l in range(int(cfg.config["num_hidden_layers"]))
        if not cfg.recipe.layer_specs[l].is_dense
    )
    preload_capacity = min(2048, max(1, moe_sum))
    preload_key = "ergo.expert_preload_order"
    initial_preload = [0xFFFFFFFF] * preload_capacity
    header = build_gguf_header(plan, [*records, array_record(preload_key, GGUF_UINT32, initial_preload)])
    base = align(len(header), ALIGNMENT)
    total_size = base + plan[-1].offset + align(plan[-1].nbytes, ALIGNMENT)
    header_sha = hashlib.sha256(header).hexdigest()

    partial_path = Path(str(cfg.output_path) + ".partial")
    ckpt_path = cfg.checkpoint_dir / "checkpoint.json"
    metrics_path = cfg.checkpoint_dir / "layer_metrics.jsonl"
    shards_dir = cfg.checkpoint_dir / "shards"

    encoder = QuantsEncoder()

    if ckpt_path.exists() and partial_path.exists():
        ckpt = json.loads(ckpt_path.read_text(encoding="utf-8"))
        if ckpt.get("header_sha256") != header_sha or ckpt.get("total_size") != total_size:
            raise ValueError("Checkpoint does not match current recipe/config header")
        last_completed = int(ckpt["last_completed_layer"])
        preload_counts: Dict[str, int] = dict(ckpt.get("preload_counts", {}))
    else:
        with open(partial_path, "wb") as fp:
            fp.write(header)
            fp.truncate(total_size)
            fp.flush()
            os.fsync(fp.fileno())
        last_completed = -2  # -2: header ready, -1: emb/lm_head done, >=0: layer L done
        preload_counts = {}
        if metrics_path.exists():
            metrics_path.unlink()
        _atomic_write_json(
            ckpt_path,
            {
                "header_sha256": header_sha,
                "total_size": total_size,
                "last_completed_layer": last_completed,
                "preload_counts": preload_counts,
            },
        )

    def _load_stage_shard(stage_idx: int) -> Tuple[Dict[str, np.ndarray], Optional[Path]]:
        if cfg.mode == "synthetic":
            return make_synthetic_shard(stage_idx, cfg.config, seed=cfg.seed), None
        if cfg.index_map is None:
            raise ValueError("index_map is required in real mode")
        if stage_idx == -1:
            shard_name = cfg.index_map["tok_embeddings.weight"]
        else:
            shard_name = cfg.index_map[f"layers.{stage_idx}.attention_norm.weight"]
        local_shard = shards_dir / shard_name
        download_hf_file(shard_name, local_shard)
        return load_safetensors_numpy(local_shard), local_shard

    def _cleanup_shard(local_shard: Optional[Path], tag: str) -> None:
        if local_shard is not None and local_shard.exists():
            local_shard.unlink()
            log_df_tmp(prefix=f"[cleanup {tag}]")

    dim = int(cfg.config["hidden_size"])
    head = int(cfg.config["head_dim"])
    nq = int(cfg.config["num_attention_heads"])
    nkv = int(cfg.config["num_key_value_heads"])
    num_layers = int(cfg.config["num_hidden_layers"])
    num_dense = int(cfg.config["num_dense_blocks"])
    top_k = int(cfg.config["num_experts_per_tok"])
    scaling_factor = float(cfg.config.get("moe_routed_scaling_factor", 2.8284271247461903))
    eps = float(cfg.config.get("rms_norm_eps", 1e-12))

    with open(partial_path, "r+b") as fp:
        # Stage -1: Embeddings + Output Norm + LM Head
        if last_completed < -1:
            t0 = time.monotonic()
            tensors, local_shard = _load_stage_shard(-1)
            try:
                tok_emb = tensors["tok_embeddings.weight"]
                out_norm = tensors["norm.weight"]
                out_head = tensors["output.weight"]

                h_ref = tok_emb[cal_tokens]
                tok_emb_q = _quant_dequant_2d(tok_emb, cfg.recipe.token_embd_qtype)
                h_comp = tok_emb_q[cal_tokens]

                # Encode & write token_embd.weight in 128-row chunks to keep memory bounded
                te_plan = by_name["token_embd.weight"]
                te_qt = te_plan.qtype
                fp.seek(base + te_plan.offset)
                written_bytes = 0
                for start in range(0, tok_emb.shape[0], 128):
                    chunk_bytes = encoder.encode_2d(tok_emb[start : start + 128], te_qt)
                    fp.write(chunk_bytes)
                    written_bytes += len(chunk_bytes)
                if written_bytes != te_plan.nbytes:
                    raise ValueError(f"token_embd.weight wrote {written_bytes} != {te_plan.nbytes}")

                on_plan = by_name["output_norm.weight"]
                _write_tensor_bytes(fp, base + on_plan.offset, encoder.encode_2d(out_norm, on_plan.qtype), on_plan.nbytes)

                oh_plan = by_name["output.weight"]
                _write_tensor_bytes(fp, base + oh_plan.offset, encoder.encode_2d(out_head, oh_plan.qtype), oh_plan.nbytes)

                fp.flush()
                os.fsync(fp.fileno())

                _atomic_save_npy(cfg.checkpoint_dir / "activations_layer_-1.npy", h_comp.astype(np.float32))
                m = _compute_metrics(h_ref, h_comp)
                m.update({"stage": "emb", "layer": -1, "elapsed_s": round(time.monotonic() - t0, 3)})
                with open(metrics_path, "a", encoding="utf-8") as mf:
                    mf.write(json.dumps(m) + "\n")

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
            finally:
                _cleanup_shard(local_shard, "emb")

        if cfg.simulate_interrupt_after_layer == -1:
            return partial_path

        # Stages 0..num_layers-1
        max_experts = max(
            (s.num_experts for s in cfg.recipe.layer_specs.values() if not s.is_dense),
            default=0,
        )
        h_curr = np.load(cfg.checkpoint_dir / f"activations_layer_{last_completed}.npy")

        for l_idx in range(last_completed + 1, num_layers):
            t0 = time.monotonic()
            spec = cfg.recipe.layer_specs[l_idx]
            tensors, local_shard = _load_stage_shard(l_idx)
            p = f"layers.{l_idx}."
            try:
                attn_norm = tensors[p + "attention_norm.weight"]
                post_attn_norm = tensors[p + "post_attention_norm.weight"]
                attn_res = tensors[p + "post_attention_residual.scale"]
                ffn_norm = tensors[p + "ffn_norm.weight"]
                post_ffn_norm = tensors[p + "post_ffn_norm.weight"]
                ffn_res = tensors[p + "post_ffn_residual.scale"]
                wqkv = orient_linear(tensors[p + "attention.wqkv.weight"], dim, (nq + 2 * nkv) * head)
                wo = orient_linear(tensors[p + "attention.wo.weight"], nq * head, dim)
                qn = tensors[p + "attention.q_norm.weight"]
                kn = tensors[p + "attention.k_norm.weight"]

                # Reference attention
                h_attn_ref, x_attn_norm, attn_ctx = attention_forward(
                    h_curr, wqkv, wo, attn_norm, qn, kn, post_attn_norm, attn_res, l_idx, cfg.config
                )
                # Quantized attention
                wqkv_q = _quant_dequant_2d(wqkv, cfg.recipe.attn_qkv_qtype, imatrix=np.mean(x_attn_norm ** 2, axis=0))
                wo_q = _quant_dequant_2d(wo, cfg.recipe.attn_output_qtype, imatrix=np.mean(attn_ctx ** 2, axis=0))
                h_attn_comp, _, _ = attention_forward(
                    h_curr, wqkv_q, wo_q, attn_norm, qn, kn, post_attn_norm, attn_res, l_idx, cfg.config
                )

                # Write attention & norm tensors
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
                    _write_tensor_bytes(fp, base + tp.offset, encoder.encode_2d(arr, tp.qtype), tp.nbytes)

                tp_qkv = by_name[f"blk.{l_idx}.attn_qkv.weight"]
                _write_tensor_bytes(
                    fp,
                    base + tp_qkv.offset,
                    encoder.encode_2d(wqkv, tp_qkv.qtype, imatrix=np.mean(x_attn_norm ** 2, axis=0)),
                    tp_qkv.nbytes,
                )
                tp_wo = by_name[f"blk.{l_idx}.attn_output.weight"]
                _write_tensor_bytes(
                    fp,
                    base + tp_wo.offset,
                    encoder.encode_2d(wo, tp_wo.qtype, imatrix=np.mean(attn_ctx ** 2, axis=0)),
                    tp_wo.nbytes,
                )

                x_ffn_ref = rms_norm(h_attn_ref.reshape(-1, dim), ffn_norm, eps=eps)
                x_ffn_comp = rms_norm(h_attn_comp.reshape(-1, dim), ffn_norm, eps=eps)

                if l_idx < num_dense:
                    dense_mid = int(cfg.config["first_dense_intermediate_size"])
                    f_up = orient_linear(tensors[p + "feed_forward.up.weight"], dim, dense_mid)
                    f_down = orient_linear(tensors[p + "feed_forward.down.weight"], dense_mid, dim)
                    ffn_ref, h_dense_act = dense_ffn_forward(x_ffn_ref, f_up, f_down, return_hidden=True)

                    imp_up = np.mean(x_ffn_comp ** 2, axis=0)
                    imp_down = np.mean(h_dense_act ** 2, axis=0)
                    f_up_q = _quant_dequant_2d(f_up, cfg.recipe.ffn_up_qtype, imatrix=imp_up)
                    f_down_q = _quant_dequant_2d(f_down, cfg.recipe.ffn_down_qtype, imatrix=imp_down)
                    ffn_comp = dense_ffn_forward(x_ffn_comp, f_up_q, f_down_q)

                    h_ref_out = h_attn_ref + rms_norm(
                        ffn_ref.reshape(h_attn_ref.shape), post_ffn_norm, eps=eps
                    ) * ffn_res[None, None, :]
                    h_next = h_attn_comp + rms_norm(
                        ffn_comp.reshape(h_attn_comp.shape), post_ffn_norm, eps=eps
                    ) * ffn_res[None, None, :]

                    tp_up = by_name[f"blk.{l_idx}.ffn_up.weight"]
                    _write_tensor_bytes(fp, base + tp_up.offset, encoder.encode_2d(f_up, tp_up.qtype, imatrix=imp_up), tp_up.nbytes)
                    tp_dn = by_name[f"blk.{l_idx}.ffn_down.weight"]
                    _write_tensor_bytes(fp, base + tp_dn.offset, encoder.encode_2d(f_down, tp_dn.qtype, imatrix=imp_down), tp_dn.nbytes)
                else:
                    full_exp = int(cfg.config["num_experts"])
                    mid = int(cfg.config["moe_intermediate_size"])
                    shared = int(cfg.config["shared_intermediate_size"])
                    up_proj = orient_moe_experts(tensors[p + "feed_forward.up_proj"], full_exp, dim, mid)
                    down_proj = orient_moe_experts(tensors[p + "feed_forward.down_proj"], full_exp, mid, dim)
                    gate_k = orient_gate_kernel(tensors[p + "feed_forward.gate_kernel"], full_exp, dim)
                    r_bias = np.asarray(tensors[p + "feed_forward.router_bias"], dtype=np.float32)
                    exp_norm = np.asarray(tensors[p + "feed_forward.expert_output_norm.scale"], dtype=np.float32)
                    sh_norm = np.asarray(tensors[p + "feed_forward.shared_expert_output_norm.scale"], dtype=np.float32)
                    sh_up = orient_linear(tensors[p + "feed_forward.shared_up_proj"], dim, shared)
                    sh_down = orient_linear(tensors[p + "feed_forward.shared_down_proj"], shared, dim)

                    ffn_ref = moe_ffn_forward(
                        x_ffn_ref, up_proj, down_proj, gate_k, r_bias, exp_norm,
                        sh_up, sh_down, sh_norm, top_k=top_k, scaling_factor=scaling_factor, rms_norm_eps=eps,
                    )
                    h_ref_out = h_attn_ref + rms_norm(
                        ffn_ref.reshape(h_attn_ref.shape), post_ffn_norm, eps=eps
                    ) * ffn_res[None, None, :]

                    # Compress experts (REAP or REAM)
                    if spec.method == "reap":
                        comp_res = compress_reap(
                            x_ffn_comp, up_proj, down_proj, gate_k, r_bias, exp_norm,
                            keep_k=spec.num_experts, top_k=top_k, scaling_factor=scaling_factor,
                        )
                    else:
                        comp_res = compress_ream(
                            x_ffn_comp, up_proj, down_proj, gate_k, r_bias, exp_norm,
                            keep_k=spec.num_experts, top_k=top_k, scaling_factor=scaling_factor,
                        )

                    c_up = np.asarray(comp_res["up_proj"], dtype=np.float32)
                    c_down = np.asarray(comp_res["down_proj"], dtype=np.float32)
                    c_gate = np.asarray(comp_res["gate_kernel"], dtype=np.float32)
                    c_bias = np.asarray(comp_res["router_bias"], dtype=np.float32)
                    c_expn = np.asarray(comp_res["expert_output_norm"], dtype=np.float32)

                    # Collect per-expert imatrix + preload counts on compressed router
                    topk_idx, topk_w, _ = sigmoid_topk_route(
                        x_ffn_comp, c_gate, c_bias, top_k=top_k, scaling_factor=scaling_factor
                    )
                    n_kept = spec.num_experts
                    imp_up_exp = np.zeros((n_kept, dim), dtype=np.float32)
                    imp_down_exp = np.zeros((n_kept, mid), dtype=np.float32)
                    x_sq = np.square(x_ffn_comp)
                    for e_idx in range(n_kept):
                        tok_mask = topk_idx == e_idx
                        if np.any(tok_mask):
                            t_ids, k_pos = np.nonzero(tok_mask)
                            w_e = topk_w[t_ids, k_pos]
                            imp_up_exp[e_idx] = np.sum(x_sq[t_ids] * w_e[:, None], axis=0)
                            h_e = relu2(x_ffn_comp[t_ids] @ c_up[e_idx].T)
                            imp_down_exp[e_idx] = np.sum(np.square(h_e) * w_e[:, None], axis=0)
                            key_id = str(l_idx * max_experts + e_idx)
                            preload_counts[key_id] = preload_counts.get(key_id, 0) + int(len(t_ids))
                        else:
                            imp_up_exp[e_idx] = np.mean(x_sq, axis=0)
                            imp_down_exp[e_idx] = np.ones(mid, dtype=np.float32)

                    imp_sh_up = np.mean(x_sq, axis=0)
                    sh_act = relu2(x_ffn_comp @ sh_up.T)
                    imp_sh_down = np.mean(np.square(sh_act), axis=0)

                    # Quantize-dequantize for sequential propagation + L2 metrics
                    c_up_q = np.stack([_quant_dequant_2d(c_up[i], spec.up_qtype, imp_up_exp[i]) for i in range(n_kept)])
                    c_down_q = np.stack([_quant_dequant_2d(c_down[i], spec.down_qtype, imp_down_exp[i]) for i in range(n_kept)])
                    sh_up_q = _quant_dequant_2d(sh_up, cfg.recipe.ffn_up_shexp_qtype, imp_sh_up)
                    sh_down_q = _quant_dequant_2d(sh_down, cfg.recipe.ffn_down_shexp_qtype, imp_sh_down)

                    ffn_comp = moe_ffn_forward(
                        x_ffn_comp, c_up_q, c_down_q, c_gate, c_bias, c_expn,
                        sh_up_q, sh_down_q, sh_norm, top_k=top_k, scaling_factor=scaling_factor, rms_norm_eps=eps,
                    )
                    h_next = h_attn_comp + rms_norm(
                        ffn_comp.reshape(h_attn_comp.shape), post_ffn_norm, eps=eps
                    ) * ffn_res[None, None, :]

                    # Write MoE resident tensors (router BF16, bias/norms F32, shared quantized)
                    for dst_key, arr, imp in (
                        ("ffn_gate_inp", c_gate, None),
                        ("exp_probs_b", c_bias, None),
                        ("ffn_exp_norm", c_expn, None),
                        ("ffn_shexp_norm", sh_norm, None),
                        ("ffn_up_shexp", sh_up, imp_sh_up),
                        ("ffn_down_shexp", sh_down, imp_sh_down),
                    ):
                        tp = by_name[f"blk.{l_idx}.{dst_key}.weight"]
                        _write_tensor_bytes(fp, base + tp.offset, encoder.encode_2d(arr, tp.qtype, imatrix=imp), tp.nbytes)

                    # Write routed experts via multi-threaded quants.c
                    tp_upx = by_name[f"blk.{l_idx}.ffn_up_exps.weight"]
                    _write_tensor_bytes(
                        fp,
                        base + tp_upx.offset,
                        encoder.encode_experts(c_up, tp_upx.qtype, imp_up_exp, threads=cfg.threads),
                        tp_upx.nbytes,
                    )
                    tp_dnx = by_name[f"blk.{l_idx}.ffn_down_exps.weight"]
                    _write_tensor_bytes(
                        fp,
                        base + tp_dnx.offset,
                        encoder.encode_experts(c_down, tp_dnx.qtype, imp_down_exp, threads=cfg.threads),
                        tp_dnx.nbytes,
                    )

                fp.flush()
                os.fsync(fp.fileno())

                h_curr = h_next.astype(np.float32)
                _atomic_save_npy(cfg.checkpoint_dir / f"activations_layer_{l_idx}.npy", h_curr)

                m = _compute_metrics(h_ref_out, h_curr)
                m.update({
                    "stage": "dense" if l_idx < num_dense else "moe",
                    "layer": l_idx,
                    "method": spec.method,
                    "num_experts": spec.num_experts,
                    "up_qtype": spec.up_qtype,
                    "down_qtype": spec.down_qtype,
                    "elapsed_s": round(time.monotonic() - t0, 3),
                })
                with open(metrics_path, "a", encoding="utf-8") as mf:
                    mf.write(json.dumps(m) + "\n")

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
            finally:
                _cleanup_shard(local_shard, f"layer-{l_idx}")

            if cfg.simulate_interrupt_after_layer == l_idx:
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

    partial_path.replace(cfg.output_path)
    return cfg.output_path


# ---------------------------------------------------------------------------
# --make-mini-ergo Helper
# ---------------------------------------------------------------------------


def _make_mini_ergo_impl(
    output_path: Path | str,
    cli_overrides: Dict[str, Any],
    threads: int = 4,
    seed: int = 42,
) -> Path:
    """Create a tiny valid compact Ergo GGUF for Phase 3 ./ds4 testing."""
    out = Path(output_path)
    mini_config: Dict[str, Any] = {
        "architectures": ["ErgoForCausalLM"],
        "bos_token_id": 2,
        "eos_token_id": 1,
        "pad_token_id": 0,
        "first_dense_intermediate_size": 512,
        "global_attention_every_n_layers": 4,
        "global_attention_scale": None,
        "head_dim": 64,
        "hidden_size": 256,
        "intermediate_size": 256,
        "local_attention_window": 512,
        "max_position_embeddings": 2048,
        "model_flavor": "mini",
        "model_type": "ergo",
        "moe_expert_output_rms_norm": True,
        "moe_intermediate_size": 256,
        "moe_latent_size": 0,
        "moe_load_balance_strategy": "deepseek",
        "moe_routed_scaling_factor": 2.8284271247461903,
        "moe_routing_method": "sigmoid_topk",
        "num_attention_heads": 4,
        "num_dense_blocks": 1,
        "num_experts": 16,
        "num_experts_per_tok": 4,
        "num_hidden_layers": 4,
        "num_key_value_heads": 2,
        "rms_norm_eps": 1e-12,
        "rope_theta": 1000000.0,
        "shared_intermediate_size": 256,
        "tie_word_embeddings": False,
        "torch_dtype": "bfloat16",
        "vocab_size": 512,
    }
    recipe = load_recipe(None, mini_config, cli_overrides=cli_overrides)
    ckpt_dir = out.parent / (out.stem + "_ckpt")
    if ckpt_dir.exists():
        shutil.rmtree(ckpt_dir)
    cfg = AssembleConfig(
        output_path=out,
        checkpoint_dir=ckpt_dir,
        recipe=recipe,
        config=mini_config,
        mode="synthetic",
        threads=threads,
        seed=seed,
        cal_batch=2,
        cal_seq_len=8,
    )
    res = assemble_compact_gguf(cfg)
    shutil.rmtree(ckpt_dir, ignore_errors=True)
    return res


def make_mini_ergo(output_path: Path | str, threads: int = 4, seed: int = 42) -> Path:
    """Create a tiny valid compact Ergo GGUF for Phase 3 ./ds4 testing."""
    return _make_mini_ergo_impl(
        output_path,
        cli_overrides={
            "non_routed_policy": "hybrid_q4k_q80",
            "edge_experts": 16,
            "central_experts": 12,
            "edge_method": "reap",
            "central_method": "ream",
            "up_qtype": "IQ2_XXS",
            "down_qtype": "Q2_K",
            "layer_overrides": {
                "1": {"num_experts": 16, "method": "reap"},
                "2": {"num_experts": 12, "method": "ream"},
                "3": {"num_experts": 16, "method": "reap"},
            },
        },
        threads=threads,
        seed=seed,
    )


def make_mini_ergo_candidate_g(output_path: Path | str, threads: int = 4, seed: int = 42) -> Path:
    """Create a Candidato-G-style Mini-Ergo GGUF (Q8_0 emb/lm_head/attn/L0, Q4_K shared, L1/L3=16 Q2_K, L2=10 IQ2_XXS)."""
    return _make_mini_ergo_impl(
        output_path,
        cli_overrides={
            "non_routed_policy": "candidate_g",
            "edge": {"method": "reap", "num_experts": 16, "up_qtype": "IQ2_XXS", "down_qtype": "Q2_K"},
            "central": {"method": "reap", "num_experts": 10, "up_qtype": "IQ2_XXS", "down_qtype": "IQ2_XXS"},
            "layer_overrides": {
                "1": {"num_experts": 16, "method": "reap", "up_qtype": "IQ2_XXS", "down_qtype": "Q2_K"},
                "2": {"num_experts": 10, "method": "reap", "up_qtype": "IQ2_XXS", "down_qtype": "IQ2_XXS"},
                "3": {"num_experts": 16, "method": "reap", "up_qtype": "IQ2_XXS", "down_qtype": "Q2_K"},
            },
        },
        threads=threads,
        seed=seed,
    )


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--recipe", type=Path, default=None, help="Path to Phase 2 results.json or recipe JSON")
    p.add_argument("--output", type=Path, default=Path("/tmp/ergo-compact.gguf"))
    p.add_argument("--checkpoint-dir", type=Path, default=Path("/tmp/ergo-compact-ckpt"))
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    p.add_argument("--index", type=Path, default=DEFAULT_INDEX_PATH)
    p.add_argument("--mode", choices=["real", "synthetic"], default="synthetic")
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--non-routed-policy", type=str, default=None)
    p.add_argument("--edge-experts", type=int, default=None)
    p.add_argument("--central-experts", type=int, default=None)
    p.add_argument("--edge-method", type=str, default=None)
    p.add_argument("--central-method", type=str, default=None)
    p.add_argument("--up-qtype", type=str, default=None)
    p.add_argument("--down-qtype", type=str, default=None)
    p.add_argument("--make-mini-ergo", type=Path, default=None, help="Generate tiny valid compact Ergo GGUF")
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    if args.make_mini_ergo is not None:
        out = make_mini_ergo(args.make_mini_ergo, threads=args.threads, seed=args.seed)
        print(f"[mini-ergo] wrote {out} ({out.stat().st_size} bytes)", flush=True)
        return 0

    config = json.loads(args.config.read_text(encoding="utf-8"))
    index_map = None
    if args.mode == "real":
        index_map = json.loads(args.index.read_text(encoding="utf-8"))["weight_map"]

    recipe = load_recipe(
        args.recipe,
        config,
        cli_overrides={
            "non_routed_policy": args.non_routed_policy,
            "edge_experts": args.edge_experts,
            "central_experts": args.central_experts,
            "edge_method": args.edge_method,
            "central_method": args.central_method,
            "up_qtype": args.up_qtype,
            "down_qtype": args.down_qtype,
        },
    )
    cfg = AssembleConfig(
        output_path=args.output,
        checkpoint_dir=args.checkpoint_dir,
        recipe=recipe,
        config=config,
        index_map=index_map,
        mode=args.mode,
        threads=args.threads,
        seed=args.seed,
    )
    out = assemble_compact_gguf(cfg)
    print(f"[assembler] wrote {out} ({out.stat().st_size} bytes)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
