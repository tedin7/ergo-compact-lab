#!/usr/bin/env python3
"""Streaming (constant-RAM) GGUF v3 header converter: ds4 Ergo GGUF -> llama.cpp Ergo GGUF.

Rewrites ONLY the GGUF v3 metadata KV pairs and tensor names in the header while
streaming the entire tensor data payload (e.g. 207.50 GB) untouched in fixed-size
chunks, preserving 32-byte (or general.alignment) GGUF data alignment.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import os
import re
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, BinaryIO, Dict, List, Optional, Tuple

import numpy as np

GGUF_MAGIC = b"GGUF"
GGUF_VERSION = 3
DEFAULT_ALIGNMENT = 32
DEFAULT_CHUNK_BYTES = 16 * 1024 * 1024  # 16 MiB constant-RAM copy buffer

# GGUF value types
GGUF_TYPE_UINT8 = 0
GGUF_TYPE_INT8 = 1
GGUF_TYPE_UINT16 = 2
GGUF_TYPE_INT16 = 3
GGUF_TYPE_UINT32 = 4
GGUF_TYPE_INT32 = 5
GGUF_TYPE_FLOAT32 = 6
GGUF_TYPE_BOOL = 7
GGUF_TYPE_STRING = 8
GGUF_TYPE_ARRAY = 9
GGUF_TYPE_UINT64 = 10
GGUF_TYPE_INT64 = 11
GGUF_TYPE_FLOAT64 = 12

_SCALAR_FORMATS: Dict[int, str] = {
    GGUF_TYPE_UINT8: "<B",
    GGUF_TYPE_INT8: "<b",
    GGUF_TYPE_UINT16: "<H",
    GGUF_TYPE_INT16: "<h",
    GGUF_TYPE_UINT32: "<I",
    GGUF_TYPE_INT32: "<i",
    GGUF_TYPE_FLOAT32: "<f",
    GGUF_TYPE_UINT64: "<Q",
    GGUF_TYPE_INT64: "<q",
    GGUF_TYPE_FLOAT64: "<d",
}

# Exact 7-tensor mapping from ds4 Ergo GGUF to llama.cpp LLM_ARCH_ERGO
DS4_TO_LLAMACPP_TENSOR_SUFFIX: Dict[str, str] = {
    "post_attn_norm.weight": "post_attention_norm.weight",
    "attn_residual.weight": "attn_resid_scale.weight",
    "post_ffn_norm.weight": "post_ffw_norm.weight",
    "ffn_residual.weight": "ffn_resid_scale.weight",
    "exp_probs_b.weight": "exp_probs_b.bias",
    "ffn_exp_norm.weight": "ffn_post_exp_norm.weight",
    "ffn_shexp_norm.weight": "ffn_post_shexp_norm.weight",
}

_BLK_TENSOR_RE = re.compile(r"^(blk\.\d+\.)(.+)$")

# Required llama.cpp ergo.* KV defaults if missing from ds4 GGUF
# Verified against llama-cpp-ergo/src/models/ergo.cpp and conversion/ergo.py
REQUIRED_ERGO_KV_DEFAULTS: List[Tuple[str, int, Any]] = [
    ("ergo.expert_gating_func", GGUF_TYPE_UINT32, 2),  # LLAMA_EXPERT_GATING_FUNC_TYPE_SIGMOID
    ("ergo.expert_weights_scale", GGUF_TYPE_FLOAT32, 1.0),
    ("ergo.expert_weights_norm", GGUF_TYPE_BOOL, True),
    ("ergo.expert_shared_count", GGUF_TYPE_UINT32, 1),
    ("ergo.attention.sliding_window", GGUF_TYPE_UINT32, 512),
    ("ergo.leading_dense_block_count", GGUF_TYPE_UINT32, 1),
    ("ergo.attention.layer_norm_rms_epsilon", GGUF_TYPE_FLOAT32, 1e-6),
]

_RESIDUAL_PAIR_RE = re.compile(
    r"^blk\.(\d+)\.(post_attn_norm|attn_residual|post_ffn_norm|ffn_residual)\.weight$"
)
GGML_TYPE_F32 = 0


@dataclass
class GGUFValue:
    """Typed GGUF metadata value (supports scalars, strings, bools, and arrays)."""

    vtype: int
    value: Any
    elem_type: Optional[int] = None  # Set when vtype == GGUF_TYPE_ARRAY


@dataclass
class TensorInfo:
    """GGUF tensor header entry."""

    name: str
    dims: List[int]
    ggml_type: int
    offset: int


@dataclass
class ShardPlan:
    """Metadata and byte accounting for a single output GGUF shard."""

    shard_idx: int  # 1-based
    total_shards: int
    out_path: str
    n_tensors: int
    header_bytes: int
    payload_bytes: int
    bytes: int


@dataclass
class ShardedConversionPlan:
    """Complete plan for llama-gguf-split compatible sharded GGUF conversion."""

    kv_in: int
    kv_out: int
    tensors_total: int
    tensors_renamed: int
    tensors_prefused: int
    expert_count_converted: bool
    added_keys: List[str]
    in_data_offset: int
    data_bytes: int
    alignment: int
    new_kv: List[Tuple[str, GGUFValue]]
    tensors: List[TensorInfo]
    new_tensors: List[TensorInfo]
    spans: List[Tuple[int, int]]
    shard_plans: List[ShardPlan]
    shard_headers: List[bytes]
    shard_tensor_lists: List[List[int]]
    residual_pairs: Dict[Tuple[int, str], Tuple[TensorInfo, TensorInfo]]
    tensor_to_residual_pair: Dict[int, Tuple[int, str]]


@dataclass
class ConversionStats:
    """Summary of header transformations applied during conversion."""

    kv_in: int
    kv_out: int
    tensors_total: int
    tensors_renamed: int
    tensors_prefused: int
    expert_count_converted: bool
    added_keys: List[str]
    in_data_offset: int
    out_data_offset: int
    data_bytes: int
    shards: List[ShardPlan] = field(default_factory=list)


def align_up(value: int, alignment: int) -> int:
    """Round value up to the next multiple of alignment."""
    if alignment <= 1:
        return value
    return ((value + alignment - 1) // alignment) * alignment


def _read_exact(f: BinaryIO, n: int) -> bytes:
    buf = f.read(n)
    if len(buf) != n:
        raise EOFError(f"Unexpected EOF: expected {n} bytes, got {len(buf)}")
    return buf


def _read_str(f: BinaryIO) -> str:
    (length,) = struct.unpack("<Q", _read_exact(f, 8))
    return _read_exact(f, length).decode("utf-8")


def _write_str(buf: io.BytesIO, text: str) -> None:
    raw = text.encode("utf-8")
    buf.write(struct.pack("<Q", len(raw)))
    buf.write(raw)


def _read_value(f: BinaryIO, vtype: int) -> GGUFValue:
    if vtype == GGUF_TYPE_STRING:
        return GGUFValue(vtype=vtype, value=_read_str(f))
    if vtype == GGUF_TYPE_BOOL:
        (b,) = struct.unpack("<B", _read_exact(f, 1))
        return GGUFValue(vtype=vtype, value=bool(b))
    if vtype == GGUF_TYPE_ARRAY:
        elem_type, count = struct.unpack("<IQ", _read_exact(f, 12))
        items = [_read_value(f, elem_type).value for _ in range(count)]
        return GGUFValue(vtype=vtype, value=items, elem_type=elem_type)
    fmt = _SCALAR_FORMATS.get(vtype)
    if fmt is None:
        raise ValueError(f"Unsupported GGUF value type: {vtype}")
    size = struct.calcsize(fmt)
    (val,) = struct.unpack(fmt, _read_exact(f, size))
    return GGUFValue(vtype=vtype, value=val)


def _write_raw_value(buf: io.BytesIO, vtype: int, value: Any, elem_type: Optional[int] = None) -> None:
    if vtype == GGUF_TYPE_STRING:
        _write_str(buf, str(value))
        return
    if vtype == GGUF_TYPE_BOOL:
        buf.write(struct.pack("<B", 1 if value else 0))
        return
    if vtype == GGUF_TYPE_ARRAY:
        if elem_type is None:
            raise ValueError("elem_type is required for GGUF_TYPE_ARRAY")
        buf.write(struct.pack("<IQ", elem_type, len(value)))
        for item in value:
            if elem_type == GGUF_TYPE_ARRAY:
                raise ValueError("Nested GGUF arrays without inner elem_type are not supported")
            _write_raw_value(buf, elem_type, item)
        return
    fmt = _SCALAR_FORMATS.get(vtype)
    if fmt is None:
        raise ValueError(f"Unsupported GGUF value type: {vtype}")
    buf.write(struct.pack(fmt, value))


def map_tensor_name_ds4_to_llamacpp(name: str) -> str:
    """Map a ds4 Ergo tensor name to llama.cpp LLM_ARCH_ERGO tensor name."""
    match = _BLK_TENSOR_RE.match(name)
    if not match:
        return name
    prefix, suffix = match.groups()
    mapped = DS4_TO_LLAMACPP_TENSOR_SUFFIX.get(suffix)
    if mapped is None:
        return name
    return f"{prefix}{mapped}"


def _load_sentencepiece_vocab(tokenizer_model: Path) -> Tuple[List[str], List[float], List[int], bool]:
    """Load tokens, scores, token_type, and add_space_prefix from a SentencePiece .model file."""
    try:
        from sentencepiece import sentencepiece_model_pb2 as sp_model  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "sentencepiece package is required when --tokenizer-model is specified"
        ) from exc

    proto = sp_model.ModelProto()
    proto.ParseFromString(tokenizer_model.read_bytes())
    tokens: List[str] = []
    scores: List[float] = []
    token_types: List[int] = []
    for piece in proto.pieces:
        tokens.append(piece.piece)
        scores.append(float(piece.score))
        token_types.append(int(piece.type))
    add_space_prefix = bool(proto.normalizer_spec.add_dummy_prefix)
    return tokens, scores, token_types, add_space_prefix


def transform_kv_for_llamacpp(
    kv_list: List[Tuple[str, GGUFValue]],
    *,
    tokenizer_model: Optional[Path | str] = None,
) -> Tuple[List[Tuple[str, GGUFValue]], bool, List[str]]:
    """Transform ds4 Ergo KV pairs to llama.cpp Ergo KV pairs."""
    kv_map: Dict[str, GGUFValue] = dict(kv_list)
    out: List[Tuple[str, GGUFValue]] = []
    expert_count_converted = False
    added_keys: List[str] = []

    layer_counts_val = kv_map.get("ergo.layer_expert_counts")
    layer_counts: Optional[List[int]] = None
    if layer_counts_val is not None and layer_counts_val.vtype == GGUF_TYPE_ARRAY:
        layer_counts = [int(x) for x in layer_counts_val.value]

    sp_vocab: Optional[Tuple[List[str], List[float], List[int], bool]] = None
    if tokenizer_model is not None:
        sp_vocab = _load_sentencepiece_vocab(Path(tokenizer_model))

    is_ergo_bpe = (
        sp_vocab is None
        and kv_map.get("tokenizer.ggml.model") is not None
        and kv_map["tokenizer.ggml.model"].value == "bpe"
        and kv_map.get("tokenizer.ggml.pre") is not None
        and kv_map["tokenizer.ggml.pre"].value == "ergo"
    )
    drop_tokenizer_keys = {"tokenizer.ggml.merges", "tokenizer.ggml.pre"} if (sp_vocab is not None or is_ergo_bpe) else set()

    seen_keys = set()
    for key, val in kv_list:
        if key in drop_tokenizer_keys:
            continue
        seen_keys.add(key)
        if key == "ergo.expert_count":
            if layer_counts is not None:
                out.append((key, GGUFValue(vtype=GGUF_TYPE_ARRAY, value=layer_counts, elem_type=GGUF_TYPE_UINT32)))
                expert_count_converted = True
            else:
                out.append((key, val))
        elif key == "tokenizer.ggml.model" and (sp_vocab is not None or is_ergo_bpe):
            out.append((key, GGUFValue(vtype=GGUF_TYPE_STRING, value="llama")))
        elif key == "tokenizer.ggml.tokens" and sp_vocab is not None:
            out.append((key, GGUFValue(vtype=GGUF_TYPE_ARRAY, value=sp_vocab[0], elem_type=GGUF_TYPE_STRING)))
        elif key == "tokenizer.ggml.scores" and sp_vocab is not None:
            out.append((key, GGUFValue(vtype=GGUF_TYPE_ARRAY, value=sp_vocab[1], elem_type=GGUF_TYPE_FLOAT32)))
        elif key == "tokenizer.ggml.token_type" and sp_vocab is not None:
            out.append((key, GGUFValue(vtype=GGUF_TYPE_ARRAY, value=sp_vocab[2], elem_type=GGUF_TYPE_INT32)))
        elif key == "tokenizer.ggml.add_space_prefix" and sp_vocab is not None:
            out.append((key, GGUFValue(vtype=GGUF_TYPE_BOOL, value=sp_vocab[3])))
        else:
            out.append((key, val))

    if "ergo.expert_count" not in seen_keys and layer_counts is not None:
        out.append(("ergo.expert_count", GGUFValue(vtype=GGUF_TYPE_ARRAY, value=layer_counts, elem_type=GGUF_TYPE_UINT32)))
        expert_count_converted = True
        added_keys.append("ergo.expert_count")
        seen_keys.add("ergo.expert_count")

    for req_key, req_type, req_default in REQUIRED_ERGO_KV_DEFAULTS:
        if req_key not in seen_keys:
            out.append((req_key, GGUFValue(vtype=req_type, value=req_default)))
            added_keys.append(req_key)
            seen_keys.add(req_key)

    if "ergo.attention.sliding_window_pattern" not in seen_keys and "ergo.block_count" in kv_map:
        block_count = int(kv_map["ergo.block_count"].value)
        global_period_val = kv_map.get("ergo.attention.global_period")
        global_period = int(global_period_val.value) if global_period_val is not None else 4
        pattern = [(il + 1) % global_period != 0 for il in range(block_count)]
        out.append(
            (
                "ergo.attention.sliding_window_pattern",
                GGUFValue(vtype=GGUF_TYPE_ARRAY, value=pattern, elem_type=GGUF_TYPE_BOOL),
            )
        )
        added_keys.append("ergo.attention.sliding_window_pattern")
        seen_keys.add("ergo.attention.sliding_window_pattern")

    if sp_vocab is not None:
        sp_additions = [
            ("tokenizer.ggml.model", GGUFValue(GGUF_TYPE_STRING, "llama")),
            ("tokenizer.ggml.tokens", GGUFValue(GGUF_TYPE_ARRAY, sp_vocab[0], GGUF_TYPE_STRING)),
            ("tokenizer.ggml.scores", GGUFValue(GGUF_TYPE_ARRAY, sp_vocab[1], GGUF_TYPE_FLOAT32)),
            ("tokenizer.ggml.token_type", GGUFValue(GGUF_TYPE_ARRAY, sp_vocab[2], GGUF_TYPE_INT32)),
            ("tokenizer.ggml.add_space_prefix", GGUFValue(GGUF_TYPE_BOOL, sp_vocab[3])),
        ]
        for k, v in sp_additions:
            if k not in seen_keys:
                out.append((k, v))
                added_keys.append(k)
                seen_keys.add(k)
    elif is_ergo_bpe:
        if "tokenizer.ggml.scores" not in seen_keys and "tokenizer.ggml.tokens" in kv_map:
            tokens_list = kv_map["tokenizer.ggml.tokens"].value
            tt_val = kv_map.get("tokenizer.ggml.token_type")
            token_types_list = tt_val.value if tt_val is not None else None
            scores_list: List[float] = []
            for idx, tok in enumerate(tokens_list):
                if token_types_list is not None:
                    is_normal = int(token_types_list[idx]) == 1
                else:
                    is_normal = not (isinstance(tok, str) and tok.startswith("<") and tok.endswith(">"))
                scores_list.append(-float(idx) if is_normal else 0.0)
            out.append(("tokenizer.ggml.scores", GGUFValue(GGUF_TYPE_ARRAY, scores_list, GGUF_TYPE_FLOAT32)))
            added_keys.append("tokenizer.ggml.scores")
            seen_keys.add("tokenizer.ggml.scores")
        if "tokenizer.ggml.add_space_prefix" not in seen_keys:
            out.append(("tokenizer.ggml.add_space_prefix", GGUFValue(GGUF_TYPE_BOOL, False)))
            added_keys.append("tokenizer.ggml.add_space_prefix")
            seen_keys.add("tokenizer.ggml.add_space_prefix")

    return out, expert_count_converted, added_keys


def compute_residual_gate_fusion(norm_bytes: bytes, w_bytes: bytes) -> Tuple[bytes, bytes]:
    """Pre-fuse ds4 post_norm * sigmoid(w) and residual scale sqrt(1+sigmoid(w))*exp(-0.5*softplus(w))."""
    norm64 = np.frombuffer(norm_bytes, dtype="<f4").astype(np.float64)
    w64 = np.frombuffer(w_bytes, dtype="<f4").astype(np.float64)
    branch_scale = np.where(
        w64 >= 0.0,
        1.0 / (1.0 + np.exp(-np.clip(w64, 0.0, None))),
        np.exp(np.clip(w64, None, 0.0)) / (1.0 + np.exp(np.clip(w64, None, 0.0))),
    )
    softplus_w = np.logaddexp(0.0, w64)
    resid_scale = np.sqrt(1.0 + branch_scale) * np.exp(-0.5 * softplus_w)
    fused_norm = (norm64 * branch_scale).astype("<f4").tobytes()
    fused_resid = resid_scale.astype("<f4").tobytes()
    return fused_norm, fused_resid


def _index_residual_gate_pairs(
    tensors: List[TensorInfo],
) -> Tuple[Dict[Tuple[int, str], Tuple[TensorInfo, TensorInfo]], Dict[int, Tuple[int, str]], int]:
    """Validate paired residual-gate F32 tensors from header metadata without reading payloads."""
    groups: Dict[Tuple[int, str], Dict[str, Tuple[int, TensorInfo]]] = {}
    for t_idx, t in enumerate(tensors):
        m = _RESIDUAL_PAIR_RE.match(t.name)
        if not m:
            continue
        bid = int(m.group(1))
        kind = m.group(2)
        if kind in ("post_attn_norm", "attn_residual"):
            branch = "attn"
            role = "norm" if kind == "post_attn_norm" else "residual"
        else:
            branch = "ffn"
            role = "norm" if kind == "post_ffn_norm" else "residual"
        groups.setdefault((bid, branch), {})[role] = (t_idx, t)

    pairs: Dict[Tuple[int, str], Tuple[TensorInfo, TensorInfo]] = {}
    tensor_to_pair: Dict[int, Tuple[int, str]] = {}
    prefused_count = 0
    for key, pair in sorted(groups.items()):
        bid, branch = key
        if len(pair) != 2:
            raise ValueError(f"Unpaired residual gate tensor(s) in blk.{bid}.{branch}: {sorted(pair)}")
        idx_norm, t_norm = pair["norm"]
        idx_resid, t_resid = pair["residual"]
        if t_norm.ggml_type != GGML_TYPE_F32 or t_resid.ggml_type != GGML_TYPE_F32:
            raise ValueError(
                f"Residual gate tensors in blk.{bid}.{branch} must be F32 (got {t_norm.ggml_type}, {t_resid.ggml_type})"
            )
        n_elem_norm = math.prod(t_norm.dims) if t_norm.dims else 1
        n_elem_resid = math.prod(t_resid.dims) if t_resid.dims else 1
        if n_elem_norm != n_elem_resid:
            raise ValueError(
                f"Mismatched residual gate sizes in blk.{bid}.{branch}: {n_elem_norm} vs {n_elem_resid}"
            )
        pairs[key] = (t_norm, t_resid)
        tensor_to_pair[idx_norm] = key
        tensor_to_pair[idx_resid] = key
        prefused_count += 2

    return pairs, tensor_to_pair, prefused_count


def _compute_residual_patches_for_keys(
    f_in: BinaryIO,
    in_data_offset: int,
    pairs: Dict[Tuple[int, str], Tuple[TensorInfo, TensorInfo]],
    keys: List[Tuple[int, str]],
) -> Dict[int, bytes]:
    """Read and pre-fuse ONLY the requested residual-gate pairs from f_in."""
    patches_by_offset: Dict[int, bytes] = {}
    for key in keys:
        t_norm, t_resid = pairs[key]
        n_elem = math.prod(t_norm.dims) if t_norm.dims else 1
        nbytes = n_elem * 4
        f_in.seek(in_data_offset + t_norm.offset)
        norm_bytes = _read_exact(f_in, nbytes)
        f_in.seek(in_data_offset + t_resid.offset)
        resid_bytes = _read_exact(f_in, nbytes)
        fused_norm, fused_resid = compute_residual_gate_fusion(norm_bytes, resid_bytes)
        patches_by_offset[t_norm.offset] = fused_norm
        patches_by_offset[t_resid.offset] = fused_resid
    return patches_by_offset


def _collect_residual_gate_patches(
    f_in: BinaryIO,
    tensors: List[TensorInfo],
    in_data_offset: int,
    *,
    read_payload: bool = True,
) -> Tuple[List[Tuple[int, bytes]], int]:
    """Identify paired residual-gate F32 tensors and precompute fused F32 payloads."""
    pairs, _, prefused_count = _index_residual_gate_pairs(tensors)
    patches: List[Tuple[int, bytes]] = []
    if read_payload and pairs:
        patches_by_offset = _compute_residual_patches_for_keys(
            f_in, in_data_offset, pairs, list(pairs.keys())
        )
        patches = sorted(patches_by_offset.items(), key=lambda item: item[0])
    return patches, prefused_count


def read_gguf_header(f: BinaryIO) -> Tuple[List[Tuple[str, GGUFValue]], List[TensorInfo], int, int]:
    """Parse a GGUF v3 header and return (kv_list, tensors, alignment, data_offset)."""
    magic = _read_exact(f, 4)
    if magic != GGUF_MAGIC:
        raise ValueError(f"Invalid GGUF magic: {magic!r}")
    (version,) = struct.unpack("<I", _read_exact(f, 4))
    if version != GGUF_VERSION:
        raise ValueError(f"Unsupported GGUF version: {version} (expected {GGUF_VERSION})")
    tensor_count, kv_count = struct.unpack("<QQ", _read_exact(f, 16))

    kv_list: List[Tuple[str, GGUFValue]] = []
    alignment = DEFAULT_ALIGNMENT
    for _ in range(kv_count):
        key = _read_str(f)
        (vtype,) = struct.unpack("<I", _read_exact(f, 4))
        val = _read_value(f, vtype)
        if key == "general.alignment":
            alignment = int(val.value)
        kv_list.append((key, val))

    tensors: List[TensorInfo] = []
    for _ in range(tensor_count):
        name = _read_str(f)
        (n_dims,) = struct.unpack("<I", _read_exact(f, 4))
        dims = list(struct.unpack(f"<{n_dims}Q", _read_exact(f, 8 * n_dims)))
        ggml_type, offset = struct.unpack("<IQ", _read_exact(f, 12))
        tensors.append(TensorInfo(name=name, dims=dims, ggml_type=ggml_type, offset=offset))

    data_offset = align_up(f.tell(), alignment)
    return kv_list, tensors, alignment, data_offset


def build_gguf_header_bytes(
    kv_list: List[Tuple[str, GGUFValue]],
    tensors: List[TensorInfo],
    alignment: int,
) -> bytes:
    """Serialize a GGUF v3 header + zero padding up to alignment."""
    buf = io.BytesIO()
    buf.write(GGUF_MAGIC)
    buf.write(struct.pack("<IQQ", GGUF_VERSION, len(tensors), len(kv_list)))

    for key, val in kv_list:
        _write_str(buf, key)
        buf.write(struct.pack("<I", val.vtype))
        _write_raw_value(buf, val.vtype, val.value, val.elem_type)

    for t in tensors:
        _write_str(buf, t.name)
        buf.write(struct.pack("<I", len(t.dims)))
        if t.dims:
            buf.write(struct.pack(f"<{len(t.dims)}Q", *t.dims))
        buf.write(struct.pack("<IQ", t.ggml_type, t.offset))

    padded_size = align_up(buf.tell(), alignment)
    pad_len = padded_size - buf.tell()
    if pad_len > 0:
        buf.write(b"\x00" * pad_len)
    return buf.getvalue()


def format_split_path(output_prefix: Path | str, shard_idx_1based: int, total_shards: int) -> Path:
    """Format a llama-gguf-split compatible shard path: <prefix>-00001-of-0000N.gguf."""
    return Path(f"{output_prefix}-{shard_idx_1based:05d}-of-{total_shards:05d}.gguf")


def _compute_tensor_spans(
    tensors: List[TensorInfo],
    data_bytes: int,
    alignment: int,
) -> List[Tuple[int, int]]:
    """Compute (span_bytes, aligned_size) for each tensor from consecutive offsets."""
    if not tensors:
        return []
    ordered = sorted(enumerate(tensors), key=lambda item: item[1].offset)
    spans: List[Tuple[int, int]] = [(0, 0)] * len(tensors)
    for pos, (orig_idx, tensor) in enumerate(ordered):
        if tensor.offset < 0 or tensor.offset > data_bytes:
            raise ValueError(
                f"Tensor {tensor.name!r} offset {tensor.offset} out of data range [0, {data_bytes}]"
            )
        next_offset = ordered[pos + 1][1].offset if pos + 1 < len(ordered) else data_bytes
        span_bytes = next_offset - tensor.offset
        if span_bytes < 0:
            raise ValueError(
                f"Overlapping tensor offset for {tensor.name!r}: {tensor.offset} > {next_offset}"
            )
        aligned_size = align_up(span_bytes, alignment)
        spans[orig_idx] = (span_bytes, aligned_size)
    return spans


def _partition_tensors_for_split(
    tensors: List[TensorInfo],
    spans: List[Tuple[int, int]],
    max_shard_bytes: int,
) -> List[List[int]]:
    """Greedily partition tensor indices into shards <= max_shard_bytes (never splitting a tensor)."""
    if max_shard_bytes <= 0:
        raise ValueError(f"max_shard_bytes must be > 0, got {max_shard_bytes}")
    shards: List[List[int]] = []
    curr_shard: List[int] = []
    curr_bytes = 0
    for idx in range(len(tensors)):
        _, aligned_size = spans[idx]
        if curr_shard and curr_bytes + aligned_size > max_shard_bytes:
            shards.append(curr_shard)
            curr_shard = [idx]
            curr_bytes = aligned_size
        else:
            curr_shard.append(idx)
            curr_bytes += aligned_size
    if curr_shard:
        shards.append(curr_shard)
    return shards


def _build_shard_kv(
    base_kv: List[Tuple[str, GGUFValue]],
    shard_idx_0based: int,
    total_shards: int,
    total_tensors: int,
    alignment: int,
) -> List[Tuple[str, GGUFValue]]:
    """Build llama-gguf-split compatible KV metadata for shard i (0-based)."""
    split_kv = [
        ("split.no", GGUFValue(GGUF_TYPE_UINT16, shard_idx_0based)),
        ("split.count", GGUFValue(GGUF_TYPE_UINT16, total_shards)),
        ("split.tensors.count", GGUFValue(GGUF_TYPE_INT32, total_tensors)),
    ]
    if shard_idx_0based == 0:
        split_keys = {"split.no", "split.count", "split.tensors.count"}
        filtered = [(k, v) for k, v in base_kv if k not in split_keys]
        return filtered + split_kv
    return [("general.alignment", GGUFValue(GGUF_TYPE_UINT32, alignment))] + split_kv


def _stream_copy_bytes(
    f_in: BinaryIO,
    f_out: BinaryIO,
    nbytes: int,
    chunk_bytes: int,
    hasher: Optional[Any] = None,
) -> None:
    """Stream nbytes from f_in to f_out using a fixed-size buffer."""
    remaining = nbytes
    while remaining > 0:
        chunk = f_in.read(min(chunk_bytes, remaining))
        if not chunk:
            raise EOFError("Unexpected EOF while streaming tensor payload")
        f_out.write(chunk)
        if hasher is not None:
            hasher.update(chunk)
        remaining -= len(chunk)


def _write_and_hash(f_out: BinaryIO, data: bytes, hasher: Optional[Any]) -> None:
    f_out.write(data)
    if hasher is not None:
        hasher.update(data)


def plan_shards(
    f_in: BinaryIO,
    total_file_size: int,
    output_prefix: Path | str,
    max_shard_bytes: int,
    *,
    tokenizer_model: Optional[Path | str] = None,
) -> ShardedConversionPlan:
    """Read GGUF header from f_in and build a complete multi-shard conversion plan without reading payloads."""
    f_in.seek(0)
    kv_list, tensors, alignment, in_data_offset = read_gguf_header(f_in)
    if in_data_offset > total_file_size:
        raise ValueError(f"Corrupt GGUF: data_offset {in_data_offset} > file size {total_file_size}")
    data_bytes = total_file_size - in_data_offset

    new_kv, expert_count_converted, added_keys = transform_kv_for_llamacpp(
        kv_list, tokenizer_model=tokenizer_model
    )
    new_tensors: List[TensorInfo] = []
    renamed_count = 0
    for t in tensors:
        new_name = map_tensor_name_ds4_to_llamacpp(t.name)
        if new_name != t.name:
            renamed_count += 1
        new_tensors.append(TensorInfo(name=new_name, dims=t.dims, ggml_type=t.ggml_type, offset=t.offset))

    spans = _compute_tensor_spans(tensors, data_bytes, alignment)
    shard_groups = _partition_tensors_for_split(tensors, spans, max_shard_bytes)
    total_shards = len(shard_groups)
    total_tensors = len(tensors)

    residual_pairs, tensor_to_residual_pair, prefused_count = _index_residual_gate_pairs(tensors)

    shard_plans: List[ShardPlan] = []
    shard_headers: List[bytes] = []
    shard_tensor_lists: List[List[int]] = []

    for s_idx, t_indices in enumerate(shard_groups):
        shard_kv = _build_shard_kv(new_kv, s_idx, total_shards, total_tensors, alignment)
        shard_tensor_infos: List[TensorInfo] = []
        shard_offset = 0
        for t_idx in t_indices:
            nt = new_tensors[t_idx]
            _, aligned_size = spans[t_idx]
            shard_tensor_infos.append(
                TensorInfo(
                    name=nt.name,
                    dims=nt.dims,
                    ggml_type=nt.ggml_type,
                    offset=shard_offset,
                )
            )
            shard_offset += aligned_size

        header_bytes = build_gguf_header_bytes(shard_kv, shard_tensor_infos, alignment)
        out_path = format_split_path(output_prefix, s_idx + 1, total_shards)
        shard_plans.append(
            ShardPlan(
                shard_idx=s_idx + 1,
                total_shards=total_shards,
                out_path=str(out_path),
                n_tensors=len(t_indices),
                header_bytes=len(header_bytes),
                payload_bytes=shard_offset,
                bytes=len(header_bytes) + shard_offset,
            )
        )
        shard_headers.append(header_bytes)
        shard_tensor_lists.append(t_indices)

    return ShardedConversionPlan(
        kv_in=len(kv_list),
        kv_out=len(new_kv),
        tensors_total=total_tensors,
        tensors_renamed=renamed_count,
        tensors_prefused=prefused_count,
        expert_count_converted=expert_count_converted,
        added_keys=added_keys,
        in_data_offset=in_data_offset,
        data_bytes=data_bytes,
        alignment=alignment,
        new_kv=new_kv,
        tensors=tensors,
        new_tensors=new_tensors,
        spans=spans,
        shard_plans=shard_plans,
        shard_headers=shard_headers,
        shard_tensor_lists=shard_tensor_lists,
        residual_pairs=residual_pairs,
        tensor_to_residual_pair=tensor_to_residual_pair,
    )


def min_source_offset_for_shards(plan: ShardedConversionPlan, shard_indices_0based: List[int]) -> int:
    """Return the minimum byte offset in the source GGUF needed to build the given shards."""
    if not shard_indices_0based:
        return plan.in_data_offset + plan.data_bytes
    min_off: Optional[int] = None
    for s_idx in shard_indices_0based:
        for t_idx in plan.shard_tensor_lists[s_idx]:
            off = plan.in_data_offset + plan.tensors[t_idx].offset
            if min_off is None or off < min_off:
                min_off = off
            pair_key = plan.tensor_to_residual_pair.get(t_idx)
            if pair_key is not None:
                t_norm, t_resid = plan.residual_pairs[pair_key]
                for partner in (t_norm, t_resid):
                    p_off = plan.in_data_offset + partner.offset
                    if p_off < min_off:
                        min_off = p_off
    return min_off if min_off is not None else (plan.in_data_offset + plan.data_bytes)


def write_gguf_shard(
    f_in: BinaryIO,
    plan: ShardedConversionPlan,
    shard_idx_0based: int,
    out_path: Optional[Path | str] = None,
    *,
    chunk_bytes: int = DEFAULT_CHUNK_BYTES,
    compute_sha256: bool = False,
) -> Tuple[Path, int, Optional[str]]:
    """Write a single shard with lazy per-shard residual-gate pre-fusion and optional streaming SHA256."""
    shard_plan = plan.shard_plans[shard_idx_0based]
    target_path = Path(out_path) if out_path is not None else Path(shard_plan.out_path)
    target_path.parent.mkdir(parents=True, exist_ok=True)

    t_indices = plan.shard_tensor_lists[shard_idx_0based]
    needed_pair_keys = sorted(
        {plan.tensor_to_residual_pair[t_idx] for t_idx in t_indices if t_idx in plan.tensor_to_residual_pair}
    )
    patches_by_offset = (
        _compute_residual_patches_for_keys(
            f_in, plan.in_data_offset, plan.residual_pairs, needed_pair_keys
        )
        if needed_pair_keys
        else {}
    )

    hasher = hashlib.sha256() if compute_sha256 else None
    header = plan.shard_headers[shard_idx_0based]
    with target_path.open("wb") as f_out:
        _write_and_hash(f_out, header, hasher)
        for t_idx in t_indices:
            orig_tensor = plan.tensors[t_idx]
            span_bytes, aligned_size = plan.spans[t_idx]
            fused = patches_by_offset.get(orig_tensor.offset)
            if fused is not None:
                if len(fused) > aligned_size:
                    raise ValueError(
                        f"Fused tensor {orig_tensor.name!r} exceeds aligned size: "
                        f"{len(fused)} > {aligned_size}"
                    )
                _write_and_hash(f_out, fused, hasher)
                pad = aligned_size - len(fused)
                if pad > 0:
                    _write_and_hash(f_out, b"\x00" * pad, hasher)
            else:
                f_in.seek(plan.in_data_offset + orig_tensor.offset)
                _stream_copy_bytes(f_in, f_out, span_bytes, chunk_bytes, hasher=hasher)
                pad = aligned_size - span_bytes
                if pad > 0:
                    _write_and_hash(f_out, b"\x00" * pad, hasher)

    return target_path, shard_plan.bytes, (hasher.hexdigest() if hasher is not None else None)


def _convert_gguf_sharded(
    f_in: BinaryIO,
    total_file_size: int,
    output_prefix: Path | str,
    max_shard_bytes: int,
    *,
    tokenizer_model: Optional[Path | str],
    dry_run: bool,
    plan_shards_only: bool,
    only_shard: Optional[int],
    chunk_bytes: int,
) -> ConversionStats:
    """Plan and/or write llama-gguf-split compatible multi-shard GGUF files."""
    plan = plan_shards(
        f_in,
        total_file_size,
        output_prefix,
        max_shard_bytes,
        tokenizer_model=tokenizer_model,
    )
    total_shards = len(plan.shard_plans)
    if only_shard is not None and (only_shard < 1 or only_shard > total_shards):
        raise ValueError(f"--only-shard must be in [1, {total_shards}], got {only_shard}")

    if not dry_run and not plan_shards_only:
        target_indices = [only_shard - 1] if only_shard is not None else list(range(total_shards))
        for s_idx in target_indices:
            write_gguf_shard(f_in, plan, s_idx, chunk_bytes=chunk_bytes)

    return ConversionStats(
        kv_in=plan.kv_in,
        kv_out=plan.kv_out,
        tensors_total=plan.tensors_total,
        tensors_renamed=plan.tensors_renamed,
        tensors_prefused=plan.tensors_prefused,
        expert_count_converted=plan.expert_count_converted,
        added_keys=plan.added_keys,
        in_data_offset=plan.in_data_offset,
        out_data_offset=plan.shard_plans[0].header_bytes if plan.shard_plans else 0,
        data_bytes=plan.data_bytes,
        shards=plan.shard_plans,
    )


def convert_gguf_stream_for_llamacpp(
    f_in: BinaryIO,
    output_path: Optional[Path | str] = None,
    *,
    total_file_size: Optional[int] = None,
    dry_run: bool = False,
    chunk_bytes: int = DEFAULT_CHUNK_BYTES,
    tokenizer_model: Optional[Path | str] = None,
    split_max_gb: Optional[float] = None,
    split_max_bytes: Optional[int] = None,
    only_shard: Optional[int] = None,
    plan_shards: bool = False,
    default_output_prefix: Optional[Path | str] = None,
) -> ConversionStats:
    """Convert a ds4 Ergo GGUF stream (any seekable BinaryIO) to llama.cpp Ergo GGUF in constant RAM."""
    if split_max_gb is not None and split_max_bytes is not None:
        raise ValueError("Specify at most one of split_max_gb or split_max_bytes")

    max_shard_bytes: Optional[int] = None
    if split_max_gb is not None:
        if split_max_gb <= 0:
            raise ValueError(f"split_max_gb must be > 0, got {split_max_gb}")
        max_shard_bytes = int(split_max_gb * (1024**3))
    elif split_max_bytes is not None:
        if split_max_bytes <= 0:
            raise ValueError(f"split_max_bytes must be > 0, got {split_max_bytes}")
        max_shard_bytes = int(split_max_bytes)

    if (only_shard is not None or plan_shards) and max_shard_bytes is None:
        raise ValueError("only_shard and plan_shards require split_max_gb or split_max_bytes")
    if not dry_run and not plan_shards and output_path is None:
        raise ValueError("output_path is required unless dry_run=True or plan_shards=True")

    if total_file_size is None:
        f_in.seek(0, io.SEEK_END)
        total_file_size = f_in.tell()

    if max_shard_bytes is not None:
        output_prefix = output_path if output_path is not None else (default_output_prefix or Path("output"))
        return _convert_gguf_sharded(
            f_in=f_in,
            total_file_size=total_file_size,
            output_prefix=output_prefix,
            max_shard_bytes=max_shard_bytes,
            tokenizer_model=tokenizer_model,
            dry_run=dry_run,
            plan_shards_only=plan_shards,
            only_shard=only_shard,
            chunk_bytes=chunk_bytes,
        )

    f_in.seek(0)
    kv_list, tensors, alignment, in_data_offset = read_gguf_header(f_in)
    if in_data_offset > total_file_size:
        raise ValueError(f"Corrupt GGUF: data_offset {in_data_offset} > file size {total_file_size}")
    data_bytes = total_file_size - in_data_offset

    new_kv, expert_count_converted, added_keys = transform_kv_for_llamacpp(
        kv_list, tokenizer_model=tokenizer_model
    )
    new_tensors: List[TensorInfo] = []
    renamed_count = 0
    for t in tensors:
        new_name = map_tensor_name_ds4_to_llamacpp(t.name)
        if new_name != t.name:
            renamed_count += 1
        new_tensors.append(TensorInfo(name=new_name, dims=t.dims, ggml_type=t.ggml_type, offset=t.offset))

    patches, prefused_count = _collect_residual_gate_patches(
        f_in, tensors, in_data_offset, read_payload=not dry_run
    )

    header_bytes = build_gguf_header_bytes(new_kv, new_tensors, alignment)
    out_data_offset = len(header_bytes)

    if not dry_run:
        out_path = Path(output_path)  # type: ignore[arg-type]
        out_path.parent.mkdir(parents=True, exist_ok=True)
        f_in.seek(in_data_offset)
        with out_path.open("wb") as f_out:
            f_out.write(header_bytes)
            remaining = data_bytes
            cursor = 0
            patch_idx = 0
            while remaining > 0:
                to_read = min(chunk_bytes, remaining)
                chunk = f_in.read(to_read)
                if not chunk:
                    raise EOFError("Unexpected EOF while streaming tensor payload")
                chunk_end = cursor + len(chunk)
                while patch_idx < len(patches) and patches[patch_idx][0] + len(patches[patch_idx][1]) <= cursor:
                    patch_idx += 1
                if patch_idx < len(patches) and patches[patch_idx][0] < chunk_end:
                    buf = bytearray(chunk)
                    j = patch_idx
                    while j < len(patches) and patches[j][0] < chunk_end:
                        p_start, p_bytes = patches[j]
                        p_end = p_start + len(p_bytes)
                        ov_start = max(cursor, p_start)
                        ov_end = min(chunk_end, p_end)
                        buf[ov_start - cursor : ov_end - cursor] = p_bytes[
                            ov_start - p_start : ov_end - p_start
                        ]
                        j += 1
                    f_out.write(buf)
                else:
                    f_out.write(chunk)
                cursor = chunk_end
                remaining -= len(chunk)

    return ConversionStats(
        kv_in=len(kv_list),
        kv_out=len(new_kv),
        tensors_total=len(tensors),
        tensors_renamed=renamed_count,
        tensors_prefused=prefused_count,
        expert_count_converted=expert_count_converted,
        added_keys=added_keys,
        in_data_offset=in_data_offset,
        out_data_offset=out_data_offset,
        data_bytes=data_bytes,
    )


def convert_gguf_for_llamacpp(
    input_path: Path | str | BinaryIO,
    output_path: Optional[Path | str] = None,
    *,
    dry_run: bool = False,
    chunk_bytes: int = DEFAULT_CHUNK_BYTES,
    tokenizer_model: Optional[Path | str] = None,
    split_max_gb: Optional[float] = None,
    split_max_bytes: Optional[int] = None,
    only_shard: Optional[int] = None,
    plan_shards: bool = False,
    total_file_size: Optional[int] = None,
) -> ConversionStats:
    """Convert a ds4 Ergo GGUF (file path or seekable BinaryIO) to llama.cpp Ergo GGUF in constant RAM."""
    if not isinstance(input_path, (str, Path)):
        return convert_gguf_stream_for_llamacpp(
            input_path,
            output_path,
            total_file_size=total_file_size,
            dry_run=dry_run,
            chunk_bytes=chunk_bytes,
            tokenizer_model=tokenizer_model,
            split_max_gb=split_max_gb,
            split_max_bytes=split_max_bytes,
            only_shard=only_shard,
            plan_shards=plan_shards,
        )

    in_path = Path(input_path)
    if not in_path.is_file():
        raise FileNotFoundError(f"Input GGUF not found: {in_path}")
    file_size = in_path.stat().st_size if total_file_size is None else total_file_size
    with in_path.open("rb") as f_in:
        return convert_gguf_stream_for_llamacpp(
            f_in,
            output_path,
            total_file_size=file_size,
            dry_run=dry_run,
            chunk_bytes=chunk_bytes,
            tokenizer_model=tokenizer_model,
            split_max_gb=split_max_gb,
            split_max_bytes=split_max_bytes,
            only_shard=only_shard,
            plan_shards=plan_shards,
            default_output_prefix=in_path.with_suffix(""),
        )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Convert ds4 Ergo GGUF header to llama.cpp Ergo GGUF (constant-RAM streaming)."
    )
    parser.add_argument("--input", "-i", required=True, help="Input ds4 Ergo GGUF path")
    parser.add_argument("--output", "-o", default=None, help="Output llama.cpp Ergo GGUF path")
    parser.add_argument("--dry-run", action="store_true", help="Inspect and report header changes without writing")
    parser.add_argument(
        "--tokenizer-model",
        default=None,
        help="Optional SentencePiece tokenizer.model path to populate llama.cpp SPM vocab metadata",
    )
    parser.add_argument(
        "--chunk-bytes",
        type=int,
        default=DEFAULT_CHUNK_BYTES,
        help=f"Streaming copy buffer size in bytes (default: {DEFAULT_CHUNK_BYTES})",
    )
    parser.add_argument(
        "--split-max-gb",
        type=float,
        default=None,
        help="Enable llama-gguf-split compatible multi-shard output with max GiB per shard (e.g. 22.0)",
    )
    parser.add_argument(
        "--split-max-bytes",
        type=int,
        default=None,
        help="Enable llama-gguf-split compatible multi-shard output with max bytes per shard",
    )
    parser.add_argument(
        "--only-shard",
        "--shard-index",
        dest="only_shard",
        type=int,
        default=None,
        help="1-based shard index to write (with --split-max-gb/--split-max-bytes); prints JSON summary",
    )
    parser.add_argument(
        "--plan-shards",
        action="store_true",
        help="Print exact shard plan (count, paths, sizes) as JSON without writing data",
    )
    args = parser.parse_args()

    if args.split_max_gb is not None and args.split_max_bytes is not None:
        parser.error("Specify at most one of --split-max-gb or --split-max-bytes")
    if (args.only_shard is not None or args.plan_shards) and (
        args.split_max_gb is None and args.split_max_bytes is None
    ):
        parser.error("--only-shard and --plan-shards require --split-max-gb or --split-max-bytes")

    stats = convert_gguf_for_llamacpp(
        args.input,
        args.output,
        dry_run=args.dry_run,
        chunk_bytes=args.chunk_bytes,
        tokenizer_model=args.tokenizer_model,
        split_max_gb=args.split_max_gb,
        split_max_bytes=args.split_max_bytes,
        only_shard=args.only_shard,
        plan_shards=args.plan_shards,
    )
    if args.plan_shards:
        print(
            json.dumps(
                {
                    "total_shards": len(stats.shards),
                    "total_tensors": stats.tensors_total,
                    "shards": [
                        {
                            "shard_idx": s.shard_idx,
                            "out_path": s.out_path,
                            "n_tensors": s.n_tensors,
                            "header_bytes": s.header_bytes,
                            "payload_bytes": s.payload_bytes,
                            "bytes": s.bytes,
                        }
                        for s in stats.shards
                    ],
                },
                indent=2,
            )
        )
        return 0
    if args.only_shard is not None and not args.dry_run:
        s = stats.shards[args.only_shard - 1]
        print(
            json.dumps(
                {
                    "shard_idx": s.shard_idx,
                    "total_shards": s.total_shards,
                    "out_path": s.out_path,
                    "n_tensors": s.n_tensors,
                    "bytes": s.bytes,
                }
            )
        )
        return 0
    print(
        f"GGUF conversion {'(dry-run) ' if args.dry_run else ''}complete: "
        f"kv={stats.kv_in}->{stats.kv_out}, "
        f"tensors={stats.tensors_total} (renamed={stats.tensors_renamed}, prefused={stats.tensors_prefused}), "
        f"expert_count_array={stats.expert_count_converted}, "
        f"added_keys={stats.added_keys}, "
        f"data_offset={stats.in_data_offset}->{stats.out_data_offset}, "
        f"payload_bytes={stats.data_bytes}"
        + (f", shards={len(stats.shards)}" if stats.shards else "")
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
