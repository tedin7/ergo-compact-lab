#!/usr/bin/env python3
"""Streaming (constant-RAM) GGUF v3 header converter: ds4 Ergo GGUF -> llama.cpp Ergo GGUF.

Rewrites ONLY the GGUF v3 metadata KV pairs and tensor names in the header while
streaming the entire tensor data payload (e.g. 207.50 GB) untouched in fixed-size
chunks, preserving 32-byte (or general.alignment) GGUF data alignment.
"""

from __future__ import annotations

import argparse
import io
import math
import os
import re
import struct
from dataclasses import dataclass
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


def _collect_residual_gate_patches(
    f_in: BinaryIO,
    tensors: List[TensorInfo],
    in_data_offset: int,
    *,
    read_payload: bool = True,
) -> Tuple[List[Tuple[int, bytes]], int]:
    """Identify paired residual-gate F32 tensors and precompute fused F32 payloads."""
    groups: Dict[Tuple[int, str], Dict[str, TensorInfo]] = {}
    for t in tensors:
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
        groups.setdefault((bid, branch), {})[role] = t

    patches: List[Tuple[int, bytes]] = []
    prefused_count = 0
    for (bid, branch), pair in sorted(groups.items()):
        if len(pair) != 2:
            raise ValueError(f"Unpaired residual gate tensor(s) in blk.{bid}.{branch}: {sorted(pair)}")
        t_norm = pair["norm"]
        t_resid = pair["residual"]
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
        prefused_count += 2
        if read_payload:
            nbytes = n_elem_norm * 4
            f_in.seek(in_data_offset + t_norm.offset)
            norm_bytes = _read_exact(f_in, nbytes)
            f_in.seek(in_data_offset + t_resid.offset)
            resid_bytes = _read_exact(f_in, nbytes)
            fused_norm, fused_resid = compute_residual_gate_fusion(norm_bytes, resid_bytes)
            patches.append((t_norm.offset, fused_norm))
            patches.append((t_resid.offset, fused_resid))

    patches.sort(key=lambda item: item[0])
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


def convert_gguf_for_llamacpp(
    input_path: Path | str,
    output_path: Optional[Path | str] = None,
    *,
    dry_run: bool = False,
    chunk_bytes: int = DEFAULT_CHUNK_BYTES,
    tokenizer_model: Optional[Path | str] = None,
) -> ConversionStats:
    """Convert a ds4 Ergo GGUF to llama.cpp Ergo GGUF in constant RAM."""
    in_path = Path(input_path)
    if not in_path.is_file():
        raise FileNotFoundError(f"Input GGUF not found: {in_path}")
    if not dry_run and output_path is None:
        raise ValueError("output_path is required unless dry_run=True")

    total_file_size = in_path.stat().st_size
    with in_path.open("rb") as f_in:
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
    args = parser.parse_args()

    stats = convert_gguf_for_llamacpp(
        args.input,
        args.output,
        dry_run=args.dry_run,
        chunk_bytes=args.chunk_bytes,
        tokenizer_model=args.tokenizer_model,
    )
    print(
        f"GGUF conversion {'(dry-run) ' if args.dry_run else ''}complete: "
        f"kv={stats.kv_in}->{stats.kv_out}, "
        f"tensors={stats.tensors_total} (renamed={stats.tensors_renamed}, prefused={stats.tensors_prefused}), "
        f"expert_count_array={stats.expert_count_converted}, "
        f"added_keys={stats.added_keys}, "
        f"data_offset={stats.in_data_offset}->{stats.out_data_offset}, "
        f"payload_bytes={stats.data_bytes}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
