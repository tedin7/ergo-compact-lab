#!/usr/bin/env python3
"""Unit tests for assembler/convert_gguf_for_llamacpp.py."""

from __future__ import annotations

import hashlib
import json
import math
import os
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from convert_gguf_for_llamacpp import (
    DEFAULT_ALIGNMENT,
    GGUF_TYPE_ARRAY,
    GGUF_TYPE_BOOL,
    GGUF_TYPE_FLOAT32,
    GGUF_TYPE_INT32,
    GGUF_TYPE_STRING,
    GGUF_TYPE_UINT16,
    GGUF_TYPE_UINT32,
    GGUFValue,
    TensorInfo,
    align_up,
    build_gguf_header_bytes,
    compute_residual_gate_fusion,
    convert_gguf_for_llamacpp,
    map_tensor_name_ds4_to_llamacpp,
    read_gguf_header,
)


def _build_synthetic_ds4_gguf(path: Path, n_layers: int = 3) -> tuple[bytes, dict[str, bytes]]:
    """Create a valid synthetic ds4 compact Ergo GGUF v3 file with deterministic tensor bytes."""
    kv_list = [
        ("general.architecture", GGUFValue(GGUF_TYPE_STRING, "ergo")),
        ("general.name", GGUFValue(GGUF_TYPE_STRING, "Ergo-1.0-Compact-Synth")),
        ("ergo.block_count", GGUFValue(GGUF_TYPE_UINT32, n_layers)),
        ("ergo.leading_dense_block_count", GGUFValue(GGUF_TYPE_UINT32, 1)),
        ("ergo.expert_count", GGUFValue(GGUF_TYPE_UINT32, 256)),
        ("ergo.layer_expert_counts", GGUFValue(GGUF_TYPE_ARRAY, [0, 256, 160][:n_layers], GGUF_TYPE_UINT32)),
        ("ergo.expert_used_count", GGUFValue(GGUF_TYPE_UINT32, 8)),
        ("ergo.expert_feed_forward_length", GGUFValue(GGUF_TYPE_UINT32, 1024)),
        ("ergo.expert_shared_feed_forward_length", GGUFValue(GGUF_TYPE_UINT32, 2048)),
        ("ergo.attention.sliding_window", GGUFValue(GGUF_TYPE_UINT32, 512)),
        ("ergo.attention.layer_norm_rms_epsilon", GGUFValue(GGUF_TYPE_FLOAT32, 1e-6)),
        ("ergo.expert_weights_scale", GGUFValue(GGUF_TYPE_FLOAT32, 1.0)),
    ]

    tensor_specs = [
        ("token_embd.weight", [64, 128], 8, 256),  # Q8_0
        ("blk.0.attn_norm.weight", [64], 0, 256),
        ("blk.0.post_attn_norm.weight", [64], 0, 256),
        ("blk.0.attn_residual.weight", [64], 0, 256),
        ("blk.0.post_ffn_norm.weight", [64], 0, 256),
        ("blk.0.ffn_residual.weight", [64], 0, 256),
        ("blk.1.post_attn_norm.weight", [64], 0, 256),
        ("blk.1.attn_residual.weight", [64], 0, 256),
        ("blk.1.post_ffn_norm.weight", [64], 0, 256),
        ("blk.1.ffn_residual.weight", [64], 0, 256),
        ("blk.1.exp_probs_b.weight", [256], 0, 1024),
        ("blk.1.ffn_exp_norm.weight", [64, 256], 0, 512),
        ("blk.1.ffn_shexp_norm.weight", [64], 0, 256),
        ("blk.1.ffn_up_exps.weight", [64, 1024, 256], 16, 4096),  # IQ2_XXS
        ("blk.2.exp_probs_b.weight", [160], 0, 640),
        ("blk.2.ffn_exp_norm.weight", [64, 160], 0, 320),
        ("blk.2.ffn_shexp_norm.weight", [64], 0, 256),
        ("output.weight", [64, 128], 8, 256),
    ]

    tensors: list[TensorInfo] = []
    payload_chunks: list[bytes] = []
    per_tensor_bytes: dict[str, bytes] = {}
    offset = 0
    for idx, (name, dims, ggml_type, nbytes) in enumerate(tensor_specs):
        raw = bytes(((idx * 37 + j) & 0xFF) for j in range(nbytes))
        aligned_nbytes = align_up(nbytes, DEFAULT_ALIGNMENT)
        padded_raw = raw + b"\x00" * (aligned_nbytes - nbytes)
        tensors.append(TensorInfo(name=name, dims=dims, ggml_type=ggml_type, offset=offset))
        payload_chunks.append(padded_raw)
        per_tensor_bytes[name] = raw
        offset += aligned_nbytes

    header = build_gguf_header_bytes(kv_list, tensors, DEFAULT_ALIGNMENT)
    payload = b"".join(payload_chunks)
    path.write_bytes(header + payload)
    return payload, per_tensor_bytes


def test_convert_gguf_header_and_payload_integrity(tmp_path: Path) -> None:
    in_path = tmp_path / "ds4_compact.gguf"
    out_path = tmp_path / "llamacpp_compact.gguf"
    expected_payload, _ = _build_synthetic_ds4_gguf(in_path, n_layers=3)

    # Use small chunk_bytes to exercise multi-chunk streaming loop
    stats = convert_gguf_for_llamacpp(in_path, out_path, chunk_bytes=1024)

    assert stats.expert_count_converted is True
    assert stats.tensors_total == 18
    # 4 blk.0 + 7 blk.1 + 3 blk.2 = 14 renamed tensors
    assert stats.tensors_renamed == 14
    # 4 blk.0 + 4 blk.1 residual-gate F32 tensors pre-fused
    assert stats.tensors_prefused == 8
    assert "ergo.expert_gating_func" in stats.added_keys
    assert "ergo.expert_weights_norm" in stats.added_keys
    assert "ergo.expert_shared_count" in stats.added_keys
    assert "ergo.attention.sliding_window_pattern" in stats.added_keys
    assert stats.data_bytes == len(expected_payload)
    assert stats.out_data_offset % DEFAULT_ALIGNMENT == 0

    with out_path.open("rb") as f_out:
        kv_list, out_tensors, alignment, data_offset = read_gguf_header(f_out)
        assert alignment == DEFAULT_ALIGNMENT
        assert data_offset == stats.out_data_offset
        assert data_offset % DEFAULT_ALIGNMENT == 0

        kv_map = dict(kv_list)
        assert kv_map["ergo.expert_count"].vtype == GGUF_TYPE_ARRAY
        assert kv_map["ergo.expert_count"].elem_type == GGUF_TYPE_UINT32
        assert kv_map["ergo.expert_count"].value == [0, 256, 160]
        assert kv_map["ergo.expert_gating_func"].value == 2
        assert kv_map["ergo.expert_weights_norm"].vtype == GGUF_TYPE_BOOL
        assert kv_map["ergo.expert_weights_norm"].value is True
        assert kv_map["ergo.expert_weights_scale"].value == pytest.approx(1.0)
        assert kv_map["ergo.attention.sliding_window"].value == 512
        assert kv_map["ergo.leading_dense_block_count"].value == 1
        assert kv_map["ergo.expert_shared_count"].value == 1
        assert kv_map["ergo.attention.sliding_window_pattern"].vtype == GGUF_TYPE_ARRAY
        assert kv_map["ergo.attention.sliding_window_pattern"].elem_type == GGUF_TYPE_BOOL
        assert kv_map["ergo.attention.sliding_window_pattern"].value == [True, True, True]

        out_names = {t.name for t in out_tensors}
        expected_renamed = {
            "blk.0.post_attention_norm.weight",
            "blk.0.attn_resid_scale.weight",
            "blk.0.post_ffw_norm.weight",
            "blk.0.ffn_resid_scale.weight",
            "blk.1.post_attention_norm.weight",
            "blk.1.attn_resid_scale.weight",
            "blk.1.post_ffw_norm.weight",
            "blk.1.ffn_resid_scale.weight",
            "blk.1.exp_probs_b.bias",
            "blk.1.ffn_post_exp_norm.weight",
            "blk.1.ffn_post_shexp_norm.weight",
            "blk.2.exp_probs_b.bias",
            "blk.2.ffn_post_exp_norm.weight",
            "blk.2.ffn_post_shexp_norm.weight",
        }
        assert expected_renamed.issubset(out_names)
        assert "token_embd.weight" in out_names
        assert "blk.1.ffn_up_exps.weight" in out_names
        assert "output.weight" in out_names

        # Verify all non-residual-gate tensors are identical bit-for-bit, and residual-gate tensors are pre-fused
        _, per_tensor_in = _build_synthetic_ds4_gguf(tmp_path / "ref_in.gguf", n_layers=3)
        prefused_out_names = {
            "blk.0.post_attention_norm.weight",
            "blk.0.attn_resid_scale.weight",
            "blk.0.post_ffw_norm.weight",
            "blk.0.ffn_resid_scale.weight",
            "blk.1.post_attention_norm.weight",
            "blk.1.attn_resid_scale.weight",
            "blk.1.post_ffw_norm.weight",
            "blk.1.ffn_resid_scale.weight",
        }
        out_by_name = {t.name: t for t in out_tensors}
        for orig_name, orig_bytes in per_tensor_in.items():
            mapped_name = map_tensor_name_ds4_to_llamacpp(orig_name)
            t_out = out_by_name[mapped_name]
            f_out.seek(data_offset + t_out.offset)
            actual_bytes = f_out.read(len(orig_bytes))
            if mapped_name not in prefused_out_names:
                assert hashlib.sha256(actual_bytes).digest() == hashlib.sha256(orig_bytes).digest(), mapped_name

        for bid in (0, 1):
            exp_attn_norm, exp_attn_resid = compute_residual_gate_fusion(
                per_tensor_in[f"blk.{bid}.post_attn_norm.weight"],
                per_tensor_in[f"blk.{bid}.attn_residual.weight"],
            )
            t_an = out_by_name[f"blk.{bid}.post_attention_norm.weight"]
            t_ar = out_by_name[f"blk.{bid}.attn_resid_scale.weight"]
            f_out.seek(data_offset + t_an.offset)
            assert f_out.read(len(exp_attn_norm)) == exp_attn_norm
            f_out.seek(data_offset + t_ar.offset)
            assert f_out.read(len(exp_attn_resid)) == exp_attn_resid

            exp_ffn_norm, exp_ffn_resid = compute_residual_gate_fusion(
                per_tensor_in[f"blk.{bid}.post_ffn_norm.weight"],
                per_tensor_in[f"blk.{bid}.ffn_residual.weight"],
            )
            t_fn = out_by_name[f"blk.{bid}.post_ffw_norm.weight"]
            t_fr = out_by_name[f"blk.{bid}.ffn_resid_scale.weight"]
            f_out.seek(data_offset + t_fn.offset)
            assert f_out.read(len(exp_ffn_norm)) == exp_ffn_norm
            f_out.seek(data_offset + t_fr.offset)
            assert f_out.read(len(exp_ffn_resid)) == exp_ffn_resid


def test_convert_gguf_dry_run_does_not_write(tmp_path: Path) -> None:
    in_path = tmp_path / "ds4_compact.gguf"
    out_path = tmp_path / "should_not_exist.gguf"
    _build_synthetic_ds4_gguf(in_path, n_layers=3)

    stats = convert_gguf_for_llamacpp(in_path, out_path, dry_run=True)
    assert not out_path.exists()
    assert stats.tensors_renamed == 14
    assert stats.tensors_prefused == 8
    assert stats.expert_count_converted is True


def _build_e2e_ds4_gguf(in_path: Path) -> int:
    """Build a valid 3-layer [0, 8, 12] synthetic ds4 Ergo GGUF and return total tensor payload bytes."""
    n_layers = 3
    n_dense = 1
    n_embd = 64
    n_head = 4
    n_head_kv = 2
    head_dim = 16
    n_ff = 128
    n_ff_exp = 32
    n_ff_shexp = 64
    layer_experts = [0, 8, 12]
    n_vocab = 32

    tokens = ["<unk>", "<s>", "</s>"] + [chr(ord("a") + i) for i in range(n_vocab - 3)]
    token_types = [2, 3, 3] + [1] * (n_vocab - 3)

    kv_list = [
        ("general.architecture", GGUFValue(GGUF_TYPE_STRING, "ergo")),
        ("general.name", GGUFValue(GGUF_TYPE_STRING, "Ergo-1.0-E2E-Synth")),
        ("general.file_type", GGUFValue(GGUF_TYPE_UINT32, 0)),
        ("ergo.context_length", GGUFValue(GGUF_TYPE_UINT32, 128)),
        ("ergo.embedding_length", GGUFValue(GGUF_TYPE_UINT32, n_embd)),
        ("ergo.block_count", GGUFValue(GGUF_TYPE_UINT32, n_layers)),
        ("ergo.leading_dense_block_count", GGUFValue(GGUF_TYPE_UINT32, n_dense)),
        ("ergo.feed_forward_length", GGUFValue(GGUF_TYPE_UINT32, n_ff)),
        ("ergo.expert_feed_forward_length", GGUFValue(GGUF_TYPE_UINT32, n_ff_exp)),
        ("ergo.expert_shared_feed_forward_length", GGUFValue(GGUF_TYPE_UINT32, n_ff_shexp)),
        ("ergo.expert_count", GGUFValue(GGUF_TYPE_UINT32, 12)),
        ("ergo.layer_expert_counts", GGUFValue(GGUF_TYPE_ARRAY, layer_experts, GGUF_TYPE_UINT32)),
        ("ergo.expert_used_count", GGUFValue(GGUF_TYPE_UINT32, 2)),
        ("ergo.expert_weights_scale", GGUFValue(GGUF_TYPE_FLOAT32, 2.828427)),
        ("ergo.attention.head_count", GGUFValue(GGUF_TYPE_UINT32, n_head)),
        ("ergo.attention.head_count_kv", GGUFValue(GGUF_TYPE_UINT32, n_head_kv)),
        ("ergo.attention.key_length", GGUFValue(GGUF_TYPE_UINT32, head_dim)),
        ("ergo.attention.value_length", GGUFValue(GGUF_TYPE_UINT32, head_dim)),
        ("ergo.attention.layer_norm_rms_epsilon", GGUFValue(GGUF_TYPE_FLOAT32, 1e-12)),
        ("ergo.attention.sliding_window", GGUFValue(GGUF_TYPE_UINT32, 512)),
        ("ergo.rope.freq_base", GGUFValue(GGUF_TYPE_FLOAT32, 10000.0)),
        ("tokenizer.ggml.model", GGUFValue(GGUF_TYPE_STRING, "bpe")),
        ("tokenizer.ggml.pre", GGUFValue(GGUF_TYPE_STRING, "ergo")),
        ("tokenizer.ggml.tokens", GGUFValue(GGUF_TYPE_ARRAY, tokens, GGUF_TYPE_STRING)),
        ("tokenizer.ggml.token_type", GGUFValue(GGUF_TYPE_ARRAY, token_types, GGUF_TYPE_INT32)),
        ("tokenizer.ggml.merges", GGUFValue(GGUF_TYPE_ARRAY, ["a b"], GGUF_TYPE_STRING)),
        ("tokenizer.ggml.bos_token_id", GGUFValue(GGUF_TYPE_UINT32, 1)),
        ("tokenizer.ggml.eos_token_id", GGUFValue(GGUF_TYPE_UINT32, 2)),
        ("tokenizer.ggml.unknown_token_id", GGUFValue(GGUF_TYPE_UINT32, 0)),
    ]

    tensor_specs: list[tuple[str, list[int]]] = [
        ("token_embd.weight", [n_embd, n_vocab]),
        ("output_norm.weight", [n_embd]),
        ("output.weight", [n_embd, n_vocab]),
    ]
    for i in range(n_layers):
        tensor_specs.extend(
            [
                (f"blk.{i}.attn_norm.weight", [n_embd]),
                (f"blk.{i}.post_attn_norm.weight", [n_embd]),
                (f"blk.{i}.attn_residual.weight", [n_embd]),
                (f"blk.{i}.attn_q.weight", [n_embd, n_head * head_dim]),
                (f"blk.{i}.attn_k.weight", [n_embd, n_head_kv * head_dim]),
                (f"blk.{i}.attn_v.weight", [n_embd, n_head_kv * head_dim]),
                (f"blk.{i}.attn_output.weight", [n_head * head_dim, n_embd]),
                (f"blk.{i}.attn_q_norm.weight", [head_dim]),
                (f"blk.{i}.attn_k_norm.weight", [head_dim]),
                (f"blk.{i}.ffn_norm.weight", [n_embd]),
                (f"blk.{i}.post_ffn_norm.weight", [n_embd]),
                (f"blk.{i}.ffn_residual.weight", [n_embd]),
            ]
        )
        if i < n_dense:
            tensor_specs.extend(
                [
                    (f"blk.{i}.ffn_up.weight", [n_embd, n_ff]),
                    (f"blk.{i}.ffn_down.weight", [n_ff, n_embd]),
                ]
            )
        else:
            n_exp = layer_experts[i]
            tensor_specs.extend(
                [
                    (f"blk.{i}.ffn_gate_inp.weight", [n_embd, n_exp]),
                    (f"blk.{i}.exp_probs_b.weight", [n_exp]),
                    (f"blk.{i}.ffn_up_exps.weight", [n_embd, n_ff_exp, n_exp]),
                    (f"blk.{i}.ffn_down_exps.weight", [n_ff_exp, n_embd, n_exp]),
                    (f"blk.{i}.ffn_exp_norm.weight", [n_embd, n_exp]),
                    (f"blk.{i}.ffn_up_shexp.weight", [n_embd, n_ff_shexp]),
                    (f"blk.{i}.ffn_down_shexp.weight", [n_ff_shexp, n_embd]),
                    (f"blk.{i}.ffn_shexp_norm.weight", [n_embd]),
                ]
            )

    tensors: list[TensorInfo] = []
    payload_chunks: list[bytes] = []
    offset = 0
    for idx, (name, dims) in enumerate(tensor_specs):
        numel = math.prod(dims)
        if name.endswith(("_norm.weight", "output_norm.weight")):
            arr = np.ones(numel, dtype=np.float32)
        else:
            arr = (0.02 * np.sin(np.arange(numel, dtype=np.float32) + idx)).astype(np.float32)
        raw = arr.astype("<f4").tobytes()
        aligned_nbytes = align_up(len(raw), DEFAULT_ALIGNMENT)
        padded = raw + b"\x00" * (aligned_nbytes - len(raw))
        tensors.append(TensorInfo(name=name, dims=dims, ggml_type=0, offset=offset))
        payload_chunks.append(padded)
        offset += aligned_nbytes

    in_path.write_bytes(build_gguf_header_bytes(kv_list, tensors, DEFAULT_ALIGNMENT) + b"".join(payload_chunks))
    return offset


def test_convert_gguf_e2e_llama_cli_generation(tmp_path: Path) -> None:
    """Build a tiny valid 3-layer ds4 Ergo GGUF, convert it, and run llama-cli forward + generation."""
    llama_cli = Path("/tmp/llama-cpp-ergo/build/bin/llama-cli")
    if not llama_cli.is_file():
        pytest.skip(f"llama-cli not built at {llama_cli}")

    in_path = tmp_path / "ds4_e2e.gguf"
    out_path = tmp_path / "llamacpp_e2e.gguf"
    _build_e2e_ds4_gguf(in_path)

    stats = convert_gguf_for_llamacpp(in_path, out_path)
    assert stats.expert_count_converted is True
    assert stats.tensors_prefused == 12

    with out_path.open("rb") as f_out:
        out_kv, _, _, _ = read_gguf_header(f_out)
        out_kv_map = dict(out_kv)
        assert out_kv_map["tokenizer.ggml.model"].value == "llama"
        assert "tokenizer.ggml.pre" not in out_kv_map
        assert "tokenizer.ggml.merges" not in out_kv_map
        assert "tokenizer.ggml.scores" in out_kv_map
        assert out_kv_map["tokenizer.ggml.add_space_prefix"].value is False

    proc = subprocess.run(
        [
            str(llama_cli),
            "-m",
            str(out_path),
            "-p",
            "a",
            "-n",
            "4",
            "--no-display-prompt",
            "--single-turn",
            "-c",
            "64",
            "--simple-io",
        ],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0, f"llama-cli failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"


def test_convert_gguf_split_plan_and_only_shard_streaming(tmp_path: Path) -> None:
    """Verify --plan-shards, --only-shard, shard KV metadata, alignment, and cross-shard F32 fusion."""
    in_path = tmp_path / "ds4_compact.gguf"
    _, per_tensor_in = _build_synthetic_ds4_gguf(in_path, n_layers=3)
    out_prefix = tmp_path / "split_out" / "ergo"
    script_path = Path(__file__).resolve().parent / "convert_gguf_for_llamacpp.py"

    # 1. --plan-shards writes nothing and returns exact shard plan JSON
    plan_proc = subprocess.run(
        [
            sys.executable,
            str(script_path),
            "--input",
            str(in_path),
            "--output",
            str(out_prefix),
            "--split-max-bytes",
            "4096",
            "--plan-shards",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    plan = json.loads(plan_proc.stdout)
    n_shards = plan["total_shards"]
    assert n_shards >= 3
    assert plan["total_tensors"] == 18
    assert not out_prefix.parent.exists()

    # 2. --only-shard writes ONLY the requested shard and emits JSON summary
    for shard_idx in range(1, n_shards + 1):
        flag = "--only-shard" if shard_idx % 2 == 1 else "--shard-index"
        shard_proc = subprocess.run(
            [
                sys.executable,
                str(script_path),
                "--input",
                str(in_path),
                "--output",
                str(out_prefix),
                "--split-max-bytes",
                "4096",
                flag,
                str(shard_idx),
                "--chunk-bytes",
                "512",
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        summary = json.loads(shard_proc.stdout)
        shard_file = Path(summary["out_path"])
        assert summary["shard_idx"] == shard_idx
        assert summary["total_shards"] == n_shards
        assert summary["n_tensors"] == plan["shards"][shard_idx - 1]["n_tensors"]
        assert summary["bytes"] == plan["shards"][shard_idx - 1]["bytes"]
        assert shard_file.stat().st_size == summary["bytes"]

    # Verify all shard files exist and inspect headers/payloads
    out_by_name: dict[str, tuple[Path, TensorInfo, int]] = {}
    for shard_idx in range(1, n_shards + 1):
        shard_file = Path(plan["shards"][shard_idx - 1]["out_path"])
        with shard_file.open("rb") as f_s:
            s_kv, s_tensors, s_align, s_data_offset = read_gguf_header(f_s)
        assert s_align == DEFAULT_ALIGNMENT
        assert s_data_offset % DEFAULT_ALIGNMENT == 0
        kv_map = dict(s_kv)
        assert kv_map["split.no"].vtype == GGUF_TYPE_UINT16
        assert kv_map["split.no"].value == shard_idx - 1
        assert kv_map["split.count"].vtype == GGUF_TYPE_UINT16
        assert kv_map["split.count"].value == n_shards
        assert kv_map["split.tensors.count"].vtype == GGUF_TYPE_INT32
        assert kv_map["split.tensors.count"].value == 18
        if shard_idx == 1:
            assert "general.architecture" in kv_map
            assert "ergo.expert_count" in kv_map
        else:
            assert set(kv_map.keys()) == {"general.alignment", "split.no", "split.count", "split.tensors.count"}
            assert kv_map["general.alignment"].vtype == GGUF_TYPE_UINT32
            assert kv_map["general.alignment"].value == DEFAULT_ALIGNMENT

        assert s_tensors[0].offset == 0
        for t in s_tensors:
            assert t.offset % DEFAULT_ALIGNMENT == 0
            out_by_name[t.name] = (shard_file, t, s_data_offset)

    # Verify cross-shard F32 pre-fusion
    for bid in (0, 1):
        exp_attn_norm, exp_attn_resid = compute_residual_gate_fusion(
            per_tensor_in[f"blk.{bid}.post_attn_norm.weight"],
            per_tensor_in[f"blk.{bid}.attn_residual.weight"],
        )
        p_an, t_an, off_an = out_by_name[f"blk.{bid}.post_attention_norm.weight"]
        p_ar, t_ar, off_ar = out_by_name[f"blk.{bid}.attn_resid_scale.weight"]
        with p_an.open("rb") as f_an, p_ar.open("rb") as f_ar:
            f_an.seek(off_an + t_an.offset)
            assert f_an.read(len(exp_attn_norm)) == exp_attn_norm
            f_ar.seek(off_ar + t_ar.offset)
            assert f_ar.read(len(exp_attn_resid)) == exp_attn_resid


def test_convert_gguf_tokenizer_model_sentencepiece(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify --tokenizer-model reads SentencePiece ModelProto and populates llama.cpp vocab KVs."""
    fake_sp_pkg = types.ModuleType("sentencepiece")
    fake_pb2 = types.ModuleType("sentencepiece.sentencepiece_model_pb2")

    class _FakePiece:
        def __init__(self, piece: str, score: float, ptype: int) -> None:
            self.piece = piece
            self.score = score
            self.type = ptype

    class _FakeNormSpec:
        add_dummy_prefix = True

    class _FakeModelProto:
        def __init__(self) -> None:
            self.pieces = [
                _FakePiece("<unk>", 0.0, 2),
                _FakePiece("<s>", 0.0, 3),
                _FakePiece("▁hello", -1.5, 1),
            ]
            self.normalizer_spec = _FakeNormSpec()

        def ParseFromString(self, data: bytes) -> None:
            assert data == b"fake-spm-bytes"

    fake_pb2.ModelProto = _FakeModelProto  # type: ignore[attr-defined]
    fake_sp_pkg.sentencepiece_model_pb2 = fake_pb2  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "sentencepiece", fake_sp_pkg)
    monkeypatch.setitem(sys.modules, "sentencepiece.sentencepiece_model_pb2", fake_pb2)

    in_path = tmp_path / "ds4_compact.gguf"
    out_path = tmp_path / "llamacpp_spm.gguf"
    spm_path = tmp_path / "tokenizer.model"
    spm_path.write_bytes(b"fake-spm-bytes")
    _build_synthetic_ds4_gguf(in_path, n_layers=3)

    convert_gguf_for_llamacpp(in_path, out_path, tokenizer_model=spm_path)
    with out_path.open("rb") as f_out:
        kv_list, _, _, _ = read_gguf_header(f_out)
    kv_map = dict(kv_list)
    assert kv_map["tokenizer.ggml.model"].value == "llama"
    assert kv_map["tokenizer.ggml.tokens"].value == ["<unk>", "<s>", "▁hello"]
    assert kv_map["tokenizer.ggml.scores"].value == pytest.approx([0.0, 0.0, -1.5])
    assert kv_map["tokenizer.ggml.token_type"].value == [2, 3, 1]
    assert kv_map["tokenizer.ggml.add_space_prefix"].value is True


def test_convert_gguf_split_e2e_llama_cli_and_merge(tmp_path: Path) -> None:
    """Convert 3-layer [0, 8, 12] Ergo GGUF into 3 shards, run llama-cli directly, then merge & run again."""
    llama_cli = Path("/tmp/llama-cpp-ergo/build/bin/llama-cli")
    llama_split = Path("/tmp/llama-cpp-ergo/build/bin/llama-gguf-split")
    if not llama_cli.is_file() or not llama_split.is_file():
        pytest.skip("llama-cli or llama-gguf-split not built")

    in_path = tmp_path / "ds4_e2e.gguf"
    total_payload = _build_e2e_ds4_gguf(in_path)

    # Choose max_shard_bytes so the greedy partition produces exactly 3 shards
    # (binary-search or pick ~42% of total_payload; verify 3 shards).
    target_max_bytes = align_up(int(total_payload * 0.42), DEFAULT_ALIGNMENT)
    out_prefix = tmp_path / "ergo_split"
    stats = convert_gguf_for_llamacpp(
        in_path,
        out_prefix,
        split_max_bytes=target_max_bytes,
    )
    assert len(stats.shards) == 3, f"Expected 3 shards, got {len(stats.shards)}: {stats.shards}"

    shard1 = Path(stats.shards[0].out_path)
    assert shard1.name == "ergo_split-00001-of-00003.gguf"
    for s in stats.shards:
        assert Path(s.out_path).is_file()

    # 1. Load multi-shard split Ergo GGUF directly with llama-cli
    cli_proc = subprocess.run(
        [
            str(llama_cli),
            "-m",
            str(shard1),
            "-p",
            "a",
            "-n",
            "4",
            "--no-display-prompt",
            "--single-turn",
            "-c",
            "64",
            "--simple-io",
        ],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert cli_proc.returncode == 0, (
        f"llama-cli failed on split GGUF (rc={cli_proc.returncode}):\n"
        f"STDOUT:\n{cli_proc.stdout}\nSTDERR:\n{cli_proc.stderr}"
    )

    # 2. Merge shards using llama-gguf-split --merge and load merged GGUF with llama-cli
    merged_path = tmp_path / "ergo_merged.gguf"
    merge_proc = subprocess.run(
        [str(llama_split), "--merge", str(shard1), str(merged_path)],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert merge_proc.returncode == 0, (
        f"llama-gguf-split --merge failed (rc={merge_proc.returncode}):\n"
        f"STDOUT:\n{merge_proc.stdout}\nSTDERR:\n{merge_proc.stderr}"
    )
    assert merged_path.is_file()

    merged_cli_proc = subprocess.run(
        [
            str(llama_cli),
            "-m",
            str(merged_path),
            "-p",
            "a",
            "-n",
            "4",
            "--no-display-prompt",
            "--single-turn",
            "-c",
            "64",
            "--simple-io",
        ],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert merged_cli_proc.returncode == 0, (
        f"llama-cli failed on merged GGUF (rc={merged_cli_proc.returncode}):\n"
        f"STDOUT:\n{merged_cli_proc.stdout}\nSTDERR:\n{merged_cli_proc.stderr}"
    )
