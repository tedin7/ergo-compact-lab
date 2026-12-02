#!/usr/bin/env python3
"""FASE 0 exact byte budget & candidate matrix generator for ergo-compact-lab.

Computes exact byte counts from verified Amazon-FMR/Ergo-bf16 tensor shapes
and gguf-tools/quants.c block sizes, verifies against model.safetensors.index.json
and the antirez/ds4 baseline GGUF, and generates the candidate matrix <= 195 GB.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

# Block sizes (elements_per_block, bytes_per_block) verified against
# /tmp/ds4-runtime/gguf-tools/quants.c
QTYPE_TRAITS: dict[str, tuple[int, int]] = {
    "F32": (1, 4),
    "BF16": (1, 2),
    "Q8_0": (32, 34),
    "Q4_K": (256, 144),
    "Q2_K": (256, 84),
    "IQ2_XXS": (256, 66),
}

# Architecture constants (verified against config.json & safetensors headers)
VOCAB_SIZE = 262_144
HIDDEN_SIZE = 8_192
NUM_LAYERS = 64
NUM_DENSE_LAYERS = 1
NUM_MOE_LAYERS = 63
NUM_EDGE_LAYERS = 8      # Layers 1..4 & 60..63
NUM_CENTRAL_LAYERS = 55  # Layers 5..59
NUM_EXPERTS_FULL = 256
DENSE_INTERMEDIATE = 32_768
MOE_INTERMEDIATE = 4_096
SHARED_INTERMEDIATE = 8_192
WQKV_OUT = 10_240
HEAD_DIM = 128

GGUF_METADATA_OVERHEAD_BYTES = 50_000_000  # 50 MB GGUF header/metadata overhead
TARGET_GB = 195.0


def tensor_bytes(num_elements: int, qtype: str) -> int:
    """Return exact byte count for `num_elements` stored in `qtype`."""
    if qtype not in QTYPE_TRAITS:
        raise ValueError(f"Unsupported qtype: {qtype!r}")
    block_size, type_size = QTYPE_TRAITS[qtype]
    if num_elements % block_size != 0:
        raise ValueError(
            f"num_elements={num_elements} is not divisible by block_size={block_size} for {qtype}"
        )
    return (num_elements // block_size) * type_size


def matrix_bytes_with_1pct_bf16_outliers(nrows: int, ncols: int, qtype: str) -> int:
    """Return bytes for a 2D matrix with 1% outlier rows kept in BF16."""
    if qtype in ("F32", "BF16"):
        return tensor_bytes(nrows * ncols, qtype)
    outlier_rows = max(1, round(0.01 * nrows))
    quant_rows = nrows - outlier_rows
    return tensor_bytes(outlier_rows * ncols, "BF16") + tensor_bytes(quant_rows * ncols, qtype)


def to_gb(num_bytes: int) -> float:
    return num_bytes / 1e9


def to_gib(num_bytes: int) -> float:
    return num_bytes / (1024 ** 3)


def _layer_norms_elements() -> int:
    # k_norm[128], q_norm[128], plus 6 vectors of [8192]:
    # attention_norm, ffn_norm, post_attention_norm, post_attention_residual,
    # post_ffn_norm, post_ffn_residual
    return HEAD_DIM + HEAD_DIM + 6 * HIDDEN_SIZE


def _resolve_non_routed(non_routed_map: dict[str, str]) -> dict[str, str]:
    aliases = {
        "tok_embeddings": ("tok_embeddings", "emb", "embedding"),
        "lm_head": ("lm_head", "output", "output.weight"),
        "attention": ("attention", "attention_64", "attn"),
        "layer0_dense": ("layer0_dense", "l0_dense", "l0", "dense"),
        "shared_experts": ("shared_experts", "shared_experts_63", "shared"),
    }
    resolved: dict[str, str] = {}
    for canonical, keys in aliases.items():
        for k in keys:
            if k in non_routed_map:
                resolved[canonical] = non_routed_map[k]
                break
        if canonical not in resolved:
            raise KeyError(f"Missing non-routed component {canonical!r} in {non_routed_map}")
    return resolved


def estimate_recipe_bytes(
    non_routed_map: dict[str, str],
    edge_k: int,
    central_k: int,
    edge_down_qtype: str,
    central_down_qtype: str,
    outlier_1pct_lm_head: bool = False,
    outlier_1pct_l0_down: bool = False,
    up_qtype: str = "IQ2_XXS",
    include_gguf_overhead: bool = True,
) -> dict[str, Any]:
    """Estimate exact GGUF byte footprint for a given compression recipe.

    Non-routed components use `non_routed_map` keys:
      tok_embeddings, lm_head, attention, layer0_dense, shared_experts.
    Router (gate_kernel BF16, router_bias F32), per-expert RMSNorm (F32),
    shared expert norm (F32), and all sandwich norms / residual scales (F32)
    are ALWAYS kept in FP32/BF16.
    """
    nr = _resolve_non_routed(non_routed_map)

    # 1. Non-routed matrices
    emb_bytes = tensor_bytes(VOCAB_SIZE * HIDDEN_SIZE, nr["tok_embeddings"])
    if outlier_1pct_lm_head:
        lm_head_bytes = matrix_bytes_with_1pct_bf16_outliers(VOCAB_SIZE, HIDDEN_SIZE, nr["lm_head"])
    else:
        lm_head_bytes = tensor_bytes(VOCAB_SIZE * HIDDEN_SIZE, nr["lm_head"])

    attn_per_layer = tensor_bytes(WQKV_OUT * HIDDEN_SIZE + HIDDEN_SIZE * HIDDEN_SIZE, nr["attention"])
    attn_64_bytes = NUM_LAYERS * attn_per_layer

    l0_up_bytes = tensor_bytes(DENSE_INTERMEDIATE * HIDDEN_SIZE, nr["layer0_dense"])
    if outlier_1pct_l0_down:
        l0_down_bytes = matrix_bytes_with_1pct_bf16_outliers(
            HIDDEN_SIZE, DENSE_INTERMEDIATE, nr["layer0_dense"]
        )
    else:
        l0_down_bytes = tensor_bytes(HIDDEN_SIZE * DENSE_INTERMEDIATE, nr["layer0_dense"])
    l0_dense_bytes = l0_up_bytes + l0_down_bytes

    shared_per_layer = tensor_bytes(2 * SHARED_INTERMEDIATE * HIDDEN_SIZE, nr["shared_experts"])
    shared_63_bytes = NUM_MOE_LAYERS * shared_per_layer

    non_routed_total = emb_bytes + lm_head_bytes + attn_64_bytes + l0_dense_bytes + shared_63_bytes

    # 2. Protected FP32/BF16 tensors (invariant precision, router/expert norms scale with k)
    final_norm_bytes = tensor_bytes(HIDDEN_SIZE, "F32")
    sandwich_norms_bytes = NUM_LAYERS * tensor_bytes(_layer_norms_elements(), "F32")
    shared_exp_norm_bytes = NUM_MOE_LAYERS * tensor_bytes(HIDDEN_SIZE, "F32")

    def moe_protected_for_layers(num_layers: int, k: int) -> int:
        gate_kernel = tensor_bytes(HIDDEN_SIZE * k, "BF16")
        router_bias = tensor_bytes(k, "F32")
        expert_out_norm = tensor_bytes(k * HIDDEN_SIZE, "F32")
        return num_layers * (gate_kernel + router_bias + expert_out_norm)

    router_and_exp_norm_bytes = (
        moe_protected_for_layers(NUM_EDGE_LAYERS, edge_k)
        + moe_protected_for_layers(NUM_CENTRAL_LAYERS, central_k)
    )
    protected_fp_total = (
        final_norm_bytes + sandwich_norms_bytes + shared_exp_norm_bytes + router_and_exp_norm_bytes
    )

    # 3. Routed MoE expert projections (up_proj & down_proj)
    def moe_routed_for_layers(num_layers: int, k: int, down_qt: str) -> int:
        up_b = tensor_bytes(k * HIDDEN_SIZE * MOE_INTERMEDIATE, up_qtype)
        down_b = tensor_bytes(k * MOE_INTERMEDIATE * HIDDEN_SIZE, down_qt)
        return num_layers * (up_b + down_b)

    routed_edge_bytes = moe_routed_for_layers(NUM_EDGE_LAYERS, edge_k, edge_down_qtype)
    routed_central_bytes = moe_routed_for_layers(NUM_CENTRAL_LAYERS, central_k, central_down_qtype)
    routed_total = routed_edge_bytes + routed_central_bytes

    overhead_bytes = GGUF_METADATA_OVERHEAD_BYTES if include_gguf_overhead else 0
    total_bytes = non_routed_total + protected_fp_total + routed_total + overhead_bytes
    total_gb = to_gb(total_bytes)
    total_gib = to_gib(total_bytes)

    return {
        "total_bytes": total_bytes,
        "total_gb": round(total_gb, 4),
        "total_gib": round(total_gib, 4),
        "fits_195_gb": total_gb <= TARGET_GB,
        "fits_195_gib": total_gib <= TARGET_GB,
        "breakdown_bytes": {
            "tok_embeddings": emb_bytes,
            "lm_head": lm_head_bytes,
            "attention_64": attn_64_bytes,
            "layer0_dense": l0_dense_bytes,
            "shared_experts_63": shared_63_bytes,
            "non_routed_total": non_routed_total,
            "protected_fp_total": protected_fp_total,
            "routed_edge": routed_edge_bytes,
            "routed_central": routed_central_bytes,
            "routed_total": routed_total,
            "gguf_overhead": overhead_bytes,
        },
    }


def verify_config_and_hf_total(audit_dir: Path) -> dict[str, Any]:
    """Verify config.json constants and assert HF BF16 total matches index.json."""
    cfg = json.loads((audit_dir / "config.json").read_text())
    assert cfg["vocab_size"] == VOCAB_SIZE
    assert cfg["hidden_size"] == HIDDEN_SIZE
    assert cfg["num_hidden_layers"] == NUM_LAYERS
    assert cfg["num_dense_blocks"] == NUM_DENSE_LAYERS
    assert cfg["num_experts"] == NUM_EXPERTS_FULL
    assert cfg["moe_intermediate_size"] == MOE_INTERMEDIATE
    assert cfg["first_dense_intermediate_size"] == DENSE_INTERMEDIATE
    assert cfg["shared_intermediate_size"] == SHARED_INTERMEDIATE
    assert cfg["head_dim"] == HEAD_DIM

    index = json.loads((audit_dir / "model.safetensors.index.json").read_text())
    index_total_size = int(index["metadata"]["total_size"])

    hf_map = {
        "tok_embeddings": "F32",
        "lm_head": "BF16",
        "attention": "BF16",
        "layer0_dense": "BF16",
        "shared_experts": "BF16",
    }
    computed_hf = estimate_recipe_bytes(
        non_routed_map=hf_map,
        edge_k=NUM_EXPERTS_FULL,
        central_k=NUM_EXPERTS_FULL,
        edge_down_qtype="BF16",
        central_down_qtype="BF16",
        up_qtype="BF16",
        include_gguf_overhead=False,
    )
    computed_bytes = computed_hf["total_bytes"]
    rel_diff = abs(computed_bytes - index_total_size) / index_total_size
    assert rel_diff <= 0.0005, (
        f"HF total mismatch: computed={computed_bytes}, index={index_total_size}, rel_diff={rel_diff:.6%}"
    )

    return {
        "index_total_bytes": index_total_size,
        "computed_bytes": computed_bytes,
        "diff_bytes": computed_bytes - index_total_size,
        "rel_diff_pct": round(rel_diff * 100.0, 6),
        "total_gb": round(to_gb(computed_bytes), 4),
        "total_gib": round(to_gib(computed_bytes), 4),
    }


def compute_ds4_baseline() -> dict[str, Any]:
    """Compute antirez/ds4 baseline GGUF size and assert it matches ~368.25 GB / ~343.0 GiB."""
    baseline_map = {
        "tok_embeddings": "F32",
        "lm_head": "BF16",
        "attention": "BF16",
        "layer0_dense": "BF16",
        "shared_experts": "BF16",
    }
    res = estimate_recipe_bytes(
        non_routed_map=baseline_map,
        edge_k=NUM_EXPERTS_FULL,
        central_k=NUM_EXPERTS_FULL,
        edge_down_qtype="Q2_K",
        central_down_qtype="Q2_K",
        up_qtype="IQ2_XXS",
        include_gguf_overhead=True,
    )
    assert abs(res["total_gb"] - 368.25) < 0.5, f"Unexpected baseline GB: {res['total_gb']}"
    assert abs(res["total_gib"] - 343.0) < 0.5, f"Unexpected baseline GiB: {res['total_gib']}"
    return res


def build_component_breakdown() -> dict[str, Any]:
    """Component-level byte breakdown across native, Q8_0, and Q4_K."""
    non_routed_specs = [
        ("tok_embeddings", VOCAB_SIZE * HIDDEN_SIZE, "F32"),
        ("lm_head", VOCAB_SIZE * HIDDEN_SIZE, "BF16"),
        ("attention_64", NUM_LAYERS * (WQKV_OUT * HIDDEN_SIZE + HIDDEN_SIZE * HIDDEN_SIZE), "BF16"),
        ("layer0_dense", 2 * DENSE_INTERMEDIATE * HIDDEN_SIZE, "BF16"),
        ("shared_experts_63", NUM_MOE_LAYERS * 2 * SHARED_INTERMEDIATE * HIDDEN_SIZE, "BF16"),
    ]
    non_routed: dict[str, Any] = {}
    for name, ne, native_qt in non_routed_specs:
        entry: dict[str, Any] = {"num_elements": ne, "native_dtype": native_qt}
        for label, qt in [("native", native_qt), ("Q8_0", "Q8_0"), ("Q4_K", "Q4_K")]:
            b = tensor_bytes(ne, qt)
            entry[label] = {
                "bytes": b,
                "gb": round(to_gb(b), 4),
                "gib": round(to_gib(b), 4),
            }
        non_routed[name] = entry

    # Protected FP32/BF16 at E=256
    router_256 = NUM_MOE_LAYERS * (
        tensor_bytes(HIDDEN_SIZE * NUM_EXPERTS_FULL, "BF16")
        + tensor_bytes(NUM_EXPERTS_FULL, "F32")
    )
    expert_norm_256 = NUM_MOE_LAYERS * tensor_bytes(NUM_EXPERTS_FULL * HIDDEN_SIZE, "F32")
    shared_norm = NUM_MOE_LAYERS * tensor_bytes(HIDDEN_SIZE, "F32")
    sandwich_norms = tensor_bytes(HIDDEN_SIZE, "F32") + NUM_LAYERS * tensor_bytes(
        _layer_norms_elements(), "F32"
    )
    protected_fp = {}
    for name, b in [
        ("router_63_E256", router_256),
        ("expert_output_norm_63_E256", expert_norm_256),
        ("shared_expert_output_norm_63", shared_norm),
        ("sandwich_norms_and_residuals", sandwich_norms),
    ]:
        protected_fp[name] = {
            "bytes": b,
            "gb": round(to_gb(b), 4),
            "gib": round(to_gib(b), 4),
        }

    # Routed MoE at E=256
    routed_ne_per_expert = 2 * HIDDEN_SIZE * MOE_INTERMEDIATE
    routed_256: dict[str, Any] = {}
    for label, up_qt, down_qt in [
        ("BF16", "BF16", "BF16"),
        ("up_IQ2_XXS_down_Q2_K", "IQ2_XXS", "Q2_K"),
        ("up_IQ2_XXS_down_IQ2_XXS", "IQ2_XXS", "IQ2_XXS"),
    ]:
        per_exp = tensor_bytes(HIDDEN_SIZE * MOE_INTERMEDIATE, up_qt) + tensor_bytes(
            MOE_INTERMEDIATE * HIDDEN_SIZE, down_qt
        )
        total_b = NUM_MOE_LAYERS * NUM_EXPERTS_FULL * per_exp
        routed_256[label] = {
            "per_expert_bytes": per_exp,
            "total_bytes_E256": total_b,
            "gb_E256": round(to_gb(total_b), 4),
            "gib_E256": round(to_gib(total_b), 4),
        }

    return {
        "non_routed": non_routed,
        "protected_fp32_bf16": protected_fp,
        "routed_experts": routed_256,
        "per_expert_elements": routed_ne_per_expert,
    }


def build_candidate_matrix() -> list[dict[str, Any]]:
    """Generate structured candidate configuration matrix."""
    central_cuts = [
        (0.00, 256),
        (0.20, 205),
        (0.30, 179),
        (0.40, 154),
        (0.45, 141),
        (0.50, 128),
    ]
    edge_cuts = [
        (0.00, 256),
        (0.10, 230),
        (0.20, 205),
        (0.25, 192),
        (0.30, 179),
    ]
    non_routed_presets = {
        "Q8_0_all": {
            "tok_embeddings": "Q8_0",
            "lm_head": "Q8_0",
            "attention": "Q8_0",
            "layer0_dense": "Q8_0",
            "shared_experts": "Q8_0",
        },
        "Q4_K_all": {
            "tok_embeddings": "Q4_K",
            "lm_head": "Q4_K",
            "attention": "Q4_K",
            "layer0_dense": "Q4_K",
            "shared_experts": "Q4_K",
        },
        "hybrid_Q8_Q4": {
            "tok_embeddings": "Q8_0",
            "lm_head": "Q8_0",
            "attention": "Q4_K",
            "layer0_dense": "Q4_K",
            "shared_experts": "Q4_K",
        },
    }
    routed_presets = [
        ("all_IQ2_Q2", "Q2_K", "Q2_K"),
        ("edge_Q2_central_IQ2", "Q2_K", "IQ2_XXS"),
        ("all_IQ2_IQ2", "IQ2_XXS", "IQ2_XXS"),
    ]

    candidates: list[dict[str, Any]] = []
    for nr_name, nr_map in non_routed_presets.items():
        for routed_name, edge_down, central_down in routed_presets:
            for c_cut, c_k in central_cuts:
                for e_cut, e_k in edge_cuts:
                    est = estimate_recipe_bytes(
                        non_routed_map=nr_map,
                        edge_k=e_k,
                        central_k=c_k,
                        edge_down_qtype=edge_down,
                        central_down_qtype=central_down,
                    )
                    avg_k = (NUM_EDGE_LAYERS * e_k + NUM_CENTRAL_LAYERS * c_k) / NUM_MOE_LAYERS
                    candidates.append(
                        {
                            "non_routed_preset": nr_name,
                            "routed_preset": routed_name,
                            "edge_down_qtype": edge_down,
                            "central_down_qtype": central_down,
                            "edge_cut": e_cut,
                            "edge_k": e_k,
                            "central_cut": c_cut,
                            "central_k": c_k,
                            "avg_k": round(avg_k, 2),
                            "is_uniform": e_k == c_k and edge_down == central_down,
                            "total_bytes": est["total_bytes"],
                            "total_gb": est["total_gb"],
                            "total_gib": est["total_gib"],
                            "fits_195_gb": est["fits_195_gb"],
                            "fits_195_gib": est["fits_195_gib"],
                        }
                    )

    candidates.sort(key=lambda r: r["total_bytes"])
    return candidates


def print_summary(
    hf_info: dict[str, Any],
    baseline: dict[str, Any],
    breakdown: dict[str, Any],
    candidates: list[dict[str, Any]],
) -> None:
    print("=== FASE 0 EXACT BYTE BUDGET ===")
    print(
        f"Source HF (Ergo-bf16): {hf_info['computed_bytes']:,} B "
        f"({hf_info['total_gb']:.2f} GB / {hf_info['total_gib']:.2f} GiB) "
        f"[index diff: {hf_info['diff_bytes']} B]"
    )
    print(
        f"Baseline antirez/ds4:  {baseline['total_bytes']:,} B "
        f"({baseline['total_gb']:.2f} GB / {baseline['total_gib']:.2f} GiB)"
    )

    print("\n=== COMPONENT BREAKDOWN (Non-Routed & Protected) ===")
    print(f"{'Component':<28} {'Native':>10} {'Q8_0':>10} {'Q4_K':>10}")
    for name, vals in breakdown["non_routed"].items():
        print(
            f"{name:<28} "
            f"{vals['native']['gb']:>8.2f}GB "
            f"{vals['Q8_0']['gb']:>8.2f}GB "
            f"{vals['Q4_K']['gb']:>8.2f}GB"
        )
    for name, vals in breakdown["protected_fp32_bf16"].items():
        print(f"{name:<28} {vals['gb']:>8.2f}GB   (FP32/BF16 always)")

    fitting = [c for c in candidates if c["fits_195_gb"]]
    print(f"\n=== CANDIDATES <= 195 GB ({len(fitting)} / {len(candidates)} configs) ===")
    print(
        f"{'Non-Routed':<14} {'Routed':<20} {'EdgeK':>5} {'CentK':>5} "
        f"{'AvgK':>6} {'GB':>8} {'GiB':>8} {'<=195GiB':>8}"
    )
    for row in sorted(fitting, key=lambda r: (-r["avg_k"], r["total_gb"]))[:20]:
        print(
            f"{row['non_routed_preset']:<14} {row['routed_preset']:<20} "
            f"{row['edge_k']:>5} {row['central_k']:>5} {row['avg_k']:>6.1f} "
            f"{row['total_gb']:>8.2f} {row['total_gib']:>8.2f} "
            f"{'YES' if row['fits_195_gib'] else 'no':>8}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="FASE 0 exact byte budget generator")
    parser.add_argument(
        "--audit-dir",
        type=Path,
        default=Path("/tmp/ergo-compact-lab/audit"),
        help="Directory containing config.json and model.safetensors.index.json",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("/tmp/ergo-compact-lab/audit/phase0_budget.json"),
        help="Output JSON path",
    )
    args = parser.parse_args()

    hf_info = verify_config_and_hf_total(args.audit_dir)
    baseline = compute_ds4_baseline()
    breakdown = build_component_breakdown()
    candidates = build_candidate_matrix()

    payload = {
        "qtype_traits": {
            k: {"block_size": v[0], "type_size": v[1]} for k, v in QTYPE_TRAITS.items()
        },
        "gguf_metadata_overhead_bytes": GGUF_METADATA_OVERHEAD_BYTES,
        "target_gb": TARGET_GB,
        "source_hf": hf_info,
        "ds4_baseline": baseline,
        "component_breakdown": breakdown,
        "summary_counts": {
            "total_candidates": len(candidates),
            "fits_195_gb": sum(1 for c in candidates if c["fits_195_gb"]),
            "fits_195_gib": sum(1 for c in candidates if c["fits_195_gib"]),
        },
        "candidates": candidates,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n")
    print_summary(hf_info, baseline, breakdown, candidates)


if __name__ == "__main__":
    main()
