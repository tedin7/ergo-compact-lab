#!/usr/bin/env python3
"""Candidate H recipe generator and 6-layer Blackwell ablation validator.

Generates a deterministic, byte-verified 64-layer quantization + pruning recipe
from Candidate G's ``pass2_layer_metrics.jsonl``:

- Non-routed tensors unchanged: tok_embd/lm_head/attn/L0 = Q8_0, shared = Q4_K.
- ``up_qtype``: ``IQ2_XXS`` for all 63 MoE layers.
- ``down_qtype``: ``Q2_K`` on all sensitive layers (Candidate G SQNR < 34.0 dB,
  plus L01..L04 and L60..L63), ``IQ2_XXS`` on ultra-high-SQNR layers (>= 34.0 dB).
- Water-filling ``k_per_layer`` driven by Candidate G ``rel_l2`` within layer-band
  bounds, followed by exact GGUF byte-budget adjustment via
  ``build_compact_gguf.build_layout`` so total size matches Candidate G
  (<= 207,550,000,000 bytes / <= 193.30 GiB).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Sequence

_LAB_ROOT = Path(__file__).resolve().parent.parent
if str(_LAB_ROOT) not in sys.path:
    sys.path.insert(0, str(_LAB_ROOT))

from assembler.build_compact_gguf import (  # noqa: E402
    ALIGNMENT,
    DEFAULT_CONFIG_PATH,
    LayerSpec,
    Recipe,
    align,
    build_layout,
)

DEFAULT_METRICS_JSONL = Path(__file__).resolve().parent / "pass2_layer_metrics.jsonl"
DEFAULT_SPARE_JSON = Path(__file__).resolve().parent / "spare_allocation.json"
MAX_TOTAL_TENSOR_BYTES = 207_550_000_000  # 207.55 GB (<= 193.30 GiB)
MAX_TOTAL_TENSOR_BYTES_V2 = 207_500_000_000  # 207.50 GB (<= 193.25 GiB)


def load_pass2_layer_metrics(metrics_jsonl_path: Path | str) -> dict[int, dict[str, Any]]:
    """Load per-layer MoE metrics keyed by layer index from pass2_layer_metrics.jsonl."""
    path = Path(metrics_jsonl_path)
    by_layer: dict[int, dict[str, Any]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        row = json.loads(line)
        if row.get("stage") == "moe":
            by_layer[int(row["layer"])] = row
    if not by_layer:
        raise ValueError(f"No MoE layer rows found in {path}")
    return by_layer


def _layer_band_bounds(layer_idx: int) -> tuple[int, int]:
    """Return (k_min, k_max) bounds for Candidate H water-filling."""
    if 1 <= layer_idx <= 4 or 61 <= layer_idx <= 63:
        return 256, 256
    if layer_idx in (20, 28):
        return 224, 240
    if (15 <= layer_idx <= 30) or layer_idx == 35:
        return 176, 240
    if 5 <= layer_idx <= 14:
        return 144, 192
    if 57 <= layer_idx <= 60:
        return 128, 176
    if 45 <= layer_idx <= 56:
        return 96, 112
    # L31..L34, L36..L44
    return 96, 136


def _select_down_qtype(layer_idx: int, sqnr_db: float, sqnr_threshold: float = 34.0) -> str:
    """Protect sensitive layers (SQNR < 34.0 dB and edge L01..L04, L60..L63) with Q2_K."""
    if 1 <= layer_idx <= 4 or 60 <= layer_idx <= 63:
        return "Q2_K"
    return "Q2_K" if sqnr_db < sqnr_threshold else "IQ2_XXS"


def _layer_band_bounds_v2(layer_idx: int) -> tuple[int, int]:
    """Return (k_min, k_max) bounds for Candidate H-v2 water-filling."""
    if 1 <= layer_idx <= 4 or 61 <= layer_idx <= 63:
        return 256, 256
    if layer_idx == 20:
        return 228, 228
    if layer_idx == 28:
        return 224, 224
    if layer_idx in (10, 15, 16):
        return 216, 224
    if 5 <= layer_idx <= 16:
        return 200, 224
    if 17 <= layer_idx <= 24:
        return 204, 228
    if (25 <= layer_idx <= 30) or layer_idx == 35:
        return 184, 208
    if (31 <= layer_idx <= 34) or (36 <= layer_idx <= 43):
        return 104, 136
    if 44 <= layer_idx <= 56:
        return 96, 104
    if layer_idx == 60:
        return 128, 136
    # L57..L59
    return 112, 136


def _layer_band_id_v2(layer_idx: int) -> str:
    """Return logical band ID for Candidate H-v2 per-band weight normalization."""
    if 5 <= layer_idx <= 16:
        return "early_mid"
    if 17 <= layer_idx <= 24:
        return "mid_core"
    if (25 <= layer_idx <= 30) or layer_idx == 35:
        return "mid_tail"
    if (31 <= layer_idx <= 34) or (36 <= layer_idx <= 43):
        return "transition"
    if 44 <= layer_idx <= 56:
        return "plateau"
    if 57 <= layer_idx <= 60:
        return "pre_output"
    return "boundary"


def _select_down_qtype_v2(layer_idx: int) -> str:
    """Candidate H-v2: Q2_K only on the 7 boundary layers L01..L04 and L61..L63."""
    if 1 <= layer_idx <= 4 or 61 <= layer_idx <= 63:
        return "Q2_K"
    return "IQ2_XXS"


def _make_recipe_from_lists(
    config: dict[str, Any],
    k_per_layer: list[int],
    up_qtype: list[str],
    down_qtype: list[str],
) -> Recipe:
    num_layers = int(config["num_hidden_layers"])
    num_dense = int(config["num_dense_blocks"])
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
                num_experts=int(k_per_layer[l_idx]),
                method="reap",
                up_qtype=up_qtype[l_idx],
                down_qtype=down_qtype[l_idx],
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


def compute_recipe_bytes(config: dict[str, Any], recipe: Recipe) -> dict[str, int]:
    """Compute exact aligned GGUF tensor bytes using build_compact_gguf.build_layout."""
    plan = build_layout(config, recipe)
    resident_bytes = sum(align(t.nbytes, ALIGNMENT) for t in plan if t.role != "experts")
    routed_bytes = sum(align(t.nbytes, ALIGNMENT) for t in plan if t.role == "experts")
    return {
        "resident_bytes": resident_bytes,
        "routed_bytes": routed_bytes,
        "total_tensor_bytes": resident_bytes + routed_bytes,
    }


def _candidate_g_bytes(config: dict[str, Any], spare_json_path: Path = DEFAULT_SPARE_JSON) -> dict[str, int] | None:
    if not spare_json_path.is_file():
        return None
    spare = json.loads(spare_json_path.read_text(encoding="utf-8"))
    k_g = [int(k) for k in spare["k_per_layer"]]
    num_layers = int(config["num_hidden_layers"])
    num_dense = int(config["num_dense_blocks"])
    full_exp = int(config["num_experts"])
    up_g = ["BF16" if l < num_dense else "IQ2_XXS" for l in range(num_layers)]
    down_g = [
        "BF16" if l < num_dense else ("Q2_K" if k_g[l] >= full_exp else "IQ2_XXS")
        for l in range(num_layers)
    ]
    rec_g = _make_recipe_from_lists(config, k_g, up_g, down_g)
    return compute_recipe_bytes(config, rec_g)


def build_candidate_h_recipe(
    metrics_jsonl_path: Path | str = DEFAULT_METRICS_JSONL,
    target_routed_gib: float = 173.98,
    config_path: Path | str = DEFAULT_CONFIG_PATH,
    variant: str = "v2",
    spare_json_path: Path | str = DEFAULT_SPARE_JSON,
) -> dict[str, Any]:
    """Build deterministic, byte-verified 64-layer Candidate H recipe from Pass 2 metrics."""
    if variant not in ("v1", "v2"):
        raise ValueError(f"Unsupported Candidate H variant: {variant!r}")
    config = json.loads(Path(config_path).read_text(encoding="utf-8"))
    num_layers = int(config["num_hidden_layers"])
    num_dense = int(config["num_dense_blocks"])
    metrics = load_pass2_layer_metrics(metrics_jsonl_path)

    s_gap_list: list[float] | None = None
    spare_path = Path(spare_json_path)
    if spare_path.is_file():
        spare_data = json.loads(spare_path.read_text(encoding="utf-8"))
        if "S_gap" in spare_data and len(spare_data["S_gap"]) >= num_layers:
            s_gap_list = [float(x) for x in spare_data["S_gap"]]

    up_qtype: list[str] = []
    down_qtype: list[str] = []
    bounds: dict[int, tuple[int, int]] = {}
    rel_l2: dict[int, float] = {}
    sqnr_db: dict[int, float] = {}
    raw_weight: dict[int, float] = {}

    for l_idx in range(num_layers):
        if l_idx < num_dense:
            up_qtype.append("BF16")
            down_qtype.append("BF16")
            continue
        m = metrics[l_idx]
        sqnr_db[l_idx] = float(m["sqnr_db"])
        rel_l2[l_idx] = max(1e-6, float(m["rel_l2"]))
        up_qtype.append("IQ2_XXS")
        if variant == "v2":
            down_qtype.append(_select_down_qtype_v2(l_idx))
            bounds[l_idx] = _layer_band_bounds_v2(l_idx)
            s_gap_val = s_gap_list[l_idx] if s_gap_list is not None else 0.0
            if 5 <= l_idx <= 16:
                raw_weight[l_idx] = 0.25 * s_gap_val + rel_l2[l_idx]
            else:
                raw_weight[l_idx] = rel_l2[l_idx]
        else:
            down_qtype.append(_select_down_qtype(l_idx, sqnr_db[l_idx]))
            bounds[l_idx] = _layer_band_bounds(l_idx)
            raw_weight[l_idx] = rel_l2[l_idx]

    max_total_bytes = MAX_TOTAL_TENSOR_BYTES_V2 if variant == "v2" else MAX_TOTAL_TENSOR_BYTES

    # Target routed bytes (also capped so total tensor bytes <= max_total_bytes)
    target_routed_bytes = int(round(target_routed_gib * (1024**3)))
    cand_g = _candidate_g_bytes(config, spare_path)
    if cand_g is not None and abs(target_routed_gib - 173.98) < 1e-6:
        # Match Candidate G's exact routed byte budget (173.9795 GiB)
        target_routed_bytes = cand_g["routed_bytes"]

    if variant == "v2":
        # Per-band normalized weight in [0.25, 1.0] so every band's k_l responds to its
        # band-specific importance signal (S_gap + rel_l2 for L05..L16, rel_l2 elsewhere).
        band_weights: dict[str, list[float]] = {}
        for l_idx in range(num_dense, num_layers):
            b_id = _layer_band_id_v2(l_idx)
            band_weights.setdefault(b_id, []).append(raw_weight[l_idx])
        norm_weight: dict[int, float] = {}
        for l_idx in range(num_dense, num_layers):
            b_id = _layer_band_id_v2(l_idx)
            vals = band_weights[b_id]
            w_min, w_max = min(vals), max(vals)
            if w_max > w_min:
                norm_weight[l_idx] = 0.25 + 0.75 * (raw_weight[l_idx] - w_min) / (w_max - w_min)
            else:
                norm_weight[l_idx] = 1.0

        def eval_k(alpha: float) -> tuple[list[int], int]:
            k_list = [0] * num_layers
            for l_idx in range(num_dense, num_layers):
                lo, hi = bounds[l_idx]
                if lo == hi:
                    k_list[l_idx] = lo
                else:
                    raw = lo + alpha * (hi - lo) * norm_weight[l_idx]
                    k_list[l_idx] = max(lo, min(hi, int(round(raw))))
            rec = _make_recipe_from_lists(config, k_list, up_qtype, down_qtype)
            b = compute_recipe_bytes(config, rec)["routed_bytes"]
            return k_list, b

        lo_a, hi_a = 0.0, 4.0
        for _ in range(60):
            mid_a = 0.5 * (lo_a + hi_a)
            _, b_mid = eval_k(mid_a)
            if b_mid < target_routed_bytes:
                lo_a = mid_a
            else:
                hi_a = mid_a

        k_list, cur_routed = eval_k(0.5 * (lo_a + hi_a))
    else:
        # Water-filling k_l proportional to rel_l2 within [k_min, k_max]
        # Note: bytes per expert pair is ~18.75 MiB (Q2_K) vs ~16.50 MiB (IQ2_XXS),
        # so we binary-search scale `alpha` such that k_l = clamp(round(alpha * rel_l2_l), k_min, k_max)
        # hits target_routed_bytes.
        def eval_k(alpha: float) -> tuple[list[int], int]:
            k_list = [0] * num_layers
            for l_idx in range(num_dense, num_layers):
                lo, hi = bounds[l_idx]
                if lo == hi:
                    k_list[l_idx] = lo
                else:
                    raw = alpha * rel_l2[l_idx]
                    k_list[l_idx] = max(lo, min(hi, int(round(raw))))
            rec = _make_recipe_from_lists(config, k_list, up_qtype, down_qtype)
            b = compute_recipe_bytes(config, rec)["routed_bytes"]
            return k_list, b

        lo_a, hi_a = 0.0, 200000.0
        for _ in range(60):
            mid_a = 0.5 * (lo_a + hi_a)
            _, b_mid = eval_k(mid_a)
            if b_mid < target_routed_bytes:
                lo_a = mid_a
            else:
                hi_a = mid_a

        k_list, cur_routed = eval_k(0.5 * (lo_a + hi_a))

    # Exact byte adjustment loop via build_layout()
    # Adjust 1 expert at a time on unlocked layers prioritizing highest/lowest error-per-byte.
    unlocked = [l for l in range(num_dense, num_layers) if bounds[l][0] < bounds[l][1]]
    for _ in range(500):
        rec = _make_recipe_from_lists(config, k_list, up_qtype, down_qtype)
        cur_bytes = compute_recipe_bytes(config, rec)
        cur_routed = cur_bytes["routed_bytes"]
        cur_total = cur_bytes["total_tensor_bytes"]
        if cur_routed <= target_routed_bytes and cur_total <= max_total_bytes:
            # Try adding 1 expert if we have room for at least one more expert
            candidates_add = [
                l for l in unlocked if k_list[l] < bounds[l][1]
            ]
            # Sort by highest raw_weight / current_k (most under-provisioned sensitive layer)
            candidates_add.sort(key=lambda l: raw_weight[l] / max(1, k_list[l]), reverse=True)
            added = False
            for l in candidates_add:
                k_list[l] += 1
                new_b = compute_recipe_bytes(config, _make_recipe_from_lists(config, k_list, up_qtype, down_qtype))
                if new_b["routed_bytes"] <= target_routed_bytes and new_b["total_tensor_bytes"] <= max_total_bytes:
                    added = True
                    break
                k_list[l] -= 1
            if not added:
                break
        else:
            # Need to trim 1 expert from the least error-sensitive unlocked layer above k_min
            candidates_sub = [l for l in unlocked if k_list[l] > bounds[l][0]]
            if not candidates_sub:
                break
            candidates_sub.sort(key=lambda l: raw_weight[l] / max(1, k_list[l]))
            k_list[candidates_sub[0]] -= 1

    final_recipe = _make_recipe_from_lists(config, k_list, up_qtype, down_qtype)
    final_recipe.validate(config)
    final_bytes = compute_recipe_bytes(config, final_recipe)
    assert final_bytes["total_tensor_bytes"] <= max_total_bytes, (
        f"Exceeded max bytes: {final_bytes['total_tensor_bytes']} > {max_total_bytes}"
    )

    layer_summary = []
    for l_idx in range(num_layers):
        if l_idx < num_dense:
            layer_summary.append({
                "layer": l_idx,
                "stage": "dense",
                "k_g": 0,
                "k_h": 0,
                "up_qtype": "BF16",
                "down_qtype": "BF16",
                "cand_g_sqnr_db": None,
                "cand_g_rel_l2": None,
            })
        else:
            m = metrics[l_idx]
            layer_summary.append({
                "layer": l_idx,
                "stage": "moe",
                "k_g": int(m["k_l"]),
                "k_h": int(k_list[l_idx]),
                "up_qtype": up_qtype[l_idx],
                "down_qtype": down_qtype[l_idx],
                "cand_g_sqnr_db": round(float(m["sqnr_db"]), 3),
                "cand_g_rel_l2": round(float(m["rel_l2"]), 6),
            })

    total_b = final_bytes["total_tensor_bytes"]
    payload: dict[str, Any] = {
        "name": "candidate_h_v2" if variant == "v2" else "candidate_h",
        "variant": variant,
        "k_per_layer": k_list,
        "up_qtype": up_qtype,
        "down_qtype": down_qtype,
        "non_routed": {
            "token_embd_qtype": "Q8_0",
            "output_qtype": "Q8_0",
            "attn_qkv_qtype": "Q8_0",
            "attn_output_qtype": "Q8_0",
            "ffn_up_qtype": "Q8_0",
            "ffn_down_qtype": "Q8_0",
            "ffn_up_shexp_qtype": "Q4_K",
            "ffn_down_shexp_qtype": "Q4_K",
        },
        "bytes": {
            "resident_bytes": final_bytes["resident_bytes"],
            "routed_bytes": final_bytes["routed_bytes"],
            "total_tensor_bytes": total_b,
            "total_gb": round(total_b / 1e9, 4),
            "total_gib": round(total_b / (1024**3), 4),
            "routed_gib": round(final_bytes["routed_bytes"] / (1024**3), 4),
            "resident_gib": round(final_bytes["resident_bytes"] / (1024**3), 4),
            "candidate_g_total_tensor_bytes": cand_g["total_tensor_bytes"] if cand_g else None,
            "candidate_g_routed_bytes": cand_g["routed_bytes"] if cand_g else None,
            "delta_vs_candidate_g_bytes": (total_b - cand_g["total_tensor_bytes"]) if cand_g else None,
        },
        "summary_counts": {
            "total_experts_h": sum(k_list[num_dense:]),
            "total_experts_g": sum(int(metrics[l]["k_l"]) for l in range(num_dense, num_layers)),
            "q2_k_down_layers": sum(1 for l in range(num_dense, num_layers) if down_qtype[l] == "Q2_K"),
            "iq2_xxs_down_layers": sum(1 for l in range(num_dense, num_layers) if down_qtype[l] == "IQ2_XXS"),
        },
        "layer_summary": layer_summary,
    }
    return payload


def print_recipe_summary(recipe_payload: dict[str, Any]) -> None:
    """Print full 64-layer summary table and exact GGUF byte comparison vs Candidate G."""
    print("Layer | k_G | k_H | d_k | up_qtype | down_qtype | G_SQNR_dB | G_rel_L2")
    print("-" * 74)
    for row in recipe_payload["layer_summary"]:
        l_idx = row["layer"]
        if row["stage"] == "dense":
            print(f"L{l_idx:02d}   |   - |   - |   - | BF16     | BF16       |         - |        -")
        else:
            dk = row["k_h"] - row["k_g"]
            print(
                f"L{l_idx:02d}   | {row['k_g']:3d} | {row['k_h']:3d} | {dk:+3d} | "
                f"{row['up_qtype']:8s} | {row['down_qtype']:10s} | "
                f"{row['cand_g_sqnr_db']:9.3f} | {row['cand_g_rel_l2']:8.6f}"
            )
    b = recipe_payload["bytes"]
    sc = recipe_payload["summary_counts"]
    print("-" * 74)
    print(
        f"Total experts: H={sc['total_experts_h']} vs G={sc['total_experts_g']} | "
        f"down Q2_K layers={sc['q2_k_down_layers']}, IQ2_XXS layers={sc['iq2_xxs_down_layers']}"
    )
    print(
        f"Candidate H bytes: resident={b['resident_bytes']:,} ({b['resident_gib']:.4f} GiB) + "
        f"routed={b['routed_bytes']:,} ({b['routed_gib']:.4f} GiB) = "
        f"{b['total_tensor_bytes']:,} bytes ({b['total_gb']:.4f} GB / {b['total_gib']:.4f} GiB)"
    )
    if b["candidate_g_total_tensor_bytes"] is not None:
        cg = b["candidate_g_total_tensor_bytes"]
        print(
            f"Candidate G bytes: {cg:,} ({cg / 1e9:.4f} GB / {cg / 1024**3:.4f} GiB) | "
            f"delta={b['delta_vs_candidate_g_bytes']:+,} bytes"
        )


def _run_validate_ablation(
    recipe_payload: dict[str, Any],
    layers: list[int],
    config_path: Path,
    tokenizer_json: str | None,
    device: str,
    n_threads: int,
    mode: str = "real",
    ablation_out: Path | None = Path("/tmp/candh_ablation_report.json"),
) -> list[dict[str, Any]]:
    """Run 6-layer Blackwell GPU ablation comparing Candidate G vs Candidate H."""
    import gc
    import numpy as np
    import torch
    from assembler.phase4_gpu_assembler import (
        RemoteErgoShardProvider,
        SyntheticShardProvider,
        _get_pack_tensor,
        _remap_fallback_token_batches,
        attention_forward,
        compute_damped_imatrix,
        compute_metrics,
        compute_reap_scores,
        compute_token_rarity_weights,
        ergo_mix,
        orient_linear_torch,
        orient_moe_expert_torch,
        orient_shared_proj_torch,
        relu2,
        rms_norm,
        sigmoid_topk_route,
    )
    from qa.calibration_data import build_phase4_token_batches
    from qa.calibration_h_data import build_candidate_h_token_batches

    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    dev = torch.device(device)
    pack_tensor = _get_pack_tensor()
    provider: Any = (
        RemoteErgoShardProvider(num_layers=int(cfg["num_hidden_layers"]))
        if mode == "real"
        else SyntheticShardProvider(cfg)
    )

    dim = int(cfg["hidden_size"])
    head = int(cfg["head_dim"])
    nq = int(cfg["num_attention_heads"])
    nkv = int(cfg["num_key_value_heads"])
    dense_mid = int(cfg["first_dense_intermediate_size"])
    mid = int(cfg["moe_intermediate_size"])
    shared = int(cfg["shared_intermediate_size"])
    full_exp = int(cfg["num_experts"])
    top_k = int(cfg["num_experts_per_tok"])
    scaling_factor = float(cfg["moe_routed_scaling_factor"])
    eps = float(cfg["rms_norm_eps"])
    vocab_size = int(cfg["vocab_size"])
    num_dense = int(cfg["num_dense_blocks"])

    # Build 4k default calibration + 16k Candidate H calibration, and shared 2048-token holdout
    batches_g = _remap_fallback_token_batches(
        build_phase4_token_batches(
            tokenizer_json_path=tokenizer_json,
            cal_tokens=4096,
            holdout_tokens=1024,
            seq_len=128,
        ),
        vocab_size=vocab_size,
        tokenizer_json_path=tokenizer_json,
    )
    batches_h = _remap_fallback_token_batches(
        build_candidate_h_token_batches(
            tokenizer_json_path=tokenizer_json,
            cal_tokens=16384,
            hold_tokens=2048,
            seq_len=128,
        ),
        vocab_size=vocab_size,
        tokenizer_json_path=tokenizer_json,
    )

    cal_g = torch.from_numpy(batches_g["calibration"]).long()
    cal_h = torch.from_numpy(batches_h["calibration"]).long()
    hold_ids = torch.from_numpy(batches_h["holdout"]).long()
    r_g = compute_token_rarity_weights(cal_g, batches_g["token_freq"], device=dev)
    r_h = compute_token_rarity_weights(cal_h, batches_h["token_freq"], device=dev)

    # Embed on CPU
    emb_shard = provider.shard_for_stage(-1)
    tok_emb = emb_shard.fetch_tensor("tok_embeddings.weight", n_threads=n_threads).to(dtype=torch.float32)
    h_g = tok_emb[cal_g].cpu()
    h_h = tok_emb[cal_h].cpu()
    h_hold = tok_emb[hold_ids].cpu()
    del tok_emb

    target_layers = sorted(set(layers))
    target_set = set(target_layers)
    max_layer = max(target_layers)
    k_h_list = recipe_payload["k_per_layer"]
    up_h_list = recipe_payload["up_qtype"]
    down_h_list = recipe_payload["down_qtype"]
    k_g_map = {row["layer"]: row["k_g"] for row in recipe_payload["layer_summary"]}

    def _run_attention_chunked(
        x_cpu: torch.Tensor,
        attn_norm: torch.Tensor,
        wqkv: torch.Tensor,
        wo: torch.Tensor,
        qn: torch.Tensor,
        kn: torch.Tensor,
        post_attn_norm: torch.Tensor,
        attn_res: torch.Tensor,
        l_idx: int,
        chunk_seqs: int = 32,
    ) -> torch.Tensor:
        outs: list[torch.Tensor] = []
        for start in range(0, x_cpu.shape[0], chunk_seqs):
            xb = x_cpu[start : start + chunk_seqs].to(device=dev, dtype=torch.float32)
            yb = attention_forward(xb, attn_norm, wqkv, wo, qn, kn, post_attn_norm, attn_res, cfg, l_idx)
            outs.append(yb.cpu())
            del xb, yb
        return torch.cat(outs, dim=0)

    results: list[dict[str, Any]] = []
    for l_idx in range(0, max_layer + 1):
        shard = provider.shard_for_stage(l_idx)
        p = f"layers.{l_idx}."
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

        ha_g = _run_attention_chunked(h_g, attn_norm, wqkv, wo, qn, kn, post_attn_norm, attn_res, l_idx)
        ha_h = _run_attention_chunked(h_h, attn_norm, wqkv, wo, qn, kn, post_attn_norm, attn_res, l_idx)
        ha_hold = _run_attention_chunked(h_hold, attn_norm, wqkv, wo, qn, kn, post_attn_norm, attn_res, l_idx)
        del wqkv, wo, qn, kn, attn_norm, post_attn_norm, attn_res

        if l_idx < num_dense:
            f_up = orient_linear_torch(
                shard.fetch_tensor(p + "feed_forward.up.weight", n_threads=n_threads), dim, dense_mid
            ).to(device=dev, dtype=torch.float32)
            f_dn = orient_linear_torch(
                shard.fetch_tensor(p + "feed_forward.down.weight", n_threads=n_threads), dense_mid, dim
            ).to(device=dev, dtype=torch.float32)

            def _run_dense_ffn(ha_cpu: torch.Tensor) -> torch.Tensor:
                outs: list[torch.Tensor] = []
                for start in range(0, ha_cpu.shape[0], 32):
                    ha_b = ha_cpu[start : start + 32].to(device=dev, dtype=torch.float32)
                    bsz_b, slen_b, _ = ha_b.shape
                    x_b = rms_norm(ha_b.view(-1, dim), ffn_norm, eps=eps)
                    ffn_b = relu2(x_b @ f_up.T) @ f_dn.T
                    y_b = ergo_mix(ffn_b.view(bsz_b, slen_b, dim), post_ffn_norm, ha_b, ffn_res, eps=eps)
                    outs.append(y_b.cpu())
                    del ha_b, x_b, ffn_b, y_b
                return torch.cat(outs, dim=0)

            h_g = _run_dense_ffn(ha_g)
            h_h = _run_dense_ffn(ha_h)
            h_hold = _run_dense_ffn(ha_hold)
            del f_up, f_dn, ha_g, ha_h, ha_hold, ffn_norm, post_ffn_norm, ffn_res
            gc.collect()
            if dev.type == "cuda":
                torch.cuda.empty_cache()
            continue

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
        sh_dn = orient_shared_proj_torch(
            shard.fetch_tensor(p + "feed_forward.shared_down_proj", n_threads=n_threads),
            shared,
            dim,
            transpose_square=getattr(provider, "real_ergo_orientation", True),
        ).to(device=dev, dtype=torch.float32)

        x_g = rms_norm(ha_g.view(-1, dim).to(dev), ffn_norm, eps=eps)
        x_h = rms_norm(ha_h.view(-1, dim).to(dev), ffn_norm, eps=eps)
        x_hold = rms_norm(ha_hold.view(-1, dim).to(dev), ffn_norm, eps=eps)
        x_all = torch.cat([x_g, x_h, x_hold], dim=0)
        n_g = x_g.shape[0]
        n_h = x_h.shape[0]
        n_gh = n_g + n_h

        ti_all, tw_all, _ = sigmoid_topk_route(
            x_all, gate_k, r_bias, top_k=top_k, scaling_factor=scaling_factor
        )
        idx_np = ti_all.cpu().numpy()
        w_np = tw_all.cpu().numpy()
        by_e_t: list[list[int]] = [[] for _ in range(full_exp)]
        by_e_w: list[list[float]] = [[] for _ in range(full_exp)]
        for t in range(x_all.shape[0]):
            for j in range(top_k):
                ee = int(idx_np[t, j])
                by_e_t[ee].append(t)
                by_e_w[ee].append(float(w_np[t, j]))

        is_target = l_idx in target_set
        exps_to_fetch = list(range(full_exp)) if is_target else [e for e in range(full_exp) if by_e_t[e]]
        up_raw, down_raw = shard.fetch_expert_slices(
            p + "feed_forward.up_proj",
            p + "feed_forward.down_proj",
            exps_to_fetch,
            n_threads=n_threads,
        )
        up_all = {e: orient_moe_expert_torch(t, dim, mid) for e, t in up_raw.items()}
        down_all = {e: orient_moe_expert_torch(t, mid, dim) for e, t in down_raw.items()}
        del up_raw, down_raw

        y_ref_all = torch.zeros((x_all.shape[0], dim), dtype=torch.float32, device=dev)
        if is_target:
            vanilla_sal_g = np.zeros(full_exp, dtype=np.float64)
            rarity_sal_g = np.zeros(full_exp, dtype=np.float64)
            counts_g = np.zeros(full_exp, dtype=np.int64)
            raw_imat_up_g: dict[int, torch.Tensor] = {}
            raw_imat_down_g: dict[int, torch.Tensor] = {}
            down_imats_active_g: list[torch.Tensor] = []

            vanilla_sal_h = np.zeros(full_exp, dtype=np.float64)
            rarity_sal_h = np.zeros(full_exp, dtype=np.float64)
            counts_h = np.zeros(full_exp, dtype=np.int64)
            raw_imat_up_h: dict[int, torch.Tensor] = {}
            raw_imat_down_h: dict[int, torch.Tensor] = {}
            down_imats_active_h: list[torch.Tensor] = []

        for e in exps_to_fetch:
            t_list = by_e_t[e]
            if not t_list:
                continue
            t_arr = torch.tensor(t_list, dtype=torch.long, device=dev)
            w_arr = torch.tensor(by_e_w[e], dtype=torch.float32, device=dev)
            up_e = up_all[e].to(device=dev, dtype=torch.float32)
            down_e = down_all[e].to(device=dev, dtype=torch.float32)
            en_e = exp_norm[e].to(device=dev, dtype=torch.float32)

            x_e = x_all[t_arr]
            mid_e = relu2(x_e @ up_e.T)
            y_e = rms_norm(mid_e @ down_e.T, en_e, eps=eps)
            y_ref_all.index_add_(0, t_arr, w_arr.unsqueeze(1) * y_e)

            if is_target:
                g_mask = t_arr < n_g
                if g_mask.any():
                    tg = t_arr[g_mask]
                    wg = w_arr[g_mask]
                    yg = y_e[g_mask]
                    mg_act = mid_e[g_mask]
                    xg = x_e[g_mask]
                    counts_g[e] = int(g_mask.sum().item())
                    norms_g = torch.linalg.norm(yg, dim=-1)
                    vanilla_sal_g[e] = float((wg * norms_g).sum().item())
                    rarity_sal_g[e] = float((r_g[tg] * wg * norms_g).sum().item())
                    raw_imat_up_g[e] = (xg * xg).mean(dim=0)
                    d_im_g = (mg_act * mg_act).mean(dim=0)
                    raw_imat_down_g[e] = d_im_g
                    down_imats_active_g.append(d_im_g)

                h_mask = (t_arr >= n_g) & (t_arr < n_gh)
                if h_mask.any():
                    th = t_arr[h_mask] - n_g
                    wh = w_arr[h_mask]
                    yh = y_e[h_mask]
                    mh_act = mid_e[h_mask]
                    xh = x_e[h_mask]
                    counts_h[e] = int(h_mask.sum().item())
                    norms_h = torch.linalg.norm(yh, dim=-1)
                    vanilla_sal_h[e] = float((wh * norms_h).sum().item())
                    rarity_sal_h[e] = float((r_h[th] * wh * norms_h).sum().item())
                    raw_imat_up_h[e] = (xh * xh).mean(dim=0)
                    d_im_h = (mh_act * mh_act).mean(dim=0)
                    raw_imat_down_h[e] = d_im_h
                    down_imats_active_h.append(d_im_h)

            del up_e, down_e, x_e, mid_e, y_e, t_arr, w_arr

        if is_target:
            y_ref_hold = y_ref_all[n_gh:]
            global_imat_up_g = (x_g * x_g).mean(dim=0).clamp(min=1e-8)
            global_imat_down_g = (
                torch.stack(down_imats_active_g, dim=0).mean(dim=0).clamp(min=1e-8)
                if down_imats_active_g
                else torch.ones(mid, dtype=torch.float32, device=dev)
            )
            global_imat_up_h = (x_h * x_h).mean(dim=0).clamp(min=1e-8)
            global_imat_down_h = (
                torch.stack(down_imats_active_h, dim=0).mean(dim=0).clamp(min=1e-8)
                if down_imats_active_h
                else torch.ones(mid, dtype=torch.float32, device=dev)
            )

            def eval_variant(
                vanilla_sal: np.ndarray,
                rarity_sal: np.ndarray,
                counts: np.ndarray,
                raw_imat_up: dict[int, torch.Tensor],
                raw_imat_down: dict[int, torch.Tensor],
                global_imat_up: torch.Tensor,
                global_imat_down: torch.Tensor,
                k_keep: int,
                up_qt: str,
                dn_qt: str,
            ) -> dict[str, Any]:
                active_cal = int((counts > 0).sum())
                reap_scores = compute_reap_scores(vanilla_sal, rarity_sal, counts, use_rarity=True)
                kept = np.argsort(-reap_scores, kind="stable")[:k_keep].tolist()
                mask = torch.zeros(full_exp, dtype=torch.bool, device=dev)
                mask[torch.tensor(kept, dtype=torch.long, device=dev)] = True
                ti_p, tw_p, _ = sigmoid_topk_route(
                    x_hold, gate_k, r_bias, top_k=top_k, scaling_factor=scaling_factor, allowed_mask=mask
                )
                ti_p_np = ti_p.cpu().numpy()
                tw_p_np = tw_p.cpu().numpy()
                hold_t: dict[int, list[int]] = {e: [] for e in kept}
                hold_w: dict[int, list[float]] = {e: [] for e in kept}
                for t in range(x_hold.shape[0]):
                    for j in range(top_k):
                        ee = int(ti_p_np[t, j])
                        if ee in hold_t:
                            hold_t[ee].append(t)
                            hold_w[ee].append(float(tw_p_np[t, j]))

                y_comp_hold = torch.zeros((x_hold.shape[0], dim), dtype=torch.float32, device=dev)
                for e in kept:
                    if not hold_t[e]:
                        continue
                    cnt = int(counts[e])
                    im_u = compute_damped_imatrix(raw_imat_up.get(e, global_imat_up), global_imat_up, cnt)
                    im_d = compute_damped_imatrix(raw_imat_down.get(e, global_imat_down), global_imat_down, cnt)
                    _, uq = pack_tensor(up_all[e].to(dev), up_qt, imatrix=im_u, return_dequant=True)
                    _, dq = pack_tensor(down_all[e].to(dev), dn_qt, imatrix=im_d, return_dequant=True)
                    assert uq is not None and dq is not None
                    t_arr = torch.tensor(hold_t[e], dtype=torch.long, device=dev)
                    w_arr = torch.tensor(hold_w[e], dtype=torch.float32, device=dev)
                    y_e = rms_norm(relu2(x_hold[t_arr] @ uq.T) @ dq.T, exp_norm[e], eps=eps)
                    y_comp_hold.index_add_(0, t_arr, w_arr.unsqueeze(1) * y_e)
                    del uq, dq, t_arr, w_arr, y_e

                m_hold = compute_metrics(y_ref_hold, y_comp_hold)
                return {
                    "active_cal": active_cal,
                    "cos_hold": m_hold["cos"],
                    "rel_l2": m_hold["rel_l2"],
                    "sqnr_db": m_hold["sqnr_db"],
                }

            k_g = max(top_k, min(full_exp, int(k_g_map.get(l_idx, full_exp))))
            dn_qt_g = "Q2_K" if k_g >= full_exp else "IQ2_XXS"
            mg = eval_variant(
                vanilla_sal_g,
                rarity_sal_g,
                counts_g,
                raw_imat_up_g,
                raw_imat_down_g,
                global_imat_up_g,
                global_imat_down_g,
                k_g,
                "IQ2_XXS",
                dn_qt_g,
            )
            k_h = max(top_k, min(full_exp, int(k_h_list[l_idx])))
            mh = eval_variant(
                vanilla_sal_h,
                rarity_sal_h,
                counts_h,
                raw_imat_up_h,
                raw_imat_down_h,
                global_imat_up_h,
                global_imat_down_h,
                k_h,
                up_h_list[l_idx],
                down_h_list[l_idx],
            )
            delta_sqnr = round(mh["sqnr_db"] - mg["sqnr_db"], 3)
            row = {
                "layer": l_idx,
                "cand_g": {"k": k_g, "up_qtype": "IQ2_XXS", "down_qtype": dn_qt_g, **mg},
                "cand_h": {"k": k_h, "up_qtype": up_h_list[l_idx], "down_qtype": down_h_list[l_idx], **mh},
                "delta_sqnr_db": delta_sqnr,
            }
            results.append(row)
            print(
                f"[L{l_idx:02d}] "
                f"G(k={k_g}, {dn_qt_g}, active={mg['active_cal']}/{full_exp}, "
                f"cos_hold={mg['cos_hold']:.6f}, rel_l2={mg['rel_l2']:.6f}, sqnr_db={mg['sqnr_db']:.3f}) vs "
                f"H(k={k_h}, {down_h_list[l_idx]}, active={mh['active_cal']}/{full_exp}, "
                f"cos_hold={mh['cos_hold']:.6f}, rel_l2={mh['rel_l2']:.6f}, sqnr_db={mh['sqnr_db']:.3f}) | "
                f"delta_sqnr_db={delta_sqnr:+.3f}",
                flush=True,
            )

        if l_idx < max_layer:
            def _finish_moe_hidden(y_moe_slice: torch.Tensor, x_slice: torch.Tensor, ha_cpu: torch.Tensor) -> torch.Tensor:
                y_sh = rms_norm(relu2(x_slice @ sh_up.T) @ sh_dn.T, sh_norm, eps=eps)
                ha_dev = ha_cpu.to(device=dev, dtype=torch.float32)
                h_next = ergo_mix((y_moe_slice + y_sh).view_as(ha_dev), post_ffn_norm, ha_dev, ffn_res, eps=eps)
                out_cpu = h_next.cpu()
                del y_sh, ha_dev, h_next
                return out_cpu

            h_g = _finish_moe_hidden(y_ref_all[:n_g], x_g, ha_g)
            h_h = _finish_moe_hidden(y_ref_all[n_g:n_gh], x_h, ha_h)
            h_hold = _finish_moe_hidden(y_ref_all[n_gh:], x_hold, ha_hold)

        del (
            gate_k, r_bias, exp_norm, sh_norm, sh_up, sh_dn,
            ffn_norm, post_ffn_norm, ffn_res,
            ha_g, ha_h, ha_hold, x_g, x_h, x_hold, x_all,
            ti_all, tw_all, y_ref_all, up_all, down_all,
        )
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    if ablation_out is not None:
        ablation_out.parent.mkdir(parents=True, exist_ok=True)
        report = {
            "mode": mode,
            "layers": target_layers,
            "cal_g_tokens": int(cal_g.numel()),
            "cal_h_tokens": int(cal_h.numel()),
            "hold_tokens": int(hold_ids.numel()),
            "results": results,
        }
        ablation_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote Candidate H ablation report to {ablation_out}", flush=True)

    return results


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Candidate H recipe generator and Blackwell ablation validator")
    parser.add_argument("--metrics-jsonl", type=Path, default=DEFAULT_METRICS_JSONL)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--variant", choices=["v1", "v2"], default="v2", help="Candidate H recipe variant")
    parser.add_argument("--target-routed-gib", type=float, default=173.98)
    parser.add_argument("--write-recipe", type=Path, default=None, help="Write Candidate H recipe JSON to PATH")
    parser.add_argument("--validate-layers", type=str, default="10,20,28,45,60,63")
    parser.add_argument("--validate-ablation", action="store_true", help="Run GPU ablation on --validate-layers")
    parser.add_argument("--mode", default="real", choices=["real", "synthetic"])
    parser.add_argument("--ablation-out", type=Path, default=Path("/tmp/candh_ablation_report.json"))
    parser.add_argument("--tokenizer-json", type=str, default=None)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--threads", type=int, default=32)
    args = parser.parse_args(argv)

    recipe_payload = build_candidate_h_recipe(
        metrics_jsonl_path=args.metrics_jsonl,
        target_routed_gib=args.target_routed_gib,
        config_path=args.config,
        variant=args.variant,
    )

    if args.write_recipe is not None:
        args.write_recipe.parent.mkdir(parents=True, exist_ok=True)
        args.write_recipe.write_text(json.dumps(recipe_payload, indent=2) + "\n", encoding="utf-8")
        print_recipe_summary(recipe_payload)
        print(f"Wrote Candidate H recipe to {args.write_recipe}")

    if args.validate_ablation:
        layers = [int(x.strip()) for x in args.validate_layers.split(",") if x.strip()]
        _run_validate_ablation(
            recipe_payload,
            layers=layers,
            config_path=args.config,
            tokenizer_json=args.tokenizer_json,
            device=args.device,
            n_threads=args.threads,
            mode=args.mode,
            ablation_out=args.ablation_out,
        )

    if args.write_recipe is None and not args.validate_ablation:
        print_recipe_summary(recipe_payload)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
