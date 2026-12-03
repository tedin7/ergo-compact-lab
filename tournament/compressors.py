"""Ergo forward primitives, ReLU^2 sparsity metrics, and Axis-2 MoE compressors.

Implements:
- Dynamic [out, in] vs [in, out] orientation handling
- Exact Ergo Dense & MoE forward primitives (sigmoid_topk, ReLU^2, expert_output_norm, shared expert)
- Intra-expert ReLU^2 activation sparsity measurement (elementwise + 32-neuron block sparsity)
- CANDIDATO 1: REAP (Router-weighted Expert Activation Pruning)
- CANDIDATO 2: REAM (Sequential Router-logit + Output Similarity Merging)
- CANDIDATO 3: SLBF (Shared Low-rank Basis Factorization with ReLU^2 bilinear gauge fixing)
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

try:
    import torch  # type: ignore
except ImportError:
    torch = None  # type: ignore


def _is_torch(x: Any) -> bool:
    return torch is not None and isinstance(x, torch.Tensor)


# ---------------------------------------------------------------------------
# Dynamic shape orientation helpers
# ---------------------------------------------------------------------------


def orient_linear(w: Any, in_features: int, out_features: int) -> Any:
    """Return 2D weight in [out_features, in_features] layout."""
    if w.ndim != 2:
        raise ValueError(f"Expected 2D linear weight, got {tuple(w.shape)}")
    if tuple(w.shape) == (out_features, in_features):
        return w
    if tuple(w.shape) == (in_features, out_features):
        return w.T
    raise ValueError(
        f"Cannot orient weight of shape {tuple(w.shape)} to ({out_features}, {in_features})"
    )


def orient_moe_experts(
    w: Any, num_experts: int, in_features: int, out_features: int
) -> Any:
    """Return 3D expert weight in [num_experts, out_features, in_features] layout."""
    if w.ndim != 3 or w.shape[0] != num_experts:
        raise ValueError(f"Expected ({num_experts}, *, *) expert weight, got {tuple(w.shape)}")
    if tuple(w.shape[1:]) == (out_features, in_features):
        return w
    if tuple(w.shape[1:]) == (in_features, out_features):
        return w.transpose(-1, -2) if _is_torch(w) else np.swapaxes(w, 1, 2)
    raise ValueError(
        f"Cannot orient expert weight {tuple(w.shape)} to ({num_experts}, {out_features}, {in_features})"
    )


def orient_gate_kernel(w: Any, num_experts: int, hidden_size: int) -> Any:
    """Return gate_kernel in [num_experts, hidden_size] layout."""
    return orient_linear(w, in_features=hidden_size, out_features=num_experts)


# ---------------------------------------------------------------------------
# Exact Ergo forward primitives
# ---------------------------------------------------------------------------


def rms_norm(x: Any, weight: Any, eps: float = 1e-12) -> Any:
    if _is_torch(x):
        xf = x.to(torch.float32)
        wf = weight.to(device=x.device, dtype=torch.float32)
        inv_rms = torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps)
        return (xf * inv_rms * wf).to(x.dtype)
    xf = np.asarray(x, dtype=np.float32)
    wf = np.asarray(weight, dtype=np.float32)
    inv_rms = 1.0 / np.sqrt(np.mean(xf * xf, axis=-1, keepdims=True) + eps)
    return xf * inv_rms * wf


def relu2(x: Any) -> Any:
    if _is_torch(x):
        r = torch.relu(x)
        return r * r
    r = np.maximum(x, 0.0)
    return r * r


def cosine_similarity(a: Any, b: Any, eps: float = 1e-12) -> float:
    if _is_torch(a):
        af = a.reshape(-1).to(torch.float64)
        bf = b.reshape(-1).to(torch.float64)
        denom = af.norm() * bf.norm()
        if float(denom) < eps:
            return 1.0 if float((af - bf).norm()) < eps else 0.0
        return float((af @ bf) / denom)
    af = np.asarray(a, dtype=np.float64).ravel()
    bf = np.asarray(b, dtype=np.float64).ravel()
    denom = float(np.linalg.norm(af) * np.linalg.norm(bf))
    if denom < eps:
        return 1.0 if float(np.linalg.norm(af - bf)) < eps else 0.0
    return float(np.dot(af, bf) / denom)


def dense_ffn_forward(
    x: Any,
    up_w: Any,
    down_w: Any,
    return_hidden: bool = False,
) -> Any:
    """Layer 0 dense ReLU^2 FFN forward, handling [out, in] vs [in, out] dynamically."""
    hidden_size = x.shape[-1]
    # Infer intermediate_size from up_w
    if up_w.shape[0] == hidden_size and up_w.shape[1] != hidden_size:
        mid = up_w.shape[1]
    elif up_w.shape[1] == hidden_size and up_w.shape[0] != hidden_size:
        mid = up_w.shape[0]
    else:
        mid = up_w.shape[0]
    up = orient_linear(up_w, in_features=hidden_size, out_features=mid)
    down = orient_linear(down_w, in_features=mid, out_features=hidden_size)
    if _is_torch(x):
        h = relu2(x.to(torch.float32) @ up.to(device=x.device, dtype=torch.float32).T)
        out = (h @ down.to(device=x.device, dtype=torch.float32).T).to(x.dtype)
    else:
        xf = np.asarray(x, dtype=np.float32)
        h = relu2(xf @ np.asarray(up, dtype=np.float32).T)
        out = h @ np.asarray(down, dtype=np.float32).T
    return (out, h) if return_hidden else out


def sigmoid_topk_route(
    x: Any,
    gate_kernel: Any,
    router_bias: Any,
    top_k: int = 8,
    scaling_factor: float = 2.8284271247461903,
) -> Tuple[Any, Any, Any]:
    """DeepSeek/Ergo sigmoid_topk routing with router_bias."""
    hidden_size = x.shape[-1]
    num_experts = router_bias.shape[0]
    gate = orient_gate_kernel(gate_kernel, num_experts=num_experts, hidden_size=hidden_size)
    k = min(top_k, num_experts)

    if _is_torch(x):
        xf = x.to(torch.float32)
        logits = xf @ gate.to(device=x.device, dtype=torch.float32).T
        probs = torch.sigmoid(logits)
        scores = probs + router_bias.to(device=x.device, dtype=torch.float32)
        _, topk_idx = torch.topk(scores, k=k, dim=-1, largest=True, sorted=True)
        topk_w = torch.gather(probs, dim=-1, index=topk_idx)
        topk_w = topk_w / topk_w.sum(dim=-1, keepdim=True).clamp_min(1e-20)
        topk_w = topk_w * scaling_factor
        return topk_idx, topk_w, logits

    xf = np.asarray(x, dtype=np.float32)
    gf = np.asarray(gate, dtype=np.float32)
    bf = np.asarray(router_bias, dtype=np.float32)
    logits = xf @ gf.T
    probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -40.0, 40.0)))
    scores = probs + bf[None, :]
    # Deterministic argsort descending for top-k
    topk_idx = np.argsort(-scores, axis=-1, kind="stable")[:, :k]
    topk_w = np.take_along_axis(probs, topk_idx, axis=-1)
    topk_w = topk_w / np.maximum(np.sum(topk_w, axis=-1, keepdims=True), 1e-20)
    topk_w = topk_w * np.float32(scaling_factor)
    return topk_idx, topk_w, logits


def _quantize_expert_slice(
    w_e: Any,
    qtype: Optional[str],
    outlier_frac: float,
    imatrix: Optional[Any],
) -> Any:
    if qtype is None:
        return w_e
    from .quant_sim import quantize_dequantize, quantize_with_outlier_split

    if outlier_frac > 0.0:
        return quantize_with_outlier_split(w_e, qtype, outlier_frac=outlier_frac, imatrix=imatrix).weight
    return quantize_dequantize(w_e, qtype, imatrix=imatrix)


def moe_ffn_forward(
    x: Any,
    up_proj: Any,
    down_proj: Any,
    gate_kernel: Any,
    router_bias: Any,
    expert_output_norm: Any,
    shared_up_proj: Optional[Any] = None,
    shared_down_proj: Optional[Any] = None,
    shared_expert_output_norm: Optional[Any] = None,
    top_k: int = 8,
    scaling_factor: float = 2.8284271247461903,
    rms_norm_eps: float = 1e-12,
    collect_stats: bool = False,
    up_qtype: Optional[str] = None,
    down_qtype: Optional[str] = None,
    up_outlier_frac: float = 0.0,
    down_outlier_frac: float = 0.0,
    imp_up: Optional[Any] = None,
    imp_down: Optional[Any] = None,
    expert_indices: Optional[Any] = None,
) -> Any:
    """Memory-efficient exact Ergo MoE FFN forward pass (streams active experts to compute device)."""
    num_tokens, hidden_size = x.shape
    total_experts = up_proj.shape[0]
    num_routed = len(expert_indices) if expert_indices is not None else router_bias.shape[0]
    # Infer mid size from up_proj
    if up_proj.shape[1] == hidden_size and up_proj.shape[2] != hidden_size:
        mid = up_proj.shape[2]
    elif up_proj.shape[2] == hidden_size and up_proj.shape[1] != hidden_size:
        mid = up_proj.shape[1]
    else:
        mid = up_proj.shape[1]

    up = orient_moe_experts(up_proj, total_experts, in_features=hidden_size, out_features=mid)
    down = orient_moe_experts(down_proj, total_experts, in_features=mid, out_features=hidden_size)
    topk_idx, topk_w, logits = sigmoid_topk_route(
        x, gate_kernel, router_bias, top_k=top_k, scaling_factor=scaling_factor
    )

    if _is_torch(x):
        xf = x.to(torch.float32)
        out = torch.zeros_like(xf)
        saliency = torch.zeros(num_routed, dtype=torch.float32, device=x.device) if collect_stats else None
        hidden_chunks: List[Any] = []
        exp_norm = expert_output_norm.to(device=x.device, dtype=torch.float32)
        idx_map = (
            [int(i) for i in (expert_indices.tolist() if isinstance(expert_indices, torch.Tensor) else expert_indices)]
            if expert_indices is not None
            else None
        )

        active_experts = torch.unique(topk_idx).tolist()
        for e in active_experts:
            mask = topk_idx == e
            tok_pos, slot_pos = torch.nonzero(mask, as_tuple=True)
            xe = xf[tok_pos]
            src_e = idx_map[e] if idx_map is not None else e
            ue = up[src_e].to(device=x.device, dtype=torch.float32)
            if up_qtype is not None:
                ue = _quantize_expert_slice(ue, up_qtype, up_outlier_frac, imp_up)
            h = relu2(xe @ ue.T)
            del ue
            de = down[src_e].to(device=x.device, dtype=torch.float32)
            if down_qtype is not None:
                de = _quantize_expert_slice(de, down_qtype, down_outlier_frac, imp_down)
            ye = h @ de.T
            del de
            ye = rms_norm(ye, exp_norm[e], eps=rms_norm_eps)
            we = topk_w[tok_pos, slot_pos]
            out.index_add_(0, tok_pos, ye * we.unsqueeze(-1))
            if collect_stats:
                saliency[e] = (we * ye.norm(dim=-1)).sum()
                hidden_chunks.append(h)
            del h, ye

        if shared_up_proj is not None and shared_down_proj is not None:
            s_out = dense_ffn_forward(xf, shared_up_proj, shared_down_proj)
            if shared_expert_output_norm is not None:
                s_out = rms_norm(s_out, shared_expert_output_norm, eps=rms_norm_eps)
            out = out + s_out

        out = out.to(x.dtype)
        if not collect_stats:
            return out
        all_h = torch.cat(hidden_chunks, dim=0) if hidden_chunks else torch.empty((0, mid), device=x.device)
        return out, {
            "saliency": saliency,
            "logits": logits,
            "topk_idx": topk_idx,
            "topk_w": topk_w,
            "hidden_activations": all_h,
        }

    xf = np.asarray(x, dtype=np.float32)
    exp_norm = np.asarray(expert_output_norm, dtype=np.float32)
    out = np.zeros_like(xf)
    saliency = np.zeros(num_routed, dtype=np.float32) if collect_stats else None
    hidden_chunks_np: List[np.ndarray] = []
    idx_map_np = [int(i) for i in expert_indices] if expert_indices is not None else None

    for e in np.unique(topk_idx).tolist():
        tok_pos, slot_pos = np.where(topk_idx == e)
        xe = xf[tok_pos]
        src_e = idx_map_np[e] if idx_map_np is not None else e
        ue = np.asarray(up[src_e], dtype=np.float32)
        if up_qtype is not None:
            ue = _quantize_expert_slice(ue, up_qtype, up_outlier_frac, imp_up)
        h = relu2(xe @ ue.T)
        de = np.asarray(down[src_e], dtype=np.float32)
        if down_qtype is not None:
            de = _quantize_expert_slice(de, down_qtype, down_outlier_frac, imp_down)
        ye = h @ de.T
        ye = rms_norm(ye, exp_norm[e], eps=rms_norm_eps)
        we = topk_w[tok_pos, slot_pos]
        np.add.at(out, tok_pos, ye * we[:, None])
        if collect_stats:
            saliency[e] = float(np.sum(we * np.linalg.norm(ye, axis=-1)))
            hidden_chunks_np.append(h)

    if shared_up_proj is not None and shared_down_proj is not None:
        s_out = dense_ffn_forward(xf, shared_up_proj, shared_down_proj)
        if shared_expert_output_norm is not None:
            s_out = rms_norm(s_out, shared_expert_output_norm, eps=rms_norm_eps)
        out = out + s_out

    if not collect_stats:
        return out
    all_h = np.concatenate(hidden_chunks_np, axis=0) if hidden_chunks_np else np.empty((0, mid), dtype=np.float32)
    return out, {
        "saliency": saliency,
        "logits": logits,
        "topk_idx": topk_idx,
        "topk_w": topk_w,
        "hidden_activations": all_h,
    }


# ---------------------------------------------------------------------------
# Intra-expert ReLU^2 activation sparsity measurement
# ---------------------------------------------------------------------------


def measure_relu2_sparsity(activations: Any, block_size: int = 32) -> Dict[str, float]:
    """Measure elementwise and block-level ReLU^2 sparsity for CUDA zero-skipping."""
    if _is_torch(activations):
        act = activations.to(torch.float32)
        if act.numel() == 0:
            return {
                "frac_zero": 0.0,
                "frac_lt_1e4": 0.0,
                "frac_lt_1e2": 0.0,
                "block_sparsity_32": 0.0,
                "estimated_zero_skip_speedup_block32": 1.0,
                "estimated_zero_skip_speedup_elem": 1.0,
            }
        frac_zero = float((act == 0.0).float().mean().item())
        frac_lt_1e4 = float((act < 1e-4).float().mean().item())
        frac_lt_1e2 = float((act < 1e-2).float().mean().item())
        ncols = act.shape[-1]
        usable = (ncols // block_size) * block_size
        if usable > 0:
            blk = act[..., :usable].reshape(-1, block_size)
            block_sparsity = float((blk == 0.0).all(dim=-1).float().mean().item())
        else:
            block_sparsity = 0.0
    else:
        act = np.asarray(activations, dtype=np.float32)
        if act.size == 0:
            return {
                "frac_zero": 0.0,
                "frac_lt_1e4": 0.0,
                "frac_lt_1e2": 0.0,
                "block_sparsity_32": 0.0,
                "estimated_zero_skip_speedup_block32": 1.0,
                "estimated_zero_skip_speedup_elem": 1.0,
            }
        frac_zero = float(np.mean(act == 0.0))
        frac_lt_1e4 = float(np.mean(act < 1e-4))
        frac_lt_1e2 = float(np.mean(act < 1e-2))
        ncols = act.shape[-1]
        usable = (ncols // block_size) * block_size
        if usable > 0:
            blk = act[..., :usable].reshape(-1, block_size)
            block_sparsity = float(np.mean(np.all(blk == 0.0, axis=-1)))
        else:
            block_sparsity = 0.0

    return {
        "frac_zero": frac_zero,
        "frac_lt_1e4": frac_lt_1e4,
        "frac_lt_1e2": frac_lt_1e2,
        "block_sparsity_32": block_sparsity,
        "estimated_zero_skip_speedup_block32": 1.0 / max(1e-6, 1.0 - block_sparsity),
        "estimated_zero_skip_speedup_elem": 1.0 / max(1e-6, 1.0 - frac_zero),
    }


# ---------------------------------------------------------------------------
# CANDIDATO 1: REAP (Router-weighted Expert Activation Pruning)
# ---------------------------------------------------------------------------


def compute_expert_saliency(
    x_cal: Any,
    up_proj: Any,
    down_proj: Any,
    gate_kernel: Any,
    router_bias: Any,
    expert_output_norm: Any,
    top_k: int = 8,
    scaling_factor: float = 2.8284271247461903,
) -> Any:
    """Compute saliency[e] = sum_t (w_{t,e} * ||y_{t,e}||_2) on calibration tokens."""
    _, stats = moe_ffn_forward(
        x_cal,
        up_proj,
        down_proj,
        gate_kernel,
        router_bias,
        expert_output_norm,
        top_k=top_k,
        scaling_factor=scaling_factor,
        collect_stats=True,
    )
    return stats["saliency"]


def compress_reap(
    x_cal: Any,
    up_proj: Any,
    down_proj: Any,
    gate_kernel: Any,
    router_bias: Any,
    expert_output_norm: Any,
    keep_k: int,
    top_k: int = 8,
    scaling_factor: float = 2.8284271247461903,
    materialize: bool = True,
) -> Dict[str, Any]:
    """Prune experts to top `keep_k` by router-weighted output norm saliency."""
    num_experts = up_proj.shape[0]
    hidden_size = x_cal.shape[-1]
    mid = up_proj.shape[1] if up_proj.shape[2] == hidden_size else up_proj.shape[2]
    up = orient_moe_experts(up_proj, num_experts, hidden_size, mid)
    down = orient_moe_experts(down_proj, num_experts, mid, hidden_size)
    gate = orient_gate_kernel(gate_kernel, num_experts, hidden_size)

    k = min(keep_k, num_experts)
    saliency = compute_expert_saliency(
        x_cal, up, down, gate, router_bias, expert_output_norm, top_k=top_k, scaling_factor=scaling_factor
    )

    if _is_torch(x_cal):
        _, kept = torch.topk(saliency, k=k, largest=True, sorted=True)
        kept, _ = torch.sort(kept)
        kept_up = kept.to(device=up.device)
        kept_gate = kept.to(device=gate.device)
        kept_bias = kept.to(device=router_bias.device)
        kept_norm = kept.to(device=expert_output_norm.device)
        return {
            "method": "REAP",
            "kept_indices": kept,
            "up_proj": up[kept_up] if materialize else None,
            "down_proj": down[kept_up] if materialize else None,
            "gate_kernel": gate[kept_gate],
            "router_bias": router_bias[kept_bias],
            "expert_output_norm": expert_output_norm[kept_norm],
            "saliency": saliency,
        }

    kept = np.sort(np.argsort(-saliency, kind="stable")[:k])
    return {
        "method": "REAP",
        "kept_indices": kept,
        "up_proj": up[kept] if materialize else None,
        "down_proj": down[kept] if materialize else None,
        "gate_kernel": gate[kept],
        "router_bias": np.asarray(router_bias)[kept],
        "expert_output_norm": np.asarray(expert_output_norm)[kept],
        "saliency": saliency,
    }


# ---------------------------------------------------------------------------
# CANDIDATO 2: REAM (Router-logit + Output Similarity Merging)
# ---------------------------------------------------------------------------


def _cosine_matrix_np(a: np.ndarray, b: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    an = a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), eps)
    bn = b / np.maximum(np.linalg.norm(b, axis=1, keepdims=True), eps)
    return an @ bn.T


def _align_expert_neurons_np(
    up_c: np.ndarray, up_p: np.ndarray, down_p: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """Greedy cosine alignment of pruned expert's neurons to centroid expert's neurons."""
    mid = up_c.shape[0]
    sim = _cosine_matrix_np(up_c, up_p)
    used = np.zeros(mid, dtype=bool)
    perm = np.empty(mid, dtype=np.int64)
    # Match highest-norm centroid neurons first
    order = np.argsort(-np.linalg.norm(up_c, axis=1))
    for i in order:
        row = np.where(used, -1e9, sim[i])
        j = int(np.argmax(row))
        perm[i] = j
        used[j] = True
    return up_p[perm], down_p[:, perm]


def _cosine_matrix_torch(a: Any, b: Any, eps: float = 1e-12) -> Any:
    an = a / a.norm(dim=1, keepdim=True).clamp_min(eps)
    bn = b / b.norm(dim=1, keepdim=True).clamp_min(eps)
    return an @ bn.T


def _align_expert_neurons_torch(up_c: Any, up_p: Any, down_p: Any) -> Tuple[Any, Any]:
    mid = up_c.shape[0]
    sim = _cosine_matrix_torch(up_c, up_p)
    used = torch.zeros(mid, dtype=torch.bool, device=up_c.device)
    perm = torch.empty(mid, dtype=torch.long, device=up_c.device)
    order = torch.argsort(up_c.norm(dim=1), descending=True)
    neg_inf = torch.tensor(-1e9, dtype=sim.dtype, device=sim.device)
    for i in order.tolist():
        row = torch.where(used, neg_inf, sim[i])
        j = int(torch.argmax(row).item())
        perm[i] = j
        used[j] = True
    return up_p[perm], down_p[:, perm]


def compress_ream(
    x_cal: Any,
    up_proj: Any,
    down_proj: Any,
    gate_kernel: Any,
    router_bias: Any,
    expert_output_norm: Any,
    keep_k: int,
    top_k: int = 8,
    scaling_factor: float = 2.8284271247461903,
    logit_weight: float = 0.5,
    align_neurons: bool = True,
    probe_tokens: int = 32,
    materialize: bool = True,
) -> Dict[str, Any]:
    """REAM: merge pruned experts into top-K saliency centroids using logit+output similarity."""
    is_t = _is_torch(x_cal)
    num_experts = up_proj.shape[0]
    hidden_size = x_cal.shape[-1]
    mid = up_proj.shape[1] if up_proj.shape[2] == hidden_size else up_proj.shape[2]
    k = min(keep_k, num_experts)

    if is_t:
        xf = x_cal.to(torch.float32)
        up_view = orient_moe_experts(up_proj, num_experts, hidden_size, mid)
        down_view = orient_moe_experts(down_proj, num_experts, mid, hidden_size)
        gate_t = orient_gate_kernel(gate_kernel, num_experts, hidden_size).to(device=xf.device, dtype=torch.float32)
        bias_t = router_bias.to(device=xf.device, dtype=torch.float32)
        norm_t = expert_output_norm.to(device=xf.device, dtype=torch.float32)

        _, stats = moe_ffn_forward(
            xf, up_view, down_view, gate_t, bias_t, norm_t, top_k=top_k, scaling_factor=scaling_factor, collect_stats=True
        )
        saliency = stats["saliency"]
        logits = stats["logits"]

        x_probe = xf[: min(probe_tokens, xf.shape[0])]
        out_sigs = torch.empty((num_experts, x_probe.shape[0] * hidden_size), dtype=torch.float32, device=xf.device)
        for e in range(num_experts):
            u_e = up_view[e].to(device=xf.device, dtype=torch.float32)
            d_e = down_view[e].to(device=xf.device, dtype=torch.float32)
            h = relu2(x_probe @ u_e.T)
            ye = rms_norm(h @ d_e.T, norm_t[e])
            out_sigs[e] = ye.reshape(-1)
            del u_e, d_e, h, ye

        sim_logit = _cosine_matrix_torch(logits.T, logits.T)
        sim_out = _cosine_matrix_torch(out_sigs, out_sigs)
        sim = logit_weight * sim_logit + (1.0 - logit_weight) * sim_out
        del out_sigs, sim_logit, sim_out

        _, centroids = torch.topk(saliency, k=k, largest=True, sorted=True)
        centroids, _ = torch.sort(centroids)
        centroid_list = centroids.tolist()
        centroid_set = set(centroid_list)

        groups: Dict[int, List[int]] = {c: [c] for c in centroid_list}
        for e in range(num_experts):
            if e in centroid_set:
                continue
            best_idx = int(torch.argmax(sim[e, centroids]).item())
            groups[centroid_list[best_idx]].append(e)
        del sim

        merged_gate = torch.empty((k, hidden_size), dtype=torch.float32, device=xf.device)
        merged_bias = torch.empty((k,), dtype=torch.float32, device=xf.device)
        merged_norm = torch.empty((k, hidden_size), dtype=torch.float32, device=xf.device)
        merged_up = (
            torch.empty((k, mid, hidden_size), dtype=up_proj.dtype, device=up_proj.device)
            if materialize
            else None
        )
        merged_down = (
            torch.empty((k, hidden_size, mid), dtype=down_proj.dtype, device=down_proj.device)
            if materialize
            else None
        )

        eps = 1e-8
        merge_weights: Dict[int, List[float]] = {}
        for idx, c in enumerate(centroid_list):
            members = groups[c]
            raw_w = [max(float(saliency[m].item()), 0.0) + eps for m in members]
            w_sum = sum(raw_w)
            w_norm = [w / w_sum for w in raw_w]
            merge_weights[c] = w_norm

            acc_gate = torch.zeros((hidden_size,), dtype=torch.float32, device=xf.device)
            acc_bias = torch.zeros((), dtype=torch.float32, device=xf.device)
            acc_norm = torch.zeros((hidden_size,), dtype=torch.float32, device=xf.device)
            for weight_val, m in zip(w_norm, members):
                acc_gate.add_(gate_t[m], alpha=weight_val)
                acc_bias.add_(bias_t[m], alpha=weight_val)
                acc_norm.add_(norm_t[m], alpha=weight_val)
            merged_gate[idx] = acc_gate
            merged_bias[idx] = acc_bias
            merged_norm[idx] = acc_norm

            if materialize:
                acc_up = torch.zeros((mid, hidden_size), dtype=torch.float32, device=xf.device)
                acc_down = torch.zeros((hidden_size, mid), dtype=torch.float32, device=xf.device)
                u_c = up_view[c].to(device=xf.device, dtype=torch.float32) if (align_neurons and len(members) > 1) else None
                for weight_val, m in zip(w_norm, members):
                    u_m = up_view[m].to(device=xf.device, dtype=torch.float32)
                    d_m = down_view[m].to(device=xf.device, dtype=torch.float32)
                    if align_neurons and m != c:
                        u_m, d_m = _align_expert_neurons_torch(u_c, u_m, d_m)
                    acc_up.add_(u_m, alpha=weight_val)
                    acc_down.add_(d_m, alpha=weight_val)
                    del u_m, d_m
                if u_c is not None:
                    del u_c
                assert merged_up is not None and merged_down is not None
                merged_up[idx] = acc_up.to(device=up_proj.device, dtype=up_proj.dtype)
                merged_down[idx] = acc_down.to(device=down_proj.device, dtype=down_proj.dtype)
                del acc_up, acc_down

        return {
            "method": "REAM",
            "centroids": centroids,
            "groups": groups,
            "merge_weights": merge_weights,
            "align_neurons": align_neurons,
            "up_proj": merged_up,
            "down_proj": merged_down,
            "gate_kernel": merged_gate.to(gate_kernel.dtype),
            "router_bias": merged_bias.to(router_bias.dtype),
            "expert_output_norm": merged_norm.to(expert_output_norm.dtype),
            "saliency": saliency,
        }

    xf = np.asarray(x_cal, dtype=np.float32)
    up_np = np.asarray(orient_moe_experts(up_proj, num_experts, hidden_size, mid), dtype=np.float32)
    down_np = np.asarray(orient_moe_experts(down_proj, num_experts, mid, hidden_size), dtype=np.float32)
    gate_np = np.asarray(orient_gate_kernel(gate_kernel, num_experts, hidden_size), dtype=np.float32)
    bias_np = np.asarray(router_bias, dtype=np.float32)
    norm_np = np.asarray(expert_output_norm, dtype=np.float32)
    _, stats = moe_ffn_forward(
        xf, up_np, down_np, gate_np, bias_np, norm_np, top_k=top_k, scaling_factor=scaling_factor, collect_stats=True
    )
    saliency = stats["saliency"]
    logits = stats["logits"]  # (T, E)

    # Probe output signature for every expert on a compact subset of tokens
    x_probe = xf[: min(probe_tokens, xf.shape[0])]
    out_sigs = np.empty((num_experts, x_probe.shape[0] * hidden_size), dtype=np.float32)
    for e in range(num_experts):
        h = relu2(x_probe @ up_np[e].T)
        ye = rms_norm(h @ down_np[e].T, norm_np[e])
        out_sigs[e] = ye.ravel()

    logit_sigs = logits.T  # (E, T)
    sim_logit = _cosine_matrix_np(logit_sigs, logit_sigs)
    sim_out = _cosine_matrix_np(out_sigs, out_sigs)
    sim = logit_weight * sim_logit + (1.0 - logit_weight) * sim_out

    centroids = np.sort(np.argsort(-saliency, kind="stable")[:k])
    centroid_set = set(int(c) for c in centroids)

    groups: Dict[int, List[int]] = {int(c): [int(c)] for c in centroids}
    for e in range(num_experts):
        if e in centroid_set:
            continue
        best_c = int(centroids[int(np.argmax(sim[e, centroids]))])
        groups[best_c].append(e)

    merged_up = np.empty((k, mid, hidden_size), dtype=np.float32)
    merged_down = np.empty((k, hidden_size, mid), dtype=np.float32)
    merged_gate = np.empty((k, hidden_size), dtype=np.float32)
    merged_bias = np.empty((k,), dtype=np.float32)
    merged_norm = np.empty((k, hidden_size), dtype=np.float32)

    eps = 1e-8
    merge_weights_np: Dict[int, List[float]] = {}
    for idx, c in enumerate(centroids):
        members = groups[int(c)]
        weights = np.array([max(float(saliency[m]), 0.0) + eps for m in members], dtype=np.float64)
        weights /= weights.sum()
        merge_weights_np[int(c)] = [float(w) for w in weights]

        acc_up = np.zeros((mid, hidden_size), dtype=np.float32)
        acc_down = np.zeros((hidden_size, mid), dtype=np.float32)
        acc_gate = np.zeros((hidden_size,), dtype=np.float32)
        acc_bias = 0.0
        acc_norm = np.zeros((hidden_size,), dtype=np.float32)

        for w_m, m in zip(weights, members):
            w_f = np.float32(w_m)
            if materialize:
                u_m, d_m = up_np[m], down_np[m]
                if align_neurons and m != c:
                    u_m, d_m = _align_expert_neurons_np(up_np[c], u_m, d_m)
                acc_up += w_f * u_m
                acc_down += w_f * d_m
            acc_gate += w_f * gate_np[m]
            acc_bias += float(w_m) * float(bias_np[m])
            acc_norm += w_f * norm_np[m]

        if materialize:
            merged_up[idx] = acc_up
            merged_down[idx] = acc_down
        merged_gate[idx] = acc_gate
        merged_bias[idx] = np.float32(acc_bias)
        merged_norm[idx] = acc_norm

    def _to_backend(arr: np.ndarray) -> Any:
        return torch.as_tensor(arr, device=x_cal.device, dtype=x_cal.dtype) if is_t else arr

    return {
        "method": "REAM",
        "centroids": _to_backend(centroids) if is_t else centroids,
        "groups": groups,
        "merge_weights": merge_weights_np,
        "align_neurons": align_neurons,
        "up_proj": _to_backend(merged_up) if materialize else None,
        "down_proj": _to_backend(merged_down) if materialize else None,
        "gate_kernel": _to_backend(merged_gate),
        "router_bias": _to_backend(merged_bias),
        "expert_output_norm": _to_backend(merged_norm),
        "saliency": saliency,
    }


def eval_ream_moe_forward(
    x: Any,
    up_proj: Any,
    down_proj: Any,
    ream_res: Dict[str, Any],
    shared_up_proj: Optional[Any] = None,
    shared_down_proj: Optional[Any] = None,
    shared_expert_output_norm: Optional[Any] = None,
    top_k: int = 8,
    scaling_factor: float = 2.8284271247461903,
    rms_norm_eps: float = 1e-12,
    up_qtype: Optional[str] = None,
    down_qtype: Optional[str] = None,
    imp_up: Optional[Any] = None,
    imp_down: Optional[Any] = None,
) -> Any:
    """Streaming REAM MoE forward pass: merges only active centroids on the fly on GPU."""
    if ream_res.get("up_proj") is not None and ream_res.get("down_proj") is not None:
        return moe_ffn_forward(
            x,
            ream_res["up_proj"],
            ream_res["down_proj"],
            ream_res["gate_kernel"],
            ream_res["router_bias"],
            ream_res["expert_output_norm"],
            shared_up_proj=shared_up_proj,
            shared_down_proj=shared_down_proj,
            shared_expert_output_norm=shared_expert_output_norm,
            top_k=top_k,
            scaling_factor=scaling_factor,
            rms_norm_eps=rms_norm_eps,
            up_qtype=up_qtype,
            down_qtype=down_qtype,
            imp_up=imp_up,
            imp_down=imp_down,
        )

    hidden_size = x.shape[-1]
    total_experts = up_proj.shape[0]
    mid = up_proj.shape[1] if up_proj.shape[2] == hidden_size else up_proj.shape[2]
    up = orient_moe_experts(up_proj, total_experts, in_features=hidden_size, out_features=mid)
    down = orient_moe_experts(down_proj, total_experts, in_features=mid, out_features=hidden_size)

    gate_kernel = ream_res["gate_kernel"]
    router_bias = ream_res["router_bias"]
    expert_output_norm = ream_res["expert_output_norm"]
    centroids = ream_res["centroids"]
    centroid_list = centroids.tolist() if _is_torch(centroids) else [int(c) for c in centroids]
    groups = ream_res["groups"]
    merge_weights = ream_res["merge_weights"]
    align_neurons = bool(ream_res.get("align_neurons", True))

    topk_idx, topk_w, _ = sigmoid_topk_route(
        x, gate_kernel, router_bias, top_k=top_k, scaling_factor=scaling_factor
    )

    if _is_torch(x):
        xf = x.to(torch.float32)
        out = torch.zeros_like(xf)
        exp_norm = expert_output_norm.to(device=x.device, dtype=torch.float32)

        for idx in torch.unique(topk_idx).tolist():
            mask = topk_idx == idx
            tok_pos, slot_pos = torch.nonzero(mask, as_tuple=True)
            xe = xf[tok_pos]

            c = centroid_list[idx]
            members = groups[c]
            w_norm = merge_weights[c]

            acc_up = torch.zeros((mid, hidden_size), dtype=torch.float32, device=x.device)
            acc_down = torch.zeros((hidden_size, mid), dtype=torch.float32, device=x.device)
            u_c = up[c].to(device=x.device, dtype=torch.float32) if (align_neurons and len(members) > 1) else None
            for w_val, m in zip(w_norm, members):
                u_m = up[m].to(device=x.device, dtype=torch.float32)
                d_m = down[m].to(device=x.device, dtype=torch.float32)
                if align_neurons and m != c:
                    u_m, d_m = _align_expert_neurons_torch(u_c, u_m, d_m)
                acc_up.add_(u_m, alpha=float(w_val))
                acc_down.add_(d_m, alpha=float(w_val))
                del u_m, d_m
            if u_c is not None:
                del u_c

            # Match BF16/orig-dtype storage rounding before quantization
            acc_up = acc_up.to(up_proj.dtype).to(torch.float32)
            acc_down = acc_down.to(down_proj.dtype).to(torch.float32)
            if up_qtype is not None:
                acc_up = _quantize_expert_slice(acc_up, up_qtype, 0.0, imp_up)
            h = relu2(xe @ acc_up.T)
            del acc_up
            if down_qtype is not None:
                acc_down = _quantize_expert_slice(acc_down, down_qtype, 0.0, imp_down)
            ye = rms_norm(h @ acc_down.T, exp_norm[idx], eps=rms_norm_eps)
            del acc_down, h
            we = topk_w[tok_pos, slot_pos]
            out.index_add_(0, tok_pos, ye * we.unsqueeze(-1))
            del ye

        if shared_up_proj is not None and shared_down_proj is not None:
            s_out = dense_ffn_forward(xf, shared_up_proj, shared_down_proj)
            if shared_expert_output_norm is not None:
                s_out = rms_norm(s_out, shared_expert_output_norm, eps=rms_norm_eps)
            out = out + s_out
        return out.to(x.dtype)

    xf = np.asarray(x, dtype=np.float32)
    exp_norm = np.asarray(expert_output_norm, dtype=np.float32)
    out = np.zeros_like(xf)
    for idx in np.unique(topk_idx).tolist():
        tok_pos, slot_pos = np.where(topk_idx == idx)
        xe = xf[tok_pos]
        c = centroid_list[idx]
        members = groups[c]
        w_norm = merge_weights[c]

        acc_up = np.zeros((mid, hidden_size), dtype=np.float32)
        acc_down = np.zeros((hidden_size, mid), dtype=np.float32)
        u_c = np.asarray(up[c], dtype=np.float32) if (align_neurons and len(members) > 1) else None
        for w_val, m in zip(w_norm, members):
            u_m = np.asarray(up[m], dtype=np.float32)
            d_m = np.asarray(down[m], dtype=np.float32)
            if align_neurons and m != c:
                u_m, d_m = _align_expert_neurons_np(u_c, u_m, d_m)
            acc_up += np.float32(w_val) * u_m
            acc_down += np.float32(w_val) * d_m

        if up_qtype is not None:
            acc_up = _quantize_expert_slice(acc_up, up_qtype, 0.0, imp_up)
        h = relu2(xe @ acc_up.T)
        if down_qtype is not None:
            acc_down = _quantize_expert_slice(acc_down, down_qtype, 0.0, imp_down)
        ye = rms_norm(h @ acc_down.T, exp_norm[idx], eps=rms_norm_eps)
        we = topk_w[tok_pos, slot_pos]
        np.add.at(out, tok_pos, ye * we[:, None])

    if shared_up_proj is not None and shared_down_proj is not None:
        s_out = dense_ffn_forward(xf, shared_up_proj, shared_down_proj)
        if shared_expert_output_norm is not None:
            s_out = rms_norm(s_out, shared_expert_output_norm, eps=rms_norm_eps)
        out = out + s_out
    return out


# ---------------------------------------------------------------------------
# CANDIDATO 3: SLBF (Shared Low-rank Basis Factorization + ReLU^2 gauge fixing)
# ---------------------------------------------------------------------------


def apply_relu2_gauge_fixing(up: Any, down: Any, eps: float = 1e-8) -> Tuple[Any, Any, Any]:
    """Exact ReLU^2 positive diagonal gauge fixing: down * s^-2, s * up.

    Since ReLU^2(s * z) = s^2 * ReLU^2(z) for s > 0,
    (down * s^-2) @ ReLU^2((s * up) @ x) == down @ ReLU^2(up @ x) identically.
    Chooses s_j = (||down[:, j]||_2 / (||up[j, :]||_2 + eps))^(1/3) to balance norms.
    """
    if _is_torch(up):
        uf = up.to(torch.float32)
        df = down.to(torch.float32)
        u_norm = uf.norm(dim=-1)
        d_norm = df.norm(dim=-2)
        s = torch.pow((d_norm + eps) / (u_norm + eps), 1.0 / 3.0).clamp(1e-3, 1e3)
        up_g = uf * s.unsqueeze(-1)
        down_g = df / (s * s).unsqueeze(-2)
        return up_g.to(up.dtype), down_g.to(down.dtype), s

    uf = np.asarray(up, dtype=np.float32)
    df = np.asarray(down, dtype=np.float32)
    u_norm = np.linalg.norm(uf, axis=-1)
    d_norm = np.linalg.norm(df, axis=-2)
    s = np.clip(np.power((d_norm + eps) / (u_norm + eps), 1.0 / 3.0), 1e-3, 1e3).astype(np.float32)
    up_g = uf * s[..., None]
    down_g = df / (s * s)[..., None, :]
    return up_g, down_g, s


def slbf_rank_for_bytes(
    num_experts: int,
    hidden_size: int,
    mid: int,
    target_bytes: int,
    mode: str = "up_only",
    factor_qtype: str = "BF16",
) -> int:
    """Compute max shared rank r fitting within target_bytes for given factor_qtype."""
    from .quant_sim import QTYPE_SPECS

    spec = QTYPE_SPECS[factor_qtype]
    bpe = spec.type_size / float(spec.block_size)
    if mode == "up_only":
        # down_proj kept in BF16 (2 B/elem) or remainder; up_proj factorized
        down_bytes = num_experts * hidden_size * mid * 2
        rem = max(target_bytes - down_bytes, int(target_bytes * 0.25))
        denom = (num_experts * mid + hidden_size) * bpe
        return max(4, min(hidden_size, int(rem // max(denom, 1.0))))
    if mode == "up_down":
        denom = 2.0 * (num_experts * mid + hidden_size) * bpe
        return max(4, min(hidden_size, int(target_bytes // max(denom, 1.0))))
    raise ValueError(f"Unknown SLBF mode: {mode}")


def compress_slbf(
    up_proj: Any,
    down_proj: Any,
    hidden_size: int,
    rank_up: int,
    rank_down: Optional[int] = None,
    mode: str = "up_only",
    gauge_fix: bool = True,
    factor_qtype: str = "BF16",
    device: Optional[str] = None,
    materialize_recon: bool = True,
) -> Dict[str, Any]:
    """Streaming Gram-matrix exact SVD for Shared Low-rank Basis Factorization across all experts."""
    from .quant_sim import quantize_dequantize, quantized_nbytes

    if mode not in ("up_only", "up_down"):
        raise ValueError(f"Unknown SLBF mode: {mode}")

    is_t = _is_torch(up_proj)
    num_experts = up_proj.shape[0]
    mid = up_proj.shape[1] if up_proj.shape[2] == hidden_size else up_proj.shape[2]

    up = orient_moe_experts(up_proj, num_experts, hidden_size, mid)
    down = orient_moe_experts(down_proj, num_experts, mid, hidden_size)

    r_u = min(rank_up, hidden_size, num_experts * mid)
    r_d = min(rank_down or rank_up, hidden_size, num_experts * mid)

    if is_t:
        compute_dev = torch.device(device) if device is not None else up_proj.device
        gram_u = torch.zeros((hidden_size, hidden_size), dtype=torch.float32, device=compute_dev)
        gram_d = (
            torch.zeros((hidden_size, hidden_size), dtype=torch.float32, device=compute_dev)
            if mode == "up_down"
            else None
        )
        gauge_scales = (
            torch.empty((num_experts, mid), dtype=torch.float32, device=compute_dev)
            if gauge_fix
            else None
        )

        eps = 1e-8
        for e in range(num_experts):
            u_e = up[e].to(device=compute_dev, dtype=torch.float32)
            d_e = down[e].to(device=compute_dev, dtype=torch.float32) if (gauge_fix or mode == "up_down") else None
            if gauge_fix:
                assert d_e is not None and gauge_scales is not None
                u_norm = u_e.norm(dim=-1)
                d_norm = d_e.norm(dim=-2)
                s_e = torch.pow((d_norm + eps) / (u_norm + eps), 1.0 / 3.0).clamp(1e-3, 1e3)
                u_e = u_e * s_e.unsqueeze(-1)
                d_e = d_e / (s_e * s_e).unsqueeze(-2)
                gauge_scales[e] = s_e
            gram_u.addmm_(u_e.T, u_e)
            if gram_d is not None:
                assert d_e is not None
                gram_d.addmm_(d_e, d_e.T)
            del u_e, d_e

        _, eigvecs_u = torch.linalg.eigh(gram_u)
        basis_up = eigvecs_u.flip(dims=[1])[:, :r_u].T.contiguous()
        del gram_u, eigvecs_u
        if factor_qtype != "BF16":
            basis_up = quantize_dequantize(basis_up, factor_qtype)

        nbytes_up = quantized_nbytes((num_experts, mid, r_u), factor_qtype) + quantized_nbytes(
            tuple(basis_up.shape), factor_qtype
        )

        basis_down = None
        if gram_d is not None:
            _, eigvecs_d = torch.linalg.eigh(gram_d)
            basis_down = eigvecs_d.flip(dims=[1])[:, :r_d].contiguous()
            del gram_d, eigvecs_d
            if factor_qtype != "BF16":
                basis_down = quantize_dequantize(basis_down, factor_qtype)
            nbytes_down = quantized_nbytes((num_experts, r_d, mid), factor_qtype) + quantized_nbytes(
                tuple(basis_down.shape), factor_qtype
            )
        else:
            nbytes_down = quantized_nbytes((num_experts, hidden_size, mid), "BF16")

        up_recon = None
        down_recon = None
        coeff_up = None
        coeff_down = None
        up_cos = None
        down_cos = None

        if materialize_recon:
            up_recon = torch.empty((num_experts, mid, hidden_size), dtype=up_proj.dtype, device=up_proj.device)
            down_recon = torch.empty((num_experts, hidden_size, mid), dtype=down_proj.dtype, device=down_proj.device)
            coeff_up = torch.empty((num_experts, mid, r_u), dtype=torch.float32, device=up_proj.device)
            coeff_down = (
                torch.empty((num_experts, r_d, mid), dtype=torch.float32, device=down_proj.device)
                if mode == "up_down"
                else None
            )
            for e in range(num_experts):
                u_e = up[e].to(device=compute_dev, dtype=torch.float32)
                d_e = down[e].to(device=compute_dev, dtype=torch.float32)
                if gauge_scales is not None:
                    s_e = gauge_scales[e]
                    u_e = u_e * s_e.unsqueeze(-1)
                    d_e = d_e / (s_e * s_e).unsqueeze(-2)
                c_u = u_e @ basis_up.T
                if factor_qtype != "BF16":
                    c_u = quantize_dequantize(c_u, factor_qtype)
                coeff_up[e] = c_u.to(device=up_proj.device)
                up_recon[e] = (c_u @ basis_up).to(device=up_proj.device, dtype=up_proj.dtype)
                if mode == "up_down":
                    assert basis_down is not None and coeff_down is not None
                    c_d = basis_down.T @ d_e
                    if factor_qtype != "BF16":
                        c_d = quantize_dequantize(c_d, factor_qtype)
                    coeff_down[e] = c_d.to(device=down_proj.device)
                    down_recon[e] = (basis_down @ c_d).to(device=down_proj.device, dtype=down_proj.dtype)
                else:
                    down_recon[e] = d_e.to(device=down_proj.device, dtype=down_proj.dtype)
                del u_e, d_e, c_u
            up_cos = cosine_similarity(up.to(torch.float32), up_recon.to(torch.float32))
            down_cos = cosine_similarity(down.to(torch.float32), down_recon.to(torch.float32))

        return {
            "method": f"SLBF-{mode}-{factor_qtype}",
            "mode": mode,
            "factor_qtype": factor_qtype,
            "rank_up": r_u,
            "rank_down": r_d if mode == "up_down" else None,
            "up_proj": up_recon,
            "down_proj": down_recon,
            "basis_up": basis_up,
            "coeff_up": coeff_up,
            "basis_down": basis_down,
            "coeff_down": coeff_down,
            "gauge_scales": gauge_scales,
            "nbytes_total": nbytes_up + nbytes_down,
            "nbytes_bf16": nbytes_up + nbytes_down,
            "up_weight_cos": up_cos,
            "down_weight_cos": down_cos,
            "ds4_runtime_note": (
                "Requires ds4 custom fused matmul (x @ basis_up.T) @ coeff_up[e].T; "
                "adds 1 extra GEMV per active expert (~5-12% decode overhead unless cached)."
            ),
        }

    up_np = np.asarray(up, dtype=np.float32)
    down_np = np.asarray(down, dtype=np.float32)
    gauge_scales_np = None
    if gauge_fix:
        up_np, down_np, gauge_scales_np = apply_relu2_gauge_fixing(up_np, down_np)

    gram_u = np.zeros((hidden_size, hidden_size), dtype=np.float32)
    gram_d = np.zeros((hidden_size, hidden_size), dtype=np.float32) if mode == "up_down" else None
    for e in range(num_experts):
        gram_u += up_np[e].T @ up_np[e]
        if gram_d is not None:
            gram_d += down_np[e] @ down_np[e].T
    _, eigvecs_u = np.linalg.eigh(gram_u)
    basis_up = eigvecs_u[:, ::-1][:, :r_u].T.astype(np.float32)
    if factor_qtype != "BF16":
        basis_up = quantize_dequantize(basis_up, factor_qtype)
    nbytes_up = quantized_nbytes((num_experts, mid, r_u), factor_qtype) + quantized_nbytes(basis_up.shape, factor_qtype)

    basis_down = None
    if gram_d is not None:
        _, eigvecs_d = np.linalg.eigh(gram_d)
        basis_down = eigvecs_d[:, ::-1][:, :r_d].astype(np.float32)
        if factor_qtype != "BF16":
            basis_down = quantize_dequantize(basis_down, factor_qtype)
        nbytes_down = quantized_nbytes((num_experts, r_d, mid), factor_qtype) + quantized_nbytes(
            basis_down.shape, factor_qtype
        )
    else:
        nbytes_down = quantized_nbytes(down_np.shape, "BF16")

    up_recon = None
    down_recon = None
    coeff_up = None
    coeff_down = None
    up_cos = None
    down_cos = None
    if materialize_recon:
        coeff_up = np.einsum("emh,rh->emr", up_np, basis_up).astype(np.float32)
        if factor_qtype != "BF16":
            coeff_up = quantize_dequantize(coeff_up, factor_qtype)
        up_recon = (coeff_up.reshape(-1, r_u) @ basis_up).reshape(num_experts, mid, hidden_size)
        down_recon = down_np
        if mode == "up_down":
            assert basis_down is not None
            coeff_down = np.einsum("hr,ehm->erm", basis_down, down_np).astype(np.float32)
            if factor_qtype != "BF16":
                coeff_down = quantize_dequantize(coeff_down, factor_qtype)
            down_recon = np.einsum("hr,erm->ehm", basis_down, coeff_down)
        up_cos = cosine_similarity(up_np, up_recon)
        down_cos = cosine_similarity(down_np, down_recon)

    return {
        "method": f"SLBF-{mode}-{factor_qtype}",
        "mode": mode,
        "factor_qtype": factor_qtype,
        "rank_up": r_u,
        "rank_down": r_d if mode == "up_down" else None,
        "up_proj": up_recon,
        "down_proj": down_recon,
        "basis_up": basis_up,
        "coeff_up": coeff_up,
        "basis_down": basis_down,
        "coeff_down": coeff_down,
        "gauge_scales": gauge_scales_np,
        "nbytes_total": nbytes_up + nbytes_down,
        "nbytes_bf16": nbytes_up + nbytes_down,
        "up_weight_cos": up_cos,
        "down_weight_cos": down_cos,
        "ds4_runtime_note": (
            "Requires ds4 custom fused matmul (x @ basis_up.T) @ coeff_up[e].T; "
            "adds 1 extra GEMV per active expert (~5-12% decode overhead unless cached)."
        ),
    }


def eval_slbf_moe_forward(
    x: Any,
    up_proj: Any,
    down_proj: Any,
    slbf_res: Dict[str, Any],
    gate_kernel: Any,
    router_bias: Any,
    expert_output_norm: Any,
    shared_up_proj: Optional[Any] = None,
    shared_down_proj: Optional[Any] = None,
    shared_expert_output_norm: Optional[Any] = None,
    top_k: int = 8,
    scaling_factor: float = 2.8284271247461903,
    rms_norm_eps: float = 1e-12,
) -> Any:
    """Streaming SLBF MoE forward pass: computes C_e = U_r.T @ W_e and reconstructs per active expert."""
    if slbf_res.get("up_proj") is not None and slbf_res.get("down_proj") is not None:
        return moe_ffn_forward(
            x,
            slbf_res["up_proj"],
            slbf_res["down_proj"],
            gate_kernel,
            router_bias,
            expert_output_norm,
            shared_up_proj=shared_up_proj,
            shared_down_proj=shared_down_proj,
            shared_expert_output_norm=shared_expert_output_norm,
            top_k=top_k,
            scaling_factor=scaling_factor,
            rms_norm_eps=rms_norm_eps,
        )

    from .quant_sim import quantize_dequantize

    hidden_size = x.shape[-1]
    num_experts = up_proj.shape[0]
    mid = up_proj.shape[1] if up_proj.shape[2] == hidden_size else up_proj.shape[2]
    up = orient_moe_experts(up_proj, num_experts, in_features=hidden_size, out_features=mid)
    down = orient_moe_experts(down_proj, num_experts, in_features=mid, out_features=hidden_size)

    mode = slbf_res["mode"]
    factor_qtype = slbf_res["factor_qtype"]
    basis_up = slbf_res["basis_up"]
    basis_down = slbf_res["basis_down"]
    gauge_scales = slbf_res.get("gauge_scales")

    topk_idx, topk_w, _ = sigmoid_topk_route(
        x, gate_kernel, router_bias, top_k=top_k, scaling_factor=scaling_factor
    )

    if _is_torch(x):
        xf = x.to(torch.float32)
        out = torch.zeros_like(xf)
        exp_norm = expert_output_norm.to(device=x.device, dtype=torch.float32)
        b_up = basis_up.to(device=x.device, dtype=torch.float32)
        b_down = basis_down.to(device=x.device, dtype=torch.float32) if basis_down is not None else None

        for e in torch.unique(topk_idx).tolist():
            mask = topk_idx == e
            tok_pos, slot_pos = torch.nonzero(mask, as_tuple=True)
            xe = xf[tok_pos]
            u_e = up[e].to(device=x.device, dtype=torch.float32)
            d_e = down[e].to(device=x.device, dtype=torch.float32)
            if gauge_scales is not None:
                s_e = gauge_scales[e].to(device=x.device, dtype=torch.float32)
                u_e = u_e * s_e.unsqueeze(-1)
                d_e = d_e / (s_e * s_e).unsqueeze(-2)
            c_u = u_e @ b_up.T
            if factor_qtype != "BF16":
                c_u = quantize_dequantize(c_u, factor_qtype)
            u_rec = (c_u @ b_up).to(up_proj.dtype).to(torch.float32)
            del u_e, c_u
            h = relu2(xe @ u_rec.T)
            del u_rec
            if mode == "up_down":
                assert b_down is not None
                c_d = b_down.T @ d_e
                if factor_qtype != "BF16":
                    c_d = quantize_dequantize(c_d, factor_qtype)
                d_rec = (b_down @ c_d).to(down_proj.dtype).to(torch.float32)
                del c_d
            else:
                d_rec = d_e.to(down_proj.dtype).to(torch.float32)
            del d_e
            ye = rms_norm(h @ d_rec.T, exp_norm[e], eps=rms_norm_eps)
            del d_rec, h
            we = topk_w[tok_pos, slot_pos]
            out.index_add_(0, tok_pos, ye * we.unsqueeze(-1))
            del ye

        if shared_up_proj is not None and shared_down_proj is not None:
            s_out = dense_ffn_forward(xf, shared_up_proj, shared_down_proj)
            if shared_expert_output_norm is not None:
                s_out = rms_norm(s_out, shared_expert_output_norm, eps=rms_norm_eps)
            out = out + s_out
        return out.to(x.dtype)

    xf = np.asarray(x, dtype=np.float32)
    exp_norm = np.asarray(expert_output_norm, dtype=np.float32)
    out = np.zeros_like(xf)
    b_up = np.asarray(basis_up, dtype=np.float32)
    b_down = np.asarray(basis_down, dtype=np.float32) if basis_down is not None else None

    for e in np.unique(topk_idx).tolist():
        tok_pos, slot_pos = np.where(topk_idx == e)
        xe = xf[tok_pos]
        u_e = np.asarray(up[e], dtype=np.float32)
        d_e = np.asarray(down[e], dtype=np.float32)
        if gauge_scales is not None:
            s_e = np.asarray(gauge_scales[e], dtype=np.float32)
            u_e = u_e * s_e[:, None]
            d_e = d_e / (s_e * s_e)[None, :]
        c_u = u_e @ b_up.T
        if factor_qtype != "BF16":
            c_u = quantize_dequantize(c_u, factor_qtype)
        u_rec = c_u @ b_up
        h = relu2(xe @ u_rec.T)
        if mode == "up_down":
            assert b_down is not None
            c_d = b_down.T @ d_e
            if factor_qtype != "BF16":
                c_d = quantize_dequantize(c_d, factor_qtype)
            d_rec = b_down @ c_d
        else:
            d_rec = d_e
        ye = rms_norm(h @ d_rec.T, exp_norm[e], eps=rms_norm_eps)
        we = topk_w[tok_pos, slot_pos]
        np.add.at(out, tok_pos, ye * we[:, None])

    if shared_up_proj is not None and shared_down_proj is not None:
        s_out = dense_ffn_forward(xf, shared_up_proj, shared_down_proj)
        if shared_expert_output_norm is not None:
            s_out = rms_norm(s_out, shared_expert_output_norm, eps=rms_norm_eps)
        out = out + s_out
    return out
