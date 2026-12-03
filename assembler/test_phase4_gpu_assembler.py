"""Unit tests for Phase 4 resumable GPU streaming GGUF assembler."""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys
from unittest.mock import MagicMock

import numpy as np
import pytest

_LAB_ROOT = Path(__file__).resolve().parent.parent
if str(_LAB_ROOT) not in sys.path:
    sys.path.insert(0, str(_LAB_ROOT))

torch = pytest.importorskip("torch")

from assembler.build_compact_gguf import (  # noqa: E402
    ALIGNMENT,
    QTYPE_IDS,
    QuantsEncoder,
    _quant_dequant_2d,
    parse_gguf_file,
)
import assembler.phase4_gpu_assembler as p4  # noqa: E402


def _synthetic_8l_config() -> dict:
    return {
        "architectures": ["ErgoForCausalLM"],
        "bos_token_id": 2,
        "eos_token_id": 1,
        "pad_token_id": 0,
        "first_dense_intermediate_size": 256,
        "global_attention_every_n_layers": 4,
        "global_attention_scale": None,
        "head_dim": 32,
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
        "num_hidden_layers": 8,
        "num_key_value_heads": 2,
        "rms_norm_eps": 1e-12,
        "rope_theta": 1000000.0,
        "shared_intermediate_size": 256,
        "tie_word_embeddings": False,
        "torch_dtype": "bfloat16",
        "vocab_size": 512,
    }


def _ensure_pack_tensor(monkeypatch: pytest.MonkeyPatch) -> None:
    """Use real assembler.gpu_quant_pack.pack_tensor if available; else CPU QuantsEncoder fallback."""
    try:
        import assembler.gpu_quant_pack  # noqa: F401
        return
    except ImportError:
        pass

    enc = QuantsEncoder()

    def _fallback_pack_tensor(
        w: torch.Tensor,
        qtype_name: str,
        imatrix: torch.Tensor | None = None,
        return_dequant: bool = True,
    ) -> tuple[bytes, torch.Tensor | None]:
        arr = w.detach().cpu().float().numpy()
        imp = imatrix.detach().cpu().float().numpy() if imatrix is not None else None
        qtype_id = QTYPE_IDS[qtype_name]
        if arr.ndim == 1:
            raw = enc.encode_2d(arr.reshape(1, -1), qtype_id, imatrix=imp)
            dq = torch.from_numpy(arr.copy()).to(w.device) if return_dequant else None
            return raw, dq
        raw = enc.encode_2d(arr, qtype_id, imatrix=imp)
        if not return_dequant:
            return raw, None
        dq_np = _quant_dequant_2d(arr, qtype_name, imatrix=imp)
        return raw, torch.from_numpy(dq_np).to(device=w.device, dtype=torch.float32)

    monkeypatch.setattr(p4, "_get_pack_tensor", lambda: _fallback_pack_tensor)


def test_compute_spare_allocation_exact_sum_bounds_and_monotonicity() -> None:
    central = list(range(5, 60))
    rng = np.random.default_rng(123)
    s_vals = rng.uniform(0.05, 0.85, size=64)
    s_gap = {i: float(s_vals[i]) for i in range(64)}

    alloc = p4.compute_spare_allocation(
        s_gap,
        central_layers=central,
        target_sum=8470,
        k_min=112,
        k_max=224,
        num_layers=64,
        num_dense=1,
        full_experts=256,
    )
    assert alloc[0] == 0
    for edge in (1, 2, 3, 4, 60, 61, 62, 63):
        assert alloc[edge] == 256
    assert sum(alloc[l] for l in central) == 8470
    for l in central:
        assert 112 <= alloc[l] <= 224

    # Monotonicity: if S_a > S_b then k_a >= k_b
    for i in central:
        for j in central:
            if s_gap[i] > s_gap[j] + 1e-6:
                assert alloc[i] >= alloc[j]


def test_compute_spare_allocation_degenerate_uniform_fallback() -> None:
    central = list(range(5, 60))
    s_gap = {i: 0.0 for i in range(64)}
    alloc = p4.compute_spare_allocation(
        s_gap, central_layers=central, target_sum=8470, k_min=112, k_max=224
    )
    assert sum(alloc[l] for l in central) == 8470
    assert all(alloc[l] == 154 for l in central)


def test_token_rarity_and_damped_imatrix() -> None:
    tok_freq = {10: 1000, 20: 100, 30: 1}
    tids = np.array([[10, 20, 30]], dtype=np.int64)
    w = p4.compute_token_rarity_weights(tids, tok_freq)
    assert w.shape == (3,)
    assert float(w[0]) == pytest.approx(math.sqrt(367.0 / 1001.0), rel=1e-5)
    assert float(w[2]) == pytest.approx(4.0)  # clamped max
    assert float(w[2]) > float(w[1]) > float(w[0])

    # Explicit min-clamp check: mean_freq / (1000 + 1) < 0.25 -> clamped to 0.5
    tok_freq_clamp = {10: 1000, 20: 1, 30: 1, 40: 1, 50: 1}
    w_clamp = p4.compute_token_rarity_weights(np.array([[10, 20]], dtype=np.int64), tok_freq_clamp)
    assert float(w_clamp[0]) == pytest.approx(0.5)
    assert float(w_clamp[1]) == pytest.approx(4.0)

    vanilla = np.array([10.0, 10.0])
    rarity_sum = np.array([10.0, 20.0])
    counts = np.array([100, 2])
    scores = p4.compute_reap_scores(vanilla, rarity_sum, counts, use_rarity=True)
    assert scores[1] > scores[0]

    raw_im = torch.full((8,), 2.0)
    glob_im = torch.full((8,), 1.0)
    d0 = p4.compute_damped_imatrix(raw_im, glob_im, count_e=0)
    assert torch.allclose(d0, glob_im)
    d16 = p4.compute_damped_imatrix(raw_im, glob_im, count_e=16)
    assert torch.allclose(d16, torch.full((8,), 1.5))
    d1000 = p4.compute_damped_imatrix(raw_im, glob_im, count_e=1000)
    assert torch.allclose(d1000, torch.full((8,), 1.9))


def test_remote_safetensors_shard_range_and_expert_slices(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("requests")
    # Build a synthetic safetensors byte buffer in RAM
    w_lin = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    w_up = torch.arange(2 * 4 * 4, dtype=torch.bfloat16).reshape(2, 4, 4)
    w_dn = (torch.arange(2 * 4 * 4, dtype=torch.bfloat16) + 100).reshape(2, 4, 4)

    b_lin = w_lin.view(torch.uint8).numpy().tobytes()
    b_up = w_up.reshape(-1).view(torch.uint8).numpy().tobytes()
    b_dn = w_dn.reshape(-1).view(torch.uint8).numpy().tobytes()

    o0 = 0
    o1 = o0 + len(b_lin)
    o2 = o1 + len(b_up)
    o3 = o2 + len(b_dn)
    hdr_dict = {
        "lin": {"dtype": "F32", "shape": [3, 4], "data_offsets": [o0, o1]},
        "up_proj": {"dtype": "BF16", "shape": [2, 4, 4], "data_offsets": [o1, o2]},
        "down_proj": {"dtype": "BF16", "shape": [2, 4, 4], "data_offsets": [o2, o3]},
    }
    hdr_bytes = json.dumps(hdr_dict).encode("utf-8")
    blob = len(hdr_bytes).to_bytes(8, "little") + hdr_bytes + b_lin + b_up + b_dn

    shard = p4.RemoteSafetensorsShard("https://huggingface.co/fake/resolve/main/shard.safetensors", token="hf_secret")
    mock_session = MagicMock()

    def _head(url, **kwargs):
        r = MagicMock()
        r.status_code = 200
        r.url = "https://cdn.example.com/signed-shard"
        return r

    def _get(url, headers=None, **kwargs):
        rng_str = headers["Range"].replace("bytes=", "")
        s_s, e_s = rng_str.split("-")
        s_i, e_i = int(s_s), min(int(e_s), len(blob) - 1)
        r = MagicMock()
        r.status_code = 206
        r.content = blob[s_i : e_i + 1]
        return r

    mock_session.head.side_effect = _head
    mock_session.get.side_effect = _get
    shard.session = mock_session

    t_lin = shard.fetch_tensor("lin", n_threads=2)
    assert torch.equal(t_lin, w_lin)

    up_s, dn_s = shard.fetch_expert_slices("up_proj", "down_proj", [1], n_threads=2)
    assert list(up_s.keys()) == [1]
    assert torch.equal(up_s[1], w_up[1])
    assert torch.equal(dn_s[1], w_dn[1])


def test_end_to_end_synthetic_8l_pass1_ewu_pass2_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _ensure_pack_tensor(monkeypatch)
    cfg = _synthetic_8l_config()
    provider = p4.SyntheticShardProvider(cfg, seed=77, real_ergo_orientation=True)
    work_dir = tmp_path / "work"
    out_gguf = tmp_path / "ergo-8l-compact.gguf"

    # Stage 1: pass1
    spare = p4.run_pass1(
        cfg,
        provider,
        work_dir,
        pass1_tokens=64,
        seq_len=16,
        device="cpu",
        n_threads=2,
        central_layers=[2, 3, 4, 5, 6],
        target_sum=50,
        k_min=8,
        k_max=14,
        save_ewu_layers=[2, 4],
    )
    assert spare["central_sum"] == 50
    assert (work_dir / "spare_allocation.json").is_file()
    assert len(spare["k_per_layer"]) == 8
    assert spare["k_per_layer"][0] == 0
    assert spare["k_per_layer"][1] == 16
    assert spare["k_per_layer"][7] == 16

    # Stage 2: ewu-test on layer 3
    ewu_res = p4.run_ewu_test(
        cfg,
        provider,
        work_dir,
        ewu_layers=[3],
        cal_tokens=64,
        hold_tokens=32,
        seq_len=16,
        device="cpu",
        n_threads=2,
    )
    assert (work_dir / "ewu_ablation.json").is_file()
    assert len(ewu_res["layers"]) == 1
    assert math.isfinite(ewu_res["layers"][0]["hold_cos_iq2_after_ewu"])

    # Stage 3: pass2 with simulated interrupt after layer 3, then resume to layer 7
    partial = p4.run_pass2(
        cfg,
        provider,
        out_gguf,
        work_dir,
        cal_tokens=64,
        hold_tokens=32,
        seq_len=16,
        device="cpu",
        n_threads=2,
        enable_ewu=True,
        stop_after_layer=3,
    )
    assert partial.exists()
    ckpt = json.loads((work_dir / "checkpoint.json").read_text(encoding="utf-8"))
    assert ckpt["last_completed_layer"] == 3

    final_path = p4.run_pass2(
        cfg,
        provider,
        out_gguf,
        work_dir,
        cal_tokens=64,
        hold_tokens=32,
        seq_len=16,
        device="cpu",
        n_threads=2,
        enable_ewu=True,
    )
    assert final_path == out_gguf
    assert out_gguf.exists()
    assert not partial.exists()

    parsed = parse_gguf_file(out_gguf)
    assert parsed["alignment"] == ALIGNMENT
    assert parsed["kv"]["ergo.layer_expert_counts"] == spare["k_per_layer"]
    preload = parsed["kv"]["ergo.expert_preload_order"]
    assert isinstance(preload, list) and len(preload) > 0
    assert any(x != 0xFFFFFFFF for x in preload)

    # Verify 0 NaN/Inf in layer_metrics.jsonl
    lines = (work_dir / "layer_metrics.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 9  # L-1 + L0..7
    for line in lines:
        row = json.loads(line)
        for key in ("cos_cal", "cos_hold", "rel_l2", "sqnr_db"):
            assert math.isfinite(row[key]), f"Non-finite {key} in {row}"


def test_main_pass1_synthetic_spare_scaling(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    cfg = _synthetic_8l_config()
    cfg_path = tmp_path / "mini_config.json"
    cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
    work_dir = tmp_path / "work_cli"

    rc = p4.main(
        [
            "--stage",
            "pass1",
            "--mode",
            "synthetic",
            "--config",
            str(cfg_path),
            "--work-dir",
            str(work_dir),
            "--device",
            "cpu",
            "--threads",
            "2",
            "--pass1-tokens",
            "32",
            "--seq-len",
            "16",
        ]
    )
    assert rc == 0
    spare = json.loads((work_dir / "spare_allocation.json").read_text(encoding="utf-8"))
    assert spare["central_layers"] == [2, 3, 4, 5, 6]
    assert spare["central_sum"] == 50
    for l in spare["central_layers"]:
        assert 7 <= spare["k_per_layer"][l] <= 14
    out = capsys.readouterr().out
    assert "[pass1] L00/7" in out
    assert "[pass1] L07/7" in out


def test_orient_shared_proj_torch_square_transpose() -> None:
    sh_raw = torch.arange(16, dtype=torch.float32).reshape(4, 4)
    x = torch.tensor([[1.0, 2.0, -1.0, 0.5], [0.25, -0.5, 3.0, 1.5]], dtype=torch.float32)

    sh_gguf = p4.orient_shared_proj_torch(sh_raw, 4, 4, transpose_square=True)
    assert sh_gguf.is_contiguous()
    assert torch.equal(sh_gguf, sh_raw.T)
    assert torch.allclose(x @ sh_gguf.T, x @ sh_raw)

    sh_gguf_no_t = p4.orient_shared_proj_torch(sh_raw, 4, 4, transpose_square=False)
    assert torch.equal(sh_gguf_no_t, sh_raw)

    sh_rect = torch.arange(24, dtype=torch.float32).reshape(4, 6)
    sh_rect_gguf = p4.orient_shared_proj_torch(sh_rect, 4, 6, transpose_square=True)
    assert sh_rect_gguf.shape == (6, 4)
    assert torch.allclose(x @ sh_rect_gguf.T, x @ sh_rect)

    remote = p4.RemoteErgoShardProvider(num_layers=1)
    assert remote.real_ergo_orientation is True
    synth = p4.SyntheticShardProvider(_synthetic_8l_config(), real_ergo_orientation=True)
    l1_tensors = synth.shard_for_stage(1)._tensors
    assert l1_tensors["layers.1.feed_forward.shared_up_proj"].shape == (
        _synthetic_8l_config()["hidden_size"],
        _synthetic_8l_config()["shared_intermediate_size"],
    )
    assert l1_tensors["layers.1.feed_forward.shared_down_proj"].shape == (
        _synthetic_8l_config()["shared_intermediate_size"],
        _synthetic_8l_config()["hidden_size"],
    )
