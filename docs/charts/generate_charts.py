#!/usr/bin/env python3
"""Generate publication-grade dark-slate PNG charts for Ergo-1.0-Compact release."""

from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

OUT_DIR = Path(__file__).resolve().parent

# Dark slate palette
BG_COLOR = "#0B1120"
PANEL_COLOR = "#111A2E"
GRID_COLOR = "#1E293B"
BORDER_COLOR = "#334155"
TEXT_PRIMARY = "#F8FAFC"
TEXT_SECONDARY = "#94A3B8"
TEXT_MUTED = "#64748B"

COLOR_BF16 = "#64748B"      # Muted slate-blue for 2.2 TB baseline
COLOR_COMPACT = "#38BDF8"   # Crisp cyan for Ergo-1.0-Compact
COLOR_ACCENT = "#10B981"    # Emerald for retention / lossless peak
COLOR_OPTIN = "#F59E0B"     # Amber for opt-in alpha=0.12
COLOR_ANTIREZ = "#818CF8"   # Indigo for antirez/ergo-gguf


def setup_rc():
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.edgecolor": BORDER_COLOR,
        "axes.linewidth": 0.8,
        "xtick.color": TEXT_SECONDARY,
        "ytick.color": TEXT_SECONDARY,
        "text.color": TEXT_PRIMARY,
        "figure.facecolor": BG_COLOR,
        "axes.facecolor": PANEL_COLOR,
        "savefig.facecolor": BG_COLOR,
    })


def chart_benchmark_comparison():
    fig, ax = plt.subplots(figsize=(8.0, 4.5), dpi=200)
    fig.subplots_adjust(left=0.09, right=0.96, top=0.79, bottom=0.17)

    suites = [
        "HumanEval\n(N=164, pass@1)",
        "GSM8K\n(N=100, exact)",
        "MMLU-Pro\n(N=100, 10-opt)",
        "Level-2 QA\n(N=52, internal)",
    ]
    bf16_scores = [95.7, 95.0, 76.0, 90.4]
    compact_scores = [86.6, 87.0, 67.0, 88.5]
    retentions = [90.5, 91.6, 88.2, 97.9]
    counts_bf16 = ["157/164", "95/100", "76/100", "47/52"]
    counts_compact = ["142/164", "87/100", "67/100", "46/52"]

    x = np.arange(len(suites))
    width = 0.34

    bars_bf16 = ax.bar(
        x - width / 2,
        bf16_scores,
        width,
        label="Amazon Ergo 1.0 BF16 (2,216 GB)",
        color=COLOR_BF16,
        edgecolor="#94A3B8",
        linewidth=0.6,
        zorder=3,
    )
    bars_compact = ax.bar(
        x + width / 2,
        compact_scores,
        width,
        label="Ergo-1.0-Compact (207.5 GB, 10.68× smaller)",
        color=COLOR_COMPACT,
        edgecolor="#7DD3FC",
        linewidth=0.6,
        zorder=3,
    )

    ax.set_ylim(0, 120)
    ax.set_ylabel("Accuracy (%)", fontsize=9.5, fontweight="bold", color=TEXT_PRIMARY)
    ax.set_xticks(x)
    ax.set_xticklabels(suites, fontsize=8.8, fontweight="bold", color=TEXT_PRIMARY)
    ax.yaxis.grid(True, linestyle="--", linewidth=0.6, color=GRID_COLOR, zorder=0)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Value labels on bars
    for i, (b1, b2) in enumerate(zip(bars_bf16, bars_compact)):
        h1 = b1.get_height()
        h2 = b2.get_height()
        ax.text(
            b1.get_x() + b1.get_width() / 2,
            h1 + 1.5,
            f"{h1:.1f}%\n({counts_bf16[i]})",
            ha="center",
            va="bottom",
            fontsize=7.3,
            color=TEXT_SECONDARY,
            linespacing=1.15,
        )
        ax.text(
            b2.get_x() + b2.get_width() / 2,
            h2 + 1.5,
            f"{h2:.1f}%\n({counts_compact[i]})",
            ha="center",
            va="bottom",
            fontsize=7.5,
            fontweight="bold",
            color="#BAE6FD",
            linespacing=1.15,
        )

        # Retention pill above the pair
        top_y = max(h1, h2) + 15.0
        ax.text(
            x[i],
            top_y,
            f"{retentions[i]:.1f}% ret.",
            ha="center",
            va="center",
            fontsize=7.4,
            fontweight="bold",
            color=COLOR_ACCENT,
            bbox=dict(
                boxstyle="round,pad=0.25",
                facecolor="#064E3B",
                edgecolor=COLOR_ACCENT,
                linewidth=0.7,
            ),
        )

    # Title & Subtitle
    fig.text(
        0.09,
        0.935,
        "Ergo-1.0-Compact vs. BF16 (2.2 TB): 416 Paired Head-to-Head Tasks",
        fontsize=12.5,
        fontweight="bold",
        color=TEXT_PRIMARY,
    )
    fig.text(
        0.09,
        0.885,
        "364 Standard Public Benchmarks (90.2% avg retention, -8.8 pp) + 52 Level-2 QA  |  temp=0.0, alpha=0.00 (100% lossless)",
        fontsize=8.3,
        color=TEXT_SECONDARY,
    )

    ax.legend(
        loc="upper right",
        bbox_to_anchor=(1.0, 1.12),
        ncol=2,
        frameon=True,
        facecolor=BG_COLOR,
        edgecolor=BORDER_COLOR,
        fontsize=7.8,
    )

    fig.text(
        0.09,
        0.03,
        "All paired runs at temperature=0.0 against Amazon-FMR/Ergo BF16. Standard-364 total: 81.3% (296/364) vs 90.1% (328/364).",
        fontsize=7.3,
        color=TEXT_MUTED,
    )

    out_path = OUT_DIR / "benchmark_comparison_416.png"
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def chart_speed_progression():
    fig, ax = plt.subplots(figsize=(8.0, 4.5), dpi=200)
    fig.subplots_adjust(left=0.09, right=0.96, top=0.80, bottom=0.22)

    stages = [
        "Baseline\n(Initial)",
        "OPT2–4\nSlabs + Flash",
        "OPT5–7\nGQA + 2-tier",
        "OPT8\n4-way H2D",
        "OPT9–10.1\nSLRU + L2 RAM",
        "OPT11\nLookahead L+1\n(100% Lossless)",
        "Opt-In\nalpha=0.12\n(Reuse Gate)",
    ]
    speeds = [0.45, 7.90, 9.61, 13.61, 19.26, 21.05, 25.68]
    colors = [
        "#475569",
        "#0284C7",
        "#0EA5E9",
        "#38BDF8",
        "#22D3EE",
        COLOR_ACCENT,
        COLOR_OPTIN,
    ]

    x = np.arange(len(stages))
    bars = ax.bar(x, speeds, width=0.58, color=colors, edgecolor="#E2E8F0", linewidth=0.4, zorder=3)

    # Trend line across lossless stages (0..5)
    ax.plot(
        x[:6],
        speeds[:6],
        color="#A7F3D0",
        marker="o",
        markersize=4.5,
        linewidth=1.4,
        linestyle="--",
        zorder=4,
        label="Lossless Bit-Exact Progression",
    )

    # Vertical divider before Opt-In
    ax.axvline(5.5, color=BORDER_COLOR, linestyle=":", linewidth=1.1, zorder=2)

    ax.set_ylim(0, 31.5)
    ax.set_ylabel("Decode Throughput (tok/s)", fontsize=9.5, fontweight="bold", color=TEXT_PRIMARY)
    ax.set_xticks(x)
    ax.set_xticklabels(stages, fontsize=7.6, fontweight="bold", color=TEXT_PRIMARY)
    ax.yaxis.grid(True, linestyle="--", linewidth=0.6, color=GRID_COLOR, zorder=0)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    for i, (bar, val) in enumerate(zip(bars, speeds)):
        label = f"{val:.2f} tok/s"
        if i == 5:
            label = f"{val:.2f} tok/s\n(46.8×)"
        elif i == 6:
            label = f"{val:.2f} tok/s\n(57.1×)"
        elif i == 0:
            label = f"{val:.2f}"

        txt_color = "#A7F3D0" if i == 5 else ("#FDE68A" if i == 6 else TEXT_PRIMARY)
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            val + 0.65,
            label,
            ha="center",
            va="bottom",
            fontsize=7.8 if i >= 5 else 7.6,
            fontweight="bold" if i >= 4 else "normal",
            color=txt_color,
            linespacing=1.15,
        )

    fig.text(
        0.09,
        0.935,
        "CUDA Decode Throughput: 0.45 -> 21.05 tok/s (100% Lossless Bit-Exact)",
        fontsize=12.5,
        fontweight="bold",
        color=TEXT_PRIMARY,
    )
    fig.text(
        0.09,
        0.885,
        "1× NVIDIA RTX PRO 6000 Blackwell (96 GB VRAM) + 176 GB RAM  |  L2 Pinned Host Cache (0 GB Disk I/O)",
        fontsize=8.3,
        color=TEXT_SECONDARY,
    )

    # Legend
    lossless_patch = mpatches.Patch(color=COLOR_ACCENT, label="OPT11 Lossless (alpha=0.00, 3/3 bit-exact)")
    optin_patch = mpatches.Patch(color=COLOR_OPTIN, label="Opt-In Reuse Gating (alpha=0.12)")
    ax.legend(
        handles=[lossless_patch, optin_patch],
        loc="upper left",
        frameon=True,
        facecolor=BG_COLOR,
        edgecolor=BORDER_COLOR,
        fontsize=7.8,
    )

    fig.text(
        0.09,
        0.03,
        "Sustained decode at 4,286 VRAM slots + 9,110 L2 pinned RAM slots (154 GiB), PCIe Gen5 x16 (56.6 GB/s H2D). Prefill: 137–150 tok/s.",
        fontsize=7.3,
        color=TEXT_MUTED,
    )

    out_path = OUT_DIR / "speed_progression.png"
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def chart_footprint_vs_hardware():
    fig, ax = plt.subplots(figsize=(8.0, 4.5), dpi=200)
    fig.subplots_adjust(left=0.23, right=0.95, top=0.79, bottom=0.18)

    models = [
        "Ergo-1.0-Compact\n(Candidate H-v2)",
        "antirez/ergo-gguf\n(Q3/Q4 GGUF)",
        "Amazon Ergo 1.0\n(Original BF16)",
    ]
    sizes_gb = [207.5, 368.1, 2215.7]
    hw_notes = [
        "1× 96 GB GPU + 176 GB RAM  @  21.05 tok/s",
        "512 GB unified memory system",
        "32× 80 GB datacenter GPUs (~2.56 TB VRAM)",
    ]
    colors = [COLOR_ACCENT, COLOR_ANTIREZ, COLOR_BF16]

    y = np.arange(len(models))
    bars = ax.barh(y, sizes_gb, height=0.52, color=colors, edgecolor="#E2E8F0", linewidth=0.5, zorder=3)

    ax.set_xlim(0, 2750)
    ax.set_xlabel("Model Weight Footprint (GB)", fontsize=9.5, fontweight="bold", color=TEXT_PRIMARY)
    ax.set_yticks(y)
    ax.set_yticklabels(models, fontsize=8.8, fontweight="bold", color=TEXT_PRIMARY)
    ax.xaxis.grid(True, linestyle="--", linewidth=0.6, color=GRID_COLOR, zorder=0)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    for i, (bar, gb, note) in enumerate(zip(bars, sizes_gb, hw_notes)):
        if i == 0:
            size_txt = f"{gb:,.1f} GB  (10.68× smaller)"
            txt_color = "#A7F3D0"
        elif i == 1:
            size_txt = f"{gb:,.1f} GB  (6.02× smaller)"
            txt_color = "#C7D2FE"
        else:
            size_txt = f"{gb:,.1f} GB  (1.00× baseline)"
            txt_color = TEXT_PRIMARY

        # Place label to the right of bar, or inside if bar is huge
        if i < 2:
            ax.text(
                gb + 35,
                bar.get_y() + bar.get_height() / 2 + 0.08,
                size_txt,
                ha="left",
                va="center",
                fontsize=8.6,
                fontweight="bold",
                color=txt_color,
            )
            ax.text(
                gb + 35,
                bar.get_y() + bar.get_height() / 2 - 0.14,
                note,
                ha="left",
                va="center",
                fontsize=7.6,
                color=TEXT_SECONDARY,
            )
        else:
            ax.text(
                gb - 45,
                bar.get_y() + bar.get_height() / 2 + 0.08,
                size_txt,
                ha="right",
                va="center",
                fontsize=8.6,
                fontweight="bold",
                color=TEXT_PRIMARY,
            )
            ax.text(
                gb - 45,
                bar.get_y() + bar.get_height() / 2 - 0.14,
                note,
                ha="right",
                va="center",
                fontsize=7.6,
                color="#CBD5E1",
            )

    fig.text(
        0.05,
        0.935,
        "Model Footprint & Hardware: 2.2 TB -> 207.5 GB (10.68× Smaller)",
        fontsize=12.0,
        fontweight="bold",
        color=TEXT_PRIMARY,
    )
    fig.text(
        0.05,
        0.885,
        "Non-uniform REAP + SPARE pruning & mixed IQ2_XXS / Q2_K / Q4_K / Q8_0 quantization",
        fontsize=8.3,
        color=TEXT_SECONDARY,
    )

    fig.text(
        0.05,
        0.03,
        "Ergo-1.0-Compact fits on a single workstation GPU (96 GB VRAM + 176 GB RAM) with 0 GB disk I/O and 90.2% std-benchmark retention.",
        fontsize=7.3,
        color=TEXT_MUTED,
    )

    out_path = OUT_DIR / "footprint_vs_hardware.png"
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def main():
    setup_rc()
    chart_benchmark_comparison()
    chart_speed_progression()
    chart_footprint_vs_hardware()
    for name in (
        "benchmark_comparison_416.png",
        "speed_progression.png",
        "footprint_vs_hardware.png",
    ):
        p = OUT_DIR / name
        size_kb = p.stat().st_size / 1024.0
        print(f"Generated {p} ({size_kb:.1f} KB)")


if __name__ == "__main__":
    main()
