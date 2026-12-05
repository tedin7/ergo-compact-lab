#!/usr/bin/env python3
"""Generate 28-second 1080p X/Twitter-native promo video for Ergo-1.0-Compact.

Pipes raw RGB24 frames directly from Pillow/NumPy into ffmpeg (zero temp PNGs).
"""

from __future__ import annotations

import math
import subprocess
import sys
from pathlib import Path
from typing import Callable

import numpy as np
from PIL import Image, ImageDraw, ImageFont

WIDTH = 1920
HEIGHT = 1080
FPS = 30
DURATION = 28.0
TOTAL_FRAMES = int(DURATION * FPS)  # 840 frames

OUT_DIR = Path(__file__).resolve().parent
OUT_MP4 = OUT_DIR / "ergo_compact_promo.mp4"

FONT_SANS_BOLD = "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"
FONT_SANS_REG = "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf"
FONT_MONO_REG = "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf"
FONT_MONO_BOLD = "/usr/share/fonts/truetype/liberation/LiberationMono-Bold.ttf"

# Dark-slate palette matching docs/charts/generate_charts.py
BG_HEX = "#0B1120"
CARD_HEX = "#0F172A"
PANEL_HEX = "#111A2E"
BORDER_HEX = "#1E293B"
BORDER_BRIGHT_HEX = "#334155"
EMERALD_HEX = "#10B981"
EMERALD_BRIGHT_HEX = "#34D399"
EMERALD_DARK_HEX = "#064E3B"
CYAN_HEX = "#38BDF8"
CYAN_DARK_HEX = "#0C4A6E"
AMBER_HEX = "#F59E0B"
AMBER_DARK_HEX = "#78350F"
RED_HEX = "#EF4444"
INDIGO_HEX = "#818CF8"
WHITE_HEX = "#F8FAFC"
SLATE_HEX = "#94A3B8"
MUTED_HEX = "#64748B"


def hex_rgb(h: str) -> tuple[int, int, int]:
    h = h.lstrip("#")
    return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))


def lerp_rgb(c1: tuple[int, int, int], c2: tuple[int, int, int], t: float) -> tuple[int, int, int]:
    t = max(0.0, min(1.0, t))
    return (
        int(c1[0] + (c2[0] - c1[0]) * t),
        int(c1[1] + (c2[1] - c1[1]) * t),
        int(c1[2] + (c2[2] - c1[2]) * t),
    )


def ease_out_cubic(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return 1.0 - (1.0 - t) ** 3


def clamp01(t: float) -> float:
    return max(0.0, min(1.0, t))


class Fonts:
    def __init__(self) -> None:
        self._cache: dict[tuple[str, int], ImageFont.FreeTypeFont] = {}

    def get(self, path: str, size: int) -> ImageFont.FreeTypeFont:
        key = (path, size)
        if key not in self._cache:
            self._cache[key] = ImageFont.truetype(path, size)
        return self._cache[key]


FONTS = Fonts()


def build_base_background() -> Image.Image:
    """Pre-render the #0B1120 background with subtle grid and corner glows."""
    bg_rgb = hex_rgb(BG_HEX)
    yy, xx = np.mgrid[0:HEIGHT, 0:WIDTH].astype(np.float32)

    # Subtle radial glow top-left (cyan) and bottom-right (emerald)
    d1 = np.sqrt((xx - 260.0) ** 2 + (yy - 160.0) ** 2)
    g1 = np.exp(-(d1 ** 2) / (2.0 * 480.0 ** 2)) * 0.10

    d2 = np.sqrt((xx - 1660.0) ** 2 + (yy - 920.0) ** 2)
    g2 = np.exp(-(d2 ** 2) / (2.0 * 520.0 ** 2)) * 0.09

    arr = np.zeros((HEIGHT, WIDTH, 3), dtype=np.float32)
    arr[:, :, 0] = bg_rgb[0] + g1 * 56.0 + g2 * 16.0
    arr[:, :, 1] = bg_rgb[1] + g1 * 189.0 + g2 * 185.0
    arr[:, :, 2] = bg_rgb[2] + g1 * 248.0 + g2 * 129.0

    # Subtle 64px grid lines
    grid_color = np.array([22.0, 33.0, 54.0], dtype=np.float32)
    arr[::64, :, :] = arr[::64, :, :] * 0.65 + grid_color * 0.35
    arr[:, ::64, :] = arr[:, ::64, :] * 0.65 + grid_color * 0.35

    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGB")


BASE_BG = build_base_background()
BASE_BG_NP = np.asarray(BASE_BG, dtype=np.float32)


def draw_rounded_box(
    draw: ImageDraw.ImageDraw,
    xy: tuple[int, int, int, int],
    radius: int,
    fill: tuple[int, int, int],
    outline: tuple[int, int, int] | None = None,
    width: int = 2,
) -> None:
    draw.rounded_rectangle(xy, radius=radius, fill=fill, outline=outline, width=width)


def text_size(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.FreeTypeFont) -> tuple[int, int]:
    bbox = draw.textbbox((0, 0), text, font=font)
    return bbox[2] - bbox[0], bbox[3] - bbox[1]


def draw_centered_text(
    draw: ImageDraw.ImageDraw,
    cx: int,
    y: int,
    text: str,
    font: ImageFont.FreeTypeFont,
    fill: tuple[int, int, int],
) -> None:
    w, _ = text_size(draw, text, font)
    draw.text((cx - w // 2, y), text, font=font, fill=fill)


def draw_pill(
    draw: ImageDraw.ImageDraw,
    cx: int,
    y: int,
    text: str,
    font: ImageFont.FreeTypeFont,
    fill: tuple[int, int, int],
    outline: tuple[int, int, int],
    text_color: tuple[int, int, int],
    pad_x: int = 26,
    pad_y: int = 10,
) -> tuple[int, int, int, int]:
    tw, th = text_size(draw, text, font)
    box = (cx - tw // 2 - pad_x, y, cx + tw // 2 + pad_x, y + th + pad_y * 2)
    draw_rounded_box(draw, box, radius=(th + pad_y * 2) // 2, fill=fill, outline=outline, width=2)
    draw.text((cx - tw // 2, y + pad_y - 2), text, font=font, fill=text_color)
    return box


# ---------------------------------------------------------------------------
# Scene 1 (0.0s - 5.5s): THE HOOK: 2.2 TB -> 207.49 GB (10.68x Smaller)
# ---------------------------------------------------------------------------
def render_scene_1(t_local: float) -> Image.Image:
    img = BASE_BG.copy()
    draw = ImageDraw.Draw(img)

    # Top pill & title
    draw_pill(
        draw,
        WIDTH // 2,
        84,
        "1.1T-PARAMETER MoE COMPRESSION",
        FONTS.get(FONT_SANS_BOLD, 20),
        fill=lerp_rgb(hex_rgb(BG_HEX), hex_rgb(CYAN_HEX), 0.16),
        outline=hex_rgb(CYAN_HEX),
        text_color=hex_rgb(CYAN_HEX),
        pad_x=24,
        pad_y=8,
    )

    draw_centered_text(
        draw,
        WIDTH // 2,
        142,
        "AMAZON ERGO 1.0 (1.1T MoE)",
        FONTS.get(FONT_SANS_BOLD, 56),
        hex_rgb(WHITE_HEX),
    )

    # Subtitle with emerald highlight on 207.49 GB GGUF (10.68x smaller)
    f_sub = FONTS.get(FONT_SANS_BOLD, 34)
    part1 = "2.2 TB BF16  ->  "
    part2 = "207.49 GB GGUF  (10.68x smaller)"
    w1, _ = text_size(draw, part1, f_sub)
    w2, _ = text_size(draw, part2, f_sub)
    sx = (WIDTH - (w1 + w2)) // 2
    draw.text((sx, 218), part1, font=f_sub, fill=hex_rgb(SLATE_HEX))
    draw.text((sx + w1, 218), part2, font=f_sub, fill=hex_rgb(EMERALD_BRIGHT_HEX))

    # Main comparison card
    card_x0, card_y0, card_x1, card_y1 = 96, 296, 1824, 900
    draw_rounded_box(
        draw,
        (card_x0, card_y0, card_x1, card_y1),
        radius=20,
        fill=hex_rgb(CARD_HEX),
        outline=hex_rgb(BORDER_BRIGHT_HEX),
        width=2,
    )

    rows = [
        {
            "name": "Amazon Ergo 1.0 BF16",
            "hw": "32x 80 GB datacenter GPUs",
            "gb": 2215.7,
            "gb_label": "2,215.7 GB",
            "bar_color": hex_rgb(MUTED_HEX),
            "bar_outline": hex_rgb(SLATE_HEX),
            "text_color": hex_rgb(WHITE_HEX),
            "delay": 0.15,
            "hero": False,
        },
        {
            "name": "antirez/ergo-gguf",
            "hw": "512 GB unified memory",
            "gb": 368.1,
            "gb_label": "368.1 GB",
            "bar_color": hex_rgb(INDIGO_HEX),
            "bar_outline": (165, 180, 252),
            "text_color": (199, 210, 254),
            "delay": 0.45,
            "hero": False,
        },
        {
            "name": "Ergo-1.0-Compact",
            "hw": "1x RTX PRO 6000 Blackwell 96 GB + 176 GB RAM",
            "gb": 207.49,
            "gb_label": "207.49 GB",
            "bar_color": hex_rgb(EMERALD_HEX),
            "bar_outline": hex_rgb(EMERALD_BRIGHT_HEX),
            "text_color": hex_rgb(EMERALD_BRIGHT_HEX),
            "delay": 0.75,
            "hero": True,
        },
    ]

    max_gb = 2215.7
    bar_x0 = 148
    max_bar_w = 1320
    row_y_starts = [332, 514, 696]
    row_h = 158

    for idx, row in enumerate(rows):
        ry = row_y_starts[idx]
        p = ease_out_cubic((t_local - row["delay"]) / 1.15)

        if row["hero"]:
            # Glowing emerald highlight container
            draw_rounded_box(
                draw,
                (124, ry - 14, 1796, ry + row_h - 4),
                radius=16,
                fill=lerp_rgb(hex_rgb(CARD_HEX), hex_rgb(EMERALD_HEX), 0.10),
                outline=hex_rgb(EMERALD_HEX),
                width=2,
            )

        # Row title + hardware tag
        f_name = FONTS.get(FONT_SANS_BOLD, 30 if not row["hero"] else 32)
        draw.text((bar_x0, ry + 4), row["name"], font=f_name, fill=row["text_color"])

        if row["hero"]:
            nw, _ = text_size(draw, row["name"], f_name)
            bx = bar_x0 + nw + 20
            f_badge = FONTS.get(FONT_SANS_BOLD, 20)
            bw, bh = text_size(draw, "10.68x SMALLER", f_badge)
            draw_rounded_box(
                draw,
                (bx, ry + 6, bx + bw + 24, ry + 6 + bh + 12),
                radius=14,
                fill=hex_rgb(EMERALD_DARK_HEX),
                outline=hex_rgb(EMERALD_BRIGHT_HEX),
                width=2,
            )
            draw.text((bx + 12, ry + 11), "10.68x SMALLER", font=f_badge, fill=hex_rgb(EMERALD_BRIGHT_HEX))

        f_hw = FONTS.get(FONT_SANS_REG, 24)
        hw_w, _ = text_size(draw, row["hw"], f_hw)
        hw_color = hex_rgb(EMERALD_BRIGHT_HEX) if row["hero"] else hex_rgb(SLATE_HEX)
        draw.text((1768 - hw_w, ry + 8), row["hw"], font=f_hw, fill=hw_color)

        # Bar track
        by0 = ry + 58
        by1 = ry + 118
        draw_rounded_box(
            draw,
            (bar_x0, by0, bar_x0 + max_bar_w, by1),
            radius=10,
            fill=hex_rgb(PANEL_HEX),
            outline=hex_rgb(BORDER_HEX),
            width=1,
        )

        # Animated bar: hero row starts from full width and shrinks to 207.49 GB!
        target_w = int(max_bar_w * (row["gb"] / max_gb))
        if row["hero"]:
            # Shrink from BF16 width down to 207.49 GB for dramatic hook!
            cur_w = int(max_bar_w - (max_bar_w - target_w) * p)
        else:
            cur_w = int(target_w * p)

        if cur_w > 8:
            draw_rounded_box(
                draw,
                (bar_x0, by0, bar_x0 + cur_w, by1),
                radius=10,
                fill=row["bar_color"],
                outline=row["bar_outline"],
                width=2,
            )

        # Value label right next to bar (or right-aligned if bar is full width)
        f_val = FONTS.get(FONT_MONO_BOLD, 32)
        vw, vh = text_size(draw, row["gb_label"], f_val)
        vx = min(bar_x0 + cur_w + 22, 1768 - vw)
        if row["gb"] == max_gb:
            vx = 1768 - vw
        draw.text((vx, by0 + (60 - vh) // 2 - 2), row["gb_label"], font=f_val, fill=row["text_color"])

    # Footer
    draw_centered_text(
        draw,
        WIDTH // 2,
        938,
        "Fits on a single workstation GPU + system RAM — zero datacenter cluster required.",
        FONTS.get(FONT_SANS_REG, 26),
        hex_rgb(SLATE_HEX),
    )

    return img


# ---------------------------------------------------------------------------
# Scene 2 (5.5s - 14.0s): REAL-TIME SPLIT-SCREEN TOKEN RACE (0.45 vs 21.05 tok/s)
# ---------------------------------------------------------------------------
LRU_CODE_TOKENS: list[tuple[str, str]] = [
    ("from", "kw"), (" ", "p"), ("collections", "p"), (" ", "p"), ("import", "kw"), (" ", "p"), ("OrderedDict", "cls"), ("\n\n", "p"),
    ("class", "kw"), (" ", "p"), ("LRUCache", "cls"), (":", "p"), ("\n", "p"),
    ("    ", "p"), ('"""O(1) LRU cache."""', "str"), ("\n", "p"),
    ("    ", "p"), ("def", "kw"), (" ", "p"), ("__init__", "fn"), ("(", "p"), ("self", "self"), (", ", "p"), ("cap", "p"), (": ", "p"), ("int", "cls"), ("):", "p"), ("\n", "p"),
    ("        ", "p"), ("self", "self"), (".", "p"), ("cap", "p"), (" = ", "p"), ("cap", "p"), ("\n", "p"),
    ("        ", "p"), ("self", "self"), (".", "p"), ("cache", "p"), (" = ", "p"), ("OrderedDict", "cls"), ("()", "p"), ("\n\n", "p"),
    ("    ", "p"), ("def", "kw"), (" ", "p"), ("get", "fn"), ("(", "p"), ("self", "self"), (", ", "p"), ("key", "p"), (": ", "p"), ("str", "cls"), (") -> ", "p"), ("int", "cls"), (":", "p"), ("\n", "p"),
    ("        ", "p"), ("if", "kw"), (" ", "p"), ("key", "p"), (" ", "p"), ("not", "kw"), (" ", "p"), ("in", "kw"), (" ", "p"), ("self", "self"), (".", "p"), ("cache", "p"), (":", "p"), ("\n", "p"),
    ("            ", "p"), ("return", "kw"), (" ", "p"), ("-1", "num"), ("\n", "p"),
    ("        ", "p"), ("self", "self"), (".", "p"), ("cache", "p"), (".", "p"), ("move_to_end", "fn"), ("(", "p"), ("key", "p"), (")", "p"), ("\n", "p"),
    ("        ", "p"), ("return", "kw"), (" ", "p"), ("self", "self"), (".", "p"), ("cache", "p"), ("[", "p"), ("key", "p"), ("]", "p"), ("\n\n", "p"),
    ("    ", "p"), ("def", "kw"), (" ", "p"), ("put", "fn"), ("(", "p"), ("self", "self"), (", ", "p"), ("key", "p"), (": ", "p"), ("str", "cls"), (", ", "p"), ("val", "p"), (": ", "p"), ("int", "cls"), (") -> ", "p"), ("None", "kw"), (":", "p"), ("\n", "p"),
    ("        ", "p"), ("if", "kw"), (" ", "p"), ("key", "p"), (" ", "p"), ("in", "kw"), (" ", "p"), ("self", "self"), (".", "p"), ("cache", "p"), (":", "p"), ("\n", "p"),
    ("            ", "p"), ("self", "self"), (".", "p"), ("cache", "p"), (".", "p"), ("move_to_end", "fn"), ("(", "p"), ("key", "p"), (")", "p"), ("\n", "p"),
    ("        ", "p"), ("elif", "kw"), (" ", "p"), ("len", "fn"), ("(", "p"), ("self", "self"), (".", "p"), ("cache", "p"), (") >= ", "p"), ("self", "self"), (".", "p"), ("cap", "p"), (":", "p"), ("\n", "p"),
    ("            ", "p"), ("self", "self"), (".", "p"), ("cache", "p"), (".", "p"), ("popitem", "fn"), ("(", "p"), ("last", "p"), ("=", "p"), ("False", "kw"), (")", "p"), ("\n", "p"),
    ("        ", "p"), ("self", "self"), (".", "p"), ("cache", "p"), ("[", "p"), ("key", "p"), ("] = ", "p"), ("val", "p"), ("\n", "p"),
]

# Non-whitespace token indices so token counter reflects real semantic tokens
SEMANTIC_TOKEN_INDICES = [
    i for i, (tok, _) in enumerate(LRU_CODE_TOKENS) if tok.strip() != ""
]

SYNTAX_COLORS = {
    "kw": hex_rgb(CYAN_HEX),
    "cls": (253, 224, 71),
    "fn": (147, 197, 253),
    "self": hex_rgb(INDIGO_HEX),
    "str": hex_rgb(EMERALD_BRIGHT_HEX),
    "cmt": hex_rgb(MUTED_HEX),
    "num": hex_rgb(AMBER_HEX),
    "p": hex_rgb(WHITE_HEX),
}


def draw_terminal_code(
    draw: ImageDraw.ImageDraw,
    x0: int,
    y0: int,
    max_semantic_tokens: int,
    font: ImageFont.FreeTypeFont,
    cursor_on: bool,
    cursor_color: tuple[int, int, int],
) -> None:
    if max_semantic_tokens <= 0:
        if cursor_on:
            draw.rectangle((x0, y0 + 2, x0 + 13, y0 + 24), fill=cursor_color)
        return

    if max_semantic_tokens >= len(SEMANTIC_TOKEN_INDICES):
        last_idx = len(LRU_CODE_TOKENS) - 1
    else:
        last_idx = SEMANTIC_TOKEN_INDICES[max_semantic_tokens - 1]

    cx = x0
    cy = y0
    line_h = 23
    char_w = 12  # LiberationMono 20px advance

    for tok, kind in LRU_CODE_TOKENS[: last_idx + 1]:
        color = SYNTAX_COLORS.get(kind, hex_rgb(WHITE_HEX))
        for ch in tok:
            if ch == "\n":
                cx = x0
                cy += line_h
            else:
                draw.text((cx, cy), ch, font=font, fill=color)
                cx += char_w

    if cursor_on:
        draw.rectangle((cx + 2, cy + 2, cx + 14, cy + 23), fill=cursor_color)


def render_scene_2(t_local: float) -> Image.Image:
    img = BASE_BG.copy()
    draw = ImageDraw.Draw(img)

    # Header
    draw_centered_text(
        draw,
        WIDTH // 2,
        82,
        "100% LOSSLESS BIT-EXACT DECODE — REAL-TIME PACE",
        FONTS.get(FONT_SANS_BOLD, 42),
        hex_rgb(WHITE_HEX),
    )

    draw_pill(
        draw,
        WIDTH // 2,
        142,
        "1x RTX PRO 6000 (96 GB) + 176 GB RAM  |  0 GB DISK I/O",
        FONTS.get(FONT_SANS_BOLD, 22),
        fill=lerp_rgb(hex_rgb(BG_HEX), hex_rgb(CYAN_HEX), 0.14),
        outline=hex_rgb(CYAN_HEX),
        text_color=hex_rgb(CYAN_HEX),
        pad_x=28,
        pad_y=8,
    )

    # Terminal windows geometry
    win_y0, win_y1 = 212, 868
    left_x0, left_x1 = 96, 936
    right_x0, right_x1 = 984, 1824

    cursor_on = int(t_local * 2.5) % 2 == 0
    f_code = FONTS.get(FONT_MONO_REG, 20)
    f_title = FONTS.get(FONT_MONO_BOLD, 20)
    f_badge = FONTS.get(FONT_SANS_BOLD, 20)
    f_cnt = FONTS.get(FONT_MONO_BOLD, 28)

    # --- LEFT TERMINAL (Baseline 0.45 tok/s) ---
    draw_rounded_box(
        draw,
        (left_x0, win_y0, left_x1, win_y1),
        radius=16,
        fill=hex_rgb(CARD_HEX),
        outline=hex_rgb(AMBER_HEX),
        width=2,
    )
    # Title bar
    draw_rounded_box(
        draw,
        (left_x0, win_y0, left_x1, win_y0 + 52),
        radius=16,
        fill=hex_rgb(PANEL_HEX),
        outline=None,
    )
    draw.rectangle((left_x0, win_y0 + 36, left_x1, win_y0 + 52), fill=hex_rgb(PANEL_HEX))
    draw.line((left_x0, win_y0 + 52, left_x1, win_y0 + 52), fill=hex_rgb(BORDER_HEX), width=2)

    for i, dot_c in enumerate([hex_rgb(RED_HEX), hex_rgb(AMBER_HEX), hex_rgb(EMERALD_HEX)]):
        dx = left_x0 + 24 + i * 24
        dy = win_y0 + 26
        draw.ellipse((dx - 7, dy - 7, dx + 7, dy + 7), fill=dot_c)

    draw.text((left_x0 + 104, win_y0 + 14), "ds4-baseline (cudaMallocManaged)", font=f_title, fill=hex_rgb(SLATE_HEX))

    l_badge_txt = "Baseline: 0.45 tok/s"
    lbw, lbh = text_size(draw, l_badge_txt, f_badge)
    draw_rounded_box(
        draw,
        (left_x1 - lbw - 36, win_y0 + 9, left_x1 - 14, win_y0 + 43),
        radius=12,
        fill=hex_rgb(AMBER_DARK_HEX),
        outline=hex_rgb(AMBER_HEX),
        width=2,
    )
    draw.text((left_x1 - lbw - 25, win_y0 + 14), l_badge_txt, font=f_badge, fill=hex_rgb(AMBER_HEX))

    # Token counter bar
    left_tokens = min(len(SEMANTIC_TOKEN_INDICES), int(t_local * 0.45))
    draw.text(
        (left_x0 + 28, win_y0 + 70),
        f"Tokens: {left_tokens:3d}   |   Elapsed: {t_local:4.1f}s",
        font=f_cnt,
        fill=hex_rgb(AMBER_HEX),
    )
    draw.line((left_x0 + 24, win_y0 + 114, left_x1 - 24, win_y0 + 114), fill=hex_rgb(BORDER_HEX), width=1)

    draw_terminal_code(
        draw,
        left_x0 + 28,
        win_y0 + 132,
        left_tokens,
        f_code,
        cursor_on,
        hex_rgb(AMBER_HEX),
    )

    # Left footer inside window
    draw.line((left_x0, win_y1 - 46, left_x1, win_y1 - 46), fill=hex_rgb(BORDER_HEX), width=1)
    draw.text(
        (left_x0 + 24, win_y1 - 34),
        "cudaMallocManaged thrashing | 0.45 tok/s measured",
        font=FONTS.get(FONT_MONO_REG, 18),
        fill=hex_rgb(MUTED_HEX),
    )

    # --- RIGHT TERMINAL (OPT11 21.05 tok/s - 46.8x) ---
    draw_rounded_box(
        draw,
        (right_x0, win_y0, right_x1, win_y1),
        radius=16,
        fill=hex_rgb(CARD_HEX),
        outline=hex_rgb(EMERALD_HEX),
        width=3,
    )
    draw_rounded_box(
        draw,
        (right_x0, win_y0, right_x1, win_y0 + 52),
        radius=16,
        fill=hex_rgb(PANEL_HEX),
        outline=None,
    )
    draw.rectangle((right_x0, win_y0 + 36, right_x1, win_y0 + 52), fill=hex_rgb(PANEL_HEX))
    draw.line((right_x0, win_y0 + 52, right_x1, win_y0 + 52), fill=hex_rgb(EMERALD_HEX), width=2)

    for i, dot_c in enumerate([hex_rgb(RED_HEX), hex_rgb(AMBER_HEX), hex_rgb(EMERALD_HEX)]):
        dx = right_x0 + 24 + i * 24
        dy = win_y0 + 26
        draw.ellipse((dx - 7, dy - 7, dx + 7, dy + 7), fill=dot_c)

    draw.text((right_x0 + 104, win_y0 + 14), "ds4-opt11-cuda", font=f_title, fill=hex_rgb(EMERALD_BRIGHT_HEX))

    r_badge_txt = "OPT11 Lossless: 21.05 tok/s (46.8x)"
    rbw, _ = text_size(draw, r_badge_txt, f_badge)
    draw_rounded_box(
        draw,
        (right_x1 - rbw - 36, win_y0 + 9, right_x1 - 14, win_y0 + 43),
        radius=12,
        fill=hex_rgb(EMERALD_DARK_HEX),
        outline=hex_rgb(EMERALD_BRIGHT_HEX),
        width=2,
    )
    draw.text((right_x1 - rbw - 25, win_y0 + 14), r_badge_txt, font=f_badge, fill=hex_rgb(EMERALD_BRIGHT_HEX))

    right_tokens_counter = int(t_local * 21.05)
    right_tokens_render = min(len(SEMANTIC_TOKEN_INDICES), right_tokens_counter)
    draw.text(
        (right_x0 + 28, win_y0 + 70),
        f"Tokens: {right_tokens_counter:3d}   |   Elapsed: {t_local:4.1f}s",
        font=f_cnt,
        fill=hex_rgb(EMERALD_BRIGHT_HEX),
    )
    draw.line((right_x0 + 24, win_y0 + 114, right_x1 - 24, win_y0 + 114), fill=hex_rgb(BORDER_HEX), width=1)

    draw_terminal_code(
        draw,
        right_x0 + 28,
        win_y0 + 132,
        right_tokens_render,
        f_code,
        cursor_on,
        hex_rgb(EMERALD_BRIGHT_HEX),
    )

    draw.line((right_x0, win_y1 - 46, right_x1, win_y1 - 46), fill=hex_rgb(BORDER_HEX), width=1)
    draw.text(
        (right_x0 + 24, win_y1 - 34),
        "100% bit-exact vs baseline | 46.8x speedup",
        font=FONTS.get(FONT_MONO_REG, 18),
        fill=hex_rgb(EMERALD_BRIGHT_HEX),
    )

    # Telemetry pill bar below windows
    draw_pill(
        draw,
        WIDTH // 2,
        888,
        "VRAM: 4,286 slots  |  L2 Pinned RAM: 154 GiB  |  PCIe Gen5: 56.6 GB/s  |  L+1 Lookahead",
        FONTS.get(FONT_MONO_BOLD, 21),
        fill=hex_rgb(CARD_HEX),
        outline=hex_rgb(EMERALD_HEX),
        text_color=hex_rgb(WHITE_HEX),
        pad_x=32,
        pad_y=10,
    )

    # Honest transparency footer
    draw_centered_text(
        draw,
        WIDTH // 2,
        958,
        "Simulated at measured speeds (0.45 vs 21.05 tok/s)",
        FONTS.get(FONT_SANS_REG, 20),
        hex_rgb(MUTED_HEX),
    )

    return img


# ---------------------------------------------------------------------------
# Scene 3 (14.0s - 21.5s): 416 PAIRED BENCHMARKS VS 2.2 TB BF16
# ---------------------------------------------------------------------------
def render_scene_3(t_local: float) -> Image.Image:
    img = BASE_BG.copy()
    draw = ImageDraw.Draw(img)

    draw_centered_text(
        draw,
        WIDTH // 2,
        82,
        "416 PAIRED HEAD-TO-HEAD BENCHMARKS vs 2.2 TB BF16",
        FONTS.get(FONT_SANS_BOLD, 40),
        hex_rgb(WHITE_HEX),
    )

    draw_pill(
        draw,
        WIDTH // 2,
        142,
        "temp=0.0, alpha=0.00 lossless  |  Zero cherry-picking",
        FONTS.get(FONT_SANS_BOLD, 22),
        fill=lerp_rgb(hex_rgb(BG_HEX), hex_rgb(CYAN_HEX), 0.14),
        outline=hex_rgb(CYAN_HEX),
        text_color=hex_rgb(CYAN_HEX),
        pad_x=28,
        pad_y=8,
    )

    # Main chart card
    card_x0, card_y0, card_x1, card_y1 = 96, 212, 1824, 872
    draw_rounded_box(
        draw,
        (card_x0, card_y0, card_x1, card_y1),
        radius=20,
        fill=hex_rgb(CARD_HEX),
        outline=hex_rgb(BORDER_BRIGHT_HEX),
        width=2,
    )

    # Legend at top of card
    f_leg = FONTS.get(FONT_SANS_BOLD, 22)
    draw.rectangle((160, 240, 186, 266), fill=hex_rgb(MUTED_HEX), outline=hex_rgb(SLATE_HEX), width=2)
    draw.text((200, 240), "Amazon Ergo 1.0 BF16 (2,215.7 GB)", font=f_leg, fill=hex_rgb(SLATE_HEX))

    draw.rectangle((720, 240, 746, 266), fill=hex_rgb(CYAN_HEX), outline=(125, 211, 252), width=2)
    draw.text((760, 240), "Ergo-1.0-Compact (207.49 GB, 10.68x smaller)", font=f_leg, fill=hex_rgb(WHITE_HEX))

    # Plot area
    plot_x0, plot_x1 = 190, 1760
    plot_y0, plot_y1 = 310, 730  # height = 420px for 0..100%
    plot_h = plot_y1 - plot_y0

    f_axis = FONTS.get(FONT_MONO_REG, 19)
    for pct in [0, 25, 50, 75, 100]:
        gy = plot_y1 - int(plot_h * (pct / 100.0))
        draw.line((plot_x0, gy, plot_x1, gy), fill=hex_rgb(BORDER_HEX), width=2 if pct == 0 else 1)
        lbl = f"{pct}%"
        lw, lh = text_size(draw, lbl, f_axis)
        draw.text((plot_x0 - lw - 16, gy - lh // 2), lbl, font=f_axis, fill=hex_rgb(MUTED_HEX))

    suites = [
        ("HumanEval (164)", 95.7, 86.6, "90.5% ret."),
        ("GSM8K (100)", 95.0, 87.0, "91.6% ret."),
        ("MMLU-Pro (100)", 76.0, 67.0, "88.2% ret."),
        ("Level-2 QA (52)", 90.4, 88.5, "97.9% ret."),
    ]

    p = ease_out_cubic((t_local - 0.15) / 1.4)
    group_w = (plot_x1 - plot_x0) // len(suites)
    bar_w = 112
    bar_gap = 18

    f_val = FONTS.get(FONT_MONO_BOLD, 24)
    f_suite = FONTS.get(FONT_SANS_BOLD, 24)
    f_ret = FONTS.get(FONT_SANS_BOLD, 20)

    for idx, (name, bf16, compact, ret_str) in enumerate(suites):
        cx = plot_x0 + group_w * idx + group_w // 2
        b1_x0 = cx - bar_gap // 2 - bar_w
        b1_x1 = b1_x0 + bar_w
        b2_x0 = cx + bar_gap // 2
        b2_x1 = b2_x0 + bar_w

        h1 = int(plot_h * (bf16 * p / 100.0))
        h2 = int(plot_h * (compact * p / 100.0))

        if h1 > 2:
            draw_rounded_box(
                draw,
                (b1_x0, plot_y1 - h1, b1_x1, plot_y1),
                radius=8,
                fill=hex_rgb(MUTED_HEX),
                outline=hex_rgb(SLATE_HEX),
                width=2,
            )
        if h2 > 2:
            draw_rounded_box(
                draw,
                (b2_x0, plot_y1 - h2, b2_x1, plot_y1),
                radius=8,
                fill=hex_rgb(CYAN_HEX),
                outline=(186, 230, 253),
                width=2,
            )

        # Score labels above bars
        s1 = f"{bf16 * p:.1f}%"
        s2 = f"{compact * p:.1f}%"
        w1, _ = text_size(draw, s1, f_val)
        w2, _ = text_size(draw, s2, f_val)
        draw.text((b1_x0 + (bar_w - w1) // 2, plot_y1 - h1 - 34), s1, font=f_val, fill=hex_rgb(SLATE_HEX))
        draw.text((b2_x0 + (bar_w - w2) // 2, plot_y1 - h2 - 34), s2, font=f_val, fill=hex_rgb(WHITE_HEX))

        # Suite name below X axis
        draw_centered_text(draw, cx, plot_y1 + 18, name, f_suite, hex_rgb(WHITE_HEX))

        # Retention pill below suite name
        draw_pill(
            draw,
            cx,
            plot_y1 + 58,
            ret_str,
            f_ret,
            fill=hex_rgb(EMERALD_DARK_HEX),
            outline=hex_rgb(EMERALD_HEX),
            text_color=hex_rgb(EMERALD_BRIGHT_HEX),
            pad_x=20,
            pad_y=6,
        )

    # Bottom highlight pill
    draw_pill(
        draw,
        WIDTH // 2,
        900,
        "Standard-364: 90.2% of BF16 capability at 10.68x smaller footprint (-8.8 pp)",
        FONTS.get(FONT_SANS_BOLD, 28),
        fill=lerp_rgb(hex_rgb(BG_HEX), hex_rgb(EMERALD_HEX), 0.16),
        outline=hex_rgb(EMERALD_BRIGHT_HEX),
        text_color=hex_rgb(WHITE_HEX),
        pad_x=38,
        pad_y=14,
    )

    return img


# ---------------------------------------------------------------------------
# Scene 4 (21.5s - 28.0s): OPEN WEIGHTS, CODE & UPSTREAM PRs
# ---------------------------------------------------------------------------
def render_scene_4(t_local: float) -> Image.Image:
    img = BASE_BG.copy()
    draw = ImageDraw.Draw(img)

    draw_centered_text(
        draw,
        WIDTH // 2,
        92,
        "OPEN WEIGHTS. OPEN CODE. UPSTREAM PRs.",
        FONTS.get(FONT_SANS_BOLD, 50),
        hex_rgb(WHITE_HEX),
    )

    draw_centered_text(
        draw,
        WIDTH // 2,
        164,
        "Download the 10-shard GGUF, reproduce all 416 evals, or inspect the CUDA engine PRs.",
        FONTS.get(FONT_SANS_REG, 25),
        hex_rgb(SLATE_HEX),
    )

    rows = [
        (
            "HUGGING FACE  (10-shard GGUF, 207.49 GB)",
            "huggingface.co/Tomd7/Ergo-1.0-Compact-GGUF",
            hex_rgb(EMERALD_HEX),
            hex_rgb(EMERALD_BRIGHT_HEX),
        ),
        (
            "CODE & 416 EVALS",
            "github.com/tedin7/ergo-compact-lab",
            hex_rgb(CYAN_HEX),
            hex_rgb(CYAN_HEX),
        ),
        (
            "llama.cpp PR  (per-layer MoE)",
            "ggml-org/llama.cpp#33735",
            hex_rgb(INDIGO_HEX),
            (199, 210, 254),
        ),
        (
            "ds4 CUDA ENGINE PRs  (46.8x speedup)",
            "antirez/ds4#1390 & #1391",
            hex_rgb(AMBER_HEX),
            hex_rgb(AMBER_HEX),
        ),
    ]

    pill_x0, pill_x1 = 156, 1764
    start_y = 240
    pill_h = 134
    gap = 24

    f_tag = FONTS.get(FONT_SANS_BOLD, 21)
    f_url = FONTS.get(FONT_MONO_BOLD, 32)

    for idx, (tag, url, border_c, tag_c) in enumerate(rows):
        p = ease_out_cubic((t_local - idx * 0.16) / 0.70)
        y_off = int((1.0 - p) * 32)
        y0 = start_y + idx * (pill_h + gap) + y_off
        y1 = y0 + pill_h

        fill_c = lerp_rgb(hex_rgb(CARD_HEX), border_c, 0.08 * p)
        draw_rounded_box(
            draw,
            (pill_x0, y0, pill_x1, y1),
            radius=20,
            fill=fill_c,
            outline=lerp_rgb(hex_rgb(BORDER_HEX), border_c, p),
            width=2,
        )

        # Left accent bar inside pill
        draw_rounded_box(
            draw,
            (pill_x0 + 18, y0 + 22, pill_x0 + 28, y1 - 22),
            radius=5,
            fill=border_c,
            outline=None,
        )

        draw.text((pill_x0 + 54, y0 + 24), tag, font=f_tag, fill=tag_c)
        draw.text((pill_x0 + 54, y0 + 62), url, font=f_url, fill=hex_rgb(WHITE_HEX))

    draw_centered_text(
        draw,
        WIDTH // 2,
        920,
        "Amazon Ergo Open-Weights License  |  @tedin777",
        FONTS.get(FONT_SANS_BOLD, 26),
        hex_rgb(SLATE_HEX),
    )

    return img


SCENES: list[tuple[float, float, Callable[[float], Image.Image]]] = [
    (0.0, 5.5, render_scene_1),
    (5.5, 14.0, render_scene_2),
    (14.0, 21.5, render_scene_3),
    (21.5, 28.0, render_scene_4),
]

FADE_SEC = 0.35


def render_frame_rgb(t: float) -> bytes:
    """Render frame at timestamp t with smooth cross-fades between scenes."""
    active_idx = len(SCENES) - 1
    for i, (s0, s1, _) in enumerate(SCENES):
        if s0 <= t < s1:
            active_idx = i
            break

    s0, s1, fn = SCENES[active_idx]
    img = fn(t - s0)

    # Cross-fade into next scene during last FADE_SEC of current scene
    if active_idx < len(SCENES) - 1 and (s1 - t) < FADE_SEC:
        next_s0, _, next_fn = SCENES[active_idx + 1]
        alpha = clamp01(1.0 - (s1 - t) / FADE_SEC)
        # Smoothstep for buttery cross-dissolve
        alpha = alpha * alpha * (3.0 - 2.0 * alpha)
        img_next = next_fn(max(0.0, t - next_s0))
        a1 = np.asarray(img, dtype=np.float32)
        a2 = np.asarray(img_next, dtype=np.float32)
        blended = np.clip(a1 * (1.0 - alpha) + a2 * alpha, 0, 255).astype(np.uint8)
        return blended.tobytes()

    # Subtle fade-in at 0.0s and fade-out at 28.0s
    if t < 0.25:
        alpha = clamp01(t / 0.25)
        a1 = np.asarray(img, dtype=np.float32)
        blended = np.clip(BASE_BG_NP * (1.0 - alpha) + a1 * alpha, 0, 255).astype(np.uint8)
        return blended.tobytes()

    if t > DURATION - 0.35:
        alpha = clamp01((DURATION - t) / 0.35)
        a1 = np.asarray(img, dtype=np.float32)
        blended = np.clip(BASE_BG_NP * (1.0 - alpha) + a1 * alpha, 0, 255).astype(np.uint8)
        return blended.tobytes()

    return img.tobytes()


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg",
        "-y",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{WIDTH}x{HEIGHT}",
        "-r",
        str(FPS),
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-preset",
        "medium",
        "-crf",
        "18",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(OUT_MP4),
    ]

    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None

    for frame_idx in range(TOTAL_FRAMES):
        t = frame_idx / FPS
        proc.stdin.write(render_frame_rgb(t))

    proc.stdin.close()
    _, stderr_bytes = proc.communicate()
    if proc.returncode != 0:
        sys.stderr.write(stderr_bytes.decode("utf-8", errors="replace"))
        return proc.returncode

    print(f"Generated {OUT_MP4} ({TOTAL_FRAMES} frames @ {FPS} fps)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
