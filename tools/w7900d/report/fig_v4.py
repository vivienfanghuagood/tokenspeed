# Copyright (c) 2026 LightSeek Foundation
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
"""fig_v4.py DATA -- the report's headline chart: single-user decode tok/s per engine at 4K and 16K prompts, same
card, from competitors/divset.tsv. Writes DATA/fig_decode_engines.svg (English) and .zh.svg (Chinese).
"""

import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
matplotlib.rcParams["svg.hashsalt"] = (
    "w7900d-fig-v4"  # fixed element ids, so a regen gives the same file
)
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402

DATA = Path(sys.argv[1])
rows = list(csv.DictReader(open(DATA / "competitors/divset.tsv"), delimiter="\t"))
rows = [r for r in rows if "previous build" not in r["engine"]]

TEXT = {
    "en": (
        "Single-user decode speed, same GPU (Radeon PRO W7900D)",
        "decode tokens/s",
        "4K-token prompts",
        "16K-token prompts",
        "All engines run with speculative decoding on, each at its own best setting.",
    ),
    "zh": (
        "单用户解码速度，同一张显卡（Radeon PRO W7900D）",
        "解码 token/s",
        "4K token 提示词",
        "16K token 提示词",
        "所有引擎都开启投机解码，各用自己的最佳设置。",
    ),
}
# Ours saturated, every other engine muted (same hue, lighter step), so the eye lands on our bars first.
BLUE, ORANGE = "#257de0", "#f47230"
BLUE_M, ORANGE_M = "#9dc8f7", "#f9b996"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
installed = {f.name for f in font_manager.fontManager.ttflist}


def is_ours(r):
    return r["engine"].startswith("tokenspeed, final candidate")


def label(r, lang):
    """Engine names as in the report's tables."""
    e, q = r["engine"], r["quant"].split()[0]
    if is_ours(r):
        return (
            "tokenspeed (this report) · MXFP4 + int4/int8"
            if lang == "en"
            else "tokenspeed（本文）· MXFP4 + 4/8 位整数"
        )
    if e.lower().startswith("tokenspeed upstream"):
        return (
            "upstream tokenspeed · MXFP4" if lang == "en" else "上游 tokenspeed · MXFP4"
        )
    if e.startswith("Strata upstream"):
        return f"Strata (official) · {q}" if lang == "en" else f"Strata 官方版 · {q}"
    return f"{e.split(' (')[0]} · {q}"


for lang in ("en", "zh"):
    fonts = ["Lato"] + (
        ["Noto Sans CJK SC", "Noto Sans CJK JP"] if lang == "zh" else []
    )
    plt.rcParams.update(
        {
            "font.family": [f for f in fonts if f in installed] or ["DejaVu Sans"],
            "font.size": 9,
            "svg.fonttype": "path",
        }
    )
    rs = sorted(rows, key=lambda r: float(r["decode_4096"]))
    fig, ax = plt.subplots(figsize=(7.4, 4.6))
    h = 0.36
    for i, r in enumerate(rs):
        a, b = float(r["decode_4096"]), float(r["decode_16384"])
        c4, c16 = (BLUE, ORANGE) if is_ours(r) else (BLUE_M, ORANGE_M)
        for y, v, c in ((i + h / 2 + 0.02, a, c4), (i - h / 2 - 0.02, b, c16)):
            ax.barh(y, v, h, color=c, edgecolor="white", linewidth=1)
            ax.text(
                v + 3,
                y,
                f"{v:.0f}",
                va="center",
                fontsize=7.5,
                color=INK,
                fontweight="bold" if is_ours(r) else "normal",
            )
    ax.set_yticks(range(len(rs)), [label(r, lang) for r in rs], color=INK)
    t, xl, l4, l16, foot = TEXT[lang]
    ax.set_xlabel(xl, color=INK2)
    ax.set_title(t, loc="left", fontsize=10.5, color=INK, pad=10)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color("#999999")
    ax.tick_params(axis="y", length=0)
    ax.tick_params(axis="x", colors=INK2)
    ax.set_xlim(0, max(float(r["decode_4096"]) for r in rs) * 1.12)
    ax.legend(
        [
            plt.Rectangle((0, 0), 1, 1, color=BLUE),
            plt.Rectangle((0, 0), 1, 1, color=ORANGE),
        ],
        [l4, l16],
        frameon=False,
        loc="lower right",
        fontsize=8.5,
    )
    fig.text(0.01, 0.01, foot, fontsize=7.5, color=INK2, ha="left", va="bottom")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    out = DATA / (
        "fig_decode_engines.svg" if lang == "en" else "fig_decode_engines.zh.svg"
    )
    fig.savefig(out, metadata={"Date": None})
    # matplotlib leaves trailing spaces in path data; strip them so the file matches the repository's formatter.
    out.write_text("\n".join(line.rstrip() for line in out.read_text().split("\n")))
    print(out)
