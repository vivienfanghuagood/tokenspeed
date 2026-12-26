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

"""Figures for docs/w7900d-technical-report*.md from the kernel profiles in docs/w7900d-data.

usage: figures.py DATA_DIR

Writes DATA_DIR/fig_step_breakdown.png: GPU time per decode step by kernel group, upstream path vs this branch, and
DATA_DIR/fig_decode_step.png: one decode step of this branch as a timeline of kernel groups in execution order.
"""

import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

GROUPS = [
    (
        "MoE experts + router",
        r"moe|route_kernel|fused_moe|expert|softmax_topk|topk_softmax|_stage[12]|warpMergeSortTopK|bitonicSortKV"
        r"|softmax_warp|mm_mxfp4_decode_quantize|fused_gate_sigmoid|quantize_a8",
    ),
    (
        "dense GEMV/GEMM (projections, heads)",
        r"w4v|w4a8|w8a8|w8_decode|bf16m|Cijk|gemv|_fwd_folded|matmul|mm_kernel",
    ),
    (
        "hyper-connections",
        r"hc3|hc_mix|hyperconnection|projection_epilogue|mix_epilogue|_combine|combine_norm|Cijk_SB",
    ),
    (
        "GDN linear attention",
        r"gdn|conv1d|rmsnorm_gated|l2norm|retained|chunk_|fused_gdn|recurrent",
    ),
    ("sparse attention + drafter attention", r"qsa|sel3|dsa|_dattn|gqa|attention|attn"),
]
COLORS = ["#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B3", "#9a9a9a"]


def load(path):
    head = Path(path).read_text().splitlines()[0]
    steps = float(re.search(r"steps ([\d.]+)", head).group(1))
    rows = []
    for line in Path(path).read_text().splitlines()[1:]:
        m = re.match(r"\s+([\d.]+) ms\s+[\d.]+% n=\s*\d+ avg=\s*[\d.]+us\s+(.+)$", line)
        if m:
            rows.append((float(m.group(1)), m.group(2)))
    out = [0.0] * (len(GROUPS) + 1)
    for ms, name in rows:
        for i, (_, rx) in enumerate(GROUPS):
            if re.search(rx, name):
                out[i] += ms / steps
                break
        else:
            out[-1] += ms / steps
    return out


data = Path(sys.argv[1])
labels = [g[0] for g in GROUPS] + ["other (sampling, drafter glue, norms, copies)"]
cases = [
    ("upstream path", load(data / "kernel_profile_upstream.txt")),
    ("this branch", load(data / "kernel_profile_round2.txt")),
]

fig, ax = plt.subplots(figsize=(9, 2.8), dpi=150)
for y, (name, vals) in enumerate(cases):
    left = 0.0
    for i, v in enumerate(vals):
        ax.barh(
            y,
            v,
            left=left,
            color=COLORS[i],
            edgecolor="white",
            label=labels[i] if y == 0 else None,
        )
        if v > 1.2:
            ax.text(
                left + v / 2,
                y,
                f"{v:.1f}",
                ha="center",
                va="center",
                fontsize=7,
                color="white",
            )
        left += v
    ax.text(left + 0.3, y, f"{left:.1f} ms", va="center", fontsize=8)
ax.set_yticks(range(len(cases)), [c[0] for c in cases])
ax.invert_yaxis()
ax.set_xlabel("GPU kernel time per decode step (ms)")
ax.legend(
    fontsize=7, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.35), frameon=False
)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(data / "fig_step_breakdown.png")
print(
    "upstream",
    [round(v, 2) for v in cases[0][1]],
    "branch",
    [round(v, 2) for v in cases[1][1]],
)

# One decode step of this branch as a flow: eager refresh, the target's 8-row verify forward (40 layers), sampling and
# acceptance, the DFlash2 drafter, the draft selection; kernel-group times per step from the round-2 profile.
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

vals = cases[1][1]
fig, ax = plt.subplots(figsize=(10, 4.2), dpi=150)
ax.set_xlim(0, 100)
ax.set_ylim(0, 42)
ax.axis("off")


def box(x, y, w, h, text, color, fs=7.5):
    ax.add_patch(
        FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.4", fc=color, ec="none", alpha=0.9
        )
    )
    ax.text(
        x + w / 2,
        y + h / 2,
        text,
        ha="center",
        va="center",
        fontsize=fs,
        color="white",
        wrap=True,
    )


def arrow(x0, y0, x1, y1):
    ax.add_patch(
        FancyArrowPatch(
            (x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=10, color="#555555"
        )
    )


top = 26
box(
    1,
    top,
    14,
    10,
    "metadata refresh,\nstate commit\n(eager, between replays)",
    "#9a9a9a",
)
box(
    19,
    top,
    40,
    10,
    "target verify forward: 8 rows (anchor + 7 drafts) x 40 layers",
    "#4C4C6C",
    fs=8,
)
box(63, top, 15, 10, "LM head, greedy verify,\naccept", "#DD8452")
box(
    82,
    top,
    17,
    10,
    "DFlash2 drafter (5 layers)\n+ draft head, selector,\nwalk, confidence cut",
    "#8172B3",
)
for x0, x1 in ((15.8, 18.2), (59.8, 62.2), (78.8, 81.2)):
    arrow(x0, top + 5, x1, top + 5)
arrow(90, top - 0.6, 90, top - 4)
ax.text(90, top - 6.2, "next step's 8 rows", ha="center", fontsize=7, color="#555555")
# one layer in detail
ly = 6
ax.text(
    19,
    ly + 11.5,
    "one layer of the verify forward (x40):",
    fontsize=7.5,
    color="#333333",
)
steps = [
    ("hc3: combine +\nprojection | grid\nbarrier | up + mix", "#55A868", 11),
    ("in_proj W4V\n(+ GDN conv)", "#DD8452", 8),
    ("Gluon GDN verify (30)\nor QSA sparse\nattention (10)", "#C44E52", 11),
    ("out_proj\nW4V", "#DD8452", 6),
    ("hc3", "#55A868", 4),
    ("fused router\n+ top-8", "#4C72B0", 7),
    ("MoE gate_up\n+ shared expert", "#4C72B0", 9),
    ("MoE\ndown", "#4C72B0", 5),
]
x = 19
for i, (t, c, w) in enumerate(steps):
    box(x, ly, w, 8, t, c, fs=6.2)
    if i:
        arrow(x - 1.0, ly + 4, x - 0.1, ly + 4)
    x += w + 1.4
arrow(39, top - 0.6, 39, ly + 8.8)
legend = (
    f"kernel time per step (round-2 profile): MoE + router {vals[0]:.2f} ms, dense GEMV/GEMM {vals[1]:.2f} ms, "
    f"hyper-connections {vals[2]:.2f} ms, GDN {vals[3]:.2f} ms, sparse + drafter attention {vals[4]:.2f} ms, "
    f"other {vals[5]:.2f} ms"
)
ax.text(50, 1, legend, ha="center", fontsize=6.8, color="#333333")
fig.tight_layout()
fig.savefig(data / "fig_decode_step.png")
