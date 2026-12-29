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

"""Tables for docs/w7900d-technical-report*.md: leave-one-out contributions and the same-card comparison.

usage: tech_tables.py DATA_DIR  (writes DATA_DIR/contributions.md and DATA_DIR/comparison.md)
"""

import csv
import re
import statistics as st
import sys
from pathlib import Path

data = Path(sys.argv[1])
runs = data / "runs"


def arm(file, name, *more):
    """Means over the runs of one arm, or of several (file, arm) pairs pooled: arm(f, a, f2, a2, ...)."""
    pairs = [(file, name)] + list(zip(more[::2], more[1::2]))
    rows = [
        r
        for f, a in pairs
        for r in csv.DictReader((runs / f"{f}.tsv").open(), delimiter="\t")
        if r["arm"] == a
    ]

    def m(key):
        xs = [float(r[key]) for r in rows if r.get(key)]
        return st.mean(xs) if xs else None

    return len(rows), m("period_ms"), m("med4k"), m("med16k")


ABLATIONS = [
    ("nogemv", "quantized dense GEMVs (W8/W8A8/W4A8/W4V, BF16 multi-row)"),
    ("nomoe", "MoE decode kernels (MXFP4 x A8, shared expert folded, fused router)"),
    ("nohc", "hyper-connection kernels (hc_mix, hc3)"),
    ("nodconf", "draft-confidence cut and its token-mask paths"),
    (
        "noisa",
        "dispatch and code residency (AQL acquire drop, self-invalidate, code warm, no Infinity Cache allocation for weights)",
    ),
    (
        "noattn",
        "attention-side kernels (DSA top-k select, vocab top-k, drafter attention, QSA gate)",
    ),
    ("nogdn", "Gluon GDN verify (+ conv in the in_proj epilogue)"),
    (
        "nodraft",
        "draft-side fusions (draft vocab prefix, selector/walk/publish fusions, copy of target hidden states for the drafter)",
    ),
]
n0, p0, a0, b0 = arm("ablation", "base")
out = [
    f"Leave-one-out at the round-2 final set (`runs/ablation.tsv`): base {n0} runs, each ablation 3 runs.",
    "",
    "| switched off | runs | step period ms | added ms | 4K tok/s | 16K tok/s |",
    "|---|---|---|---|---|---|",
    f"| nothing (final set) | {n0} | {p0:.3f} | | {a0:.1f} | {b0:.1f} |",
]
for name, label in ABLATIONS:
    n, p, a, b = arm("ablation", name)
    out.append(f"| {label} | {n} | {p:.3f} | {p - p0:+.3f} | {a:.1f} | {b:.1f} |")
ns = arm("baselines", "nospec")
out += [
    "",
    f"Without speculative decoding (final kernels, `runs/baselines.tsv`, {ns[0]} runs): step period {ns[1]:.3f} ms per "
    f"token, 4K {ns[2]:.1f} tok/s, 16K {ns[3]:.1f} tok/s.",
]
(data / "contributions.md").write_text("\n".join(out) + "\n")

# Same-card comparison.
stock = arm("baselines", "stock")
final = arm("final_round2", "f")
final4a = arm("rfive", "b", "finalfour", "f")
final4 = arm("asii", "b", "finalfive", "f")
eng = {}
for r in csv.DictReader((data / "other_engines_same_card.tsv").open(), delimiter="\t"):
    eng.setdefault((r["engine"], int(r["prompt"])), []).append(float(r["decode_tok_s"]))
carn = {}
block = None
for line in (data / "carnelian_same_card.txt").read_text().splitlines():
    if line.startswith("## "):
        block = line[3:].strip()
    m = re.match(r"\s+frozen\s+(\d+) decode mean\s+([\d.]+)", line)
    if m and block and block.endswith("-main"):
        carn[(block, int(m.group(1)))] = float(m.group(2))
best = max({b for b, _ in carn}, key=lambda b: carn.get((b, 4096), 0))
rows = [
    (
        "tokenspeed upstream path (every TSW7 switch off)",
        stock[2],
        stock[3],
        f"{stock[0]} runs, client-side",
    ),
    (
        "tokenspeed, this branch, no speculative decoding",
        ns[2],
        ns[3],
        f"{ns[0]} runs, client-side",
    ),
    (
        "tokenspeed, this branch (round-2 final set)",
        final[2],
        final[3],
        f"{final[0]} runs, client-side",
    ),
    (
        "tokenspeed, this branch (round-4 set with QSA_AS=64:4)",
        final4a[2],
        final4a[3],
        f"{final4a[0]} runs, client-side",
    ),
    (
        "tokenspeed, this branch (round-4 final set, QSA_AS2=192)",
        final4[2],
        final4[3],
        f"{final4[0]} runs, client-side",
    ),
    (
        "Strata b972053c4",
        st.mean(eng[("strata_b972053c4", 4096)]),
        st.mean(eng[("strata_b972053c4", 16384)]),
        "3 requests, server-side",
    ),
    (
        "Crimson",
        st.mean(eng[("crimson", 4096)]),
        st.mean(eng[("crimson", 16384)]),
        "3 requests, server-side",
    ),
    (
        f"Carnelian v2026.12.8 (best mode: {best.removesuffix('-main')})",
        carn[(best, 4096)],
        carn[(best, 16384)],
        "3 requests, server-side",
    ),
]
cmp = [
    "| engine | 4K decode tok/s | 16K decode tok/s | measurement |",
    "|---|---|---|---|",
]
cmp += [f"| {n} | {a:.1f} | {b:.1f} | {m} |" for n, a, b, m in rows]
(data / "comparison.md").write_text("\n".join(cmp) + "\n")
print("\n".join(out))
print()
print("\n".join(cmp))

# Kernel count and GPU kernel time per decode step from the two profiles.
prof = [
    "| profile | decode steps | kernels per step | GPU kernel time per step (ms) |",
    "|---|---|---|---|",
]
for label, f in (
    ("upstream path (every TSW7 switch off)", "kernel_profile_upstream.txt"),
    ("this branch (round-2 final set)", "kernel_profile_round2.txt"),
):
    head = (data / f).read_text().splitlines()[0]
    k = int(re.search(r"kernels (\d+)", head).group(1))
    busy = float(re.search(r"gpu_busy_ms ([\d.]+)", head).group(1))
    steps = float(re.search(r"steps ([\d.]+)", head).group(1))
    prof.append(
        f"| {label} (`{f}`) | {steps:.0f} | {k / steps:.0f} | {busy / steps:.2f} |"
    )
(data / "profiles.md").write_text("\n".join(prof) + "\n")
print()
print("\n".join(prof))
