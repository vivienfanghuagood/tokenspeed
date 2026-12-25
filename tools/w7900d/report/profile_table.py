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

"""Per-step kernel time from two torch-profiler decode-window summaries (before / after).

usage: profile_table.py BEFORE.txt AFTER.txt

Input lines look like `    70.00 ms  20.3% n=  2800 avg=    25.0us  w4v_kernel.kd` (one line per kernel name, the
whole decode window). The number of decode steps in a window is derived from the MoE router: `route_kernel` runs once
per MoE layer per step and the target model has 40 MoE layers.
"""

import re
import sys

MOE_LAYERS = 40
GROUPS = [
    ("MoE (router, gate_up, down)", ("moe_", "route_kernel")),
    ("dense W4/W8 GEMV (projections, LM head)", ("w4v_kernel", "w4a8", "w8a8")),
    ("hyper-connection (hc3)", ("hc3",)),
    (
        "GDN linear attention (verify, conv, gated norm)",
        ("_gdn", "retained_conv", "_rmsnorm_gated"),
    ),
    (
        "QSA sparse attention + indexer + drafter attention",
        ("_triton_qsa", "_qwen4_exp_qsa", "_sel3", "_dattn"),
    ),
]


def load(path):
    kernels, busy = {}, None
    for line in open(path):
        m = re.match(r"== decode window: kernels \d+ gpu_busy_ms ([\d.]+)", line)
        if m:
            busy = float(m.group(1))
        m = re.match(
            r"\s+([\d.]+) ms\s+[\d.]+% n=\s*(\d+) avg=\s*[\d.]+us\s+(\S+)", line
        )
        if m:
            kernels[m.group(3).removesuffix(".kd")] = (
                float(m.group(1)),
                int(m.group(2)),
            )
    steps = kernels["route_kernel"][1] / MOE_LAYERS
    return kernels, busy, steps


before, busy_b, steps_b = load(sys.argv[1])
after, busy_a, steps_a = load(sys.argv[2])


def per_step(kernels, steps, name):
    return f"{kernels[name][0] / steps:.2f}" if name in kernels else "-"


print(
    f"Decode steps in the window: before {steps_b:.0f}, after {steps_a:.0f} (route_kernel calls / {MOE_LAYERS})."
)
print("Times are GPU kernel time per decode step under the profiler (ms).")
print()
print("| kernel | before | after | calls/step (after) |")
print("|---|---|---|---|")
names = sorted(
    set(before) | set(after),
    key=lambda k: -max(before.get(k, (0, 0))[0], after.get(k, (0, 0))[0]),
)
for k in names[:16]:
    calls = f"{after[k][1] / steps_a:.0f}" if k in after else "-"
    print(
        f"| {k} | {per_step(before, steps_b, k)} | {per_step(after, steps_a, k)} | {calls} |"
    )
print(
    f"| **all kernels (GPU busy)** | {busy_b / steps_b:.2f} | {busy_a / steps_a:.2f} | |"
)
print()
print("| group | before ms | after ms | after share of busy |")
print("|---|---|---|---|")
rest_b, rest_a = busy_b, busy_a
for label, prefixes in GROUPS:
    b = sum(t for k, (t, _) in before.items() if k.startswith(prefixes))
    a = sum(t for k, (t, _) in after.items() if k.startswith(prefixes))
    rest_b, rest_a = rest_b - b, rest_a - a
    print(
        f"| {label} | {b / steps_b:.2f} | {a / steps_a:.2f} | {100 * a / busy_a:.0f}% |"
    )
print(
    f"| everything else (sampling, drafter glue, copies, small ops) | {rest_b / steps_b:.2f} | {rest_a / steps_a:.2f} "
    f"| {100 * rest_a / busy_a:.0f}% |"
)
