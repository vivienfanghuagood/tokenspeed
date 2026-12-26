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

"""Decode-window kernel totals from a torch-profiler trace, in the kernel_profile_*.txt format.

usage: trace_profile.py TRACE.json.gz STEP_KERNEL_REGEX CALLS_PER_STEP [PREFILL_REGEX]

The decode window starts after the last kernel matching PREFILL_REGEX (default: the GDN chunked-prefill kernels).
Steps = calls of STEP_KERNEL_REGEX / CALLS_PER_STEP. Prints a header line with the window's kernel count, GPU busy
time, span and step count, then one line per kernel name: total ms, share, calls, mean us, name.
"""

import collections
import gzip
import json
import re
import sys

trace, step_re, calls_per_step = (
    sys.argv[1],
    re.compile(sys.argv[2]),
    float(sys.argv[3]),
)
prefill_re = re.compile(
    sys.argv[4] if len(sys.argv) > 4 else r"recompute_w_u_fwd|chunk_fwd_kernel_o"
)
events = json.load(gzip.open(trace))["traceEvents"]
kernels = sorted(
    (
        e
        for e in events
        if e.get("ph") == "X" and e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset")
    ),
    key=lambda e: e["ts"],
)
prefill = [e for e in kernels if prefill_re.search(e["name"])]
if prefill:
    cut = max(e["ts"] + e["dur"] for e in prefill)
    kernels = [e for e in kernels if e["ts"] > cut]
steps = sum(1 for e in kernels if step_re.search(e["name"])) / calls_per_step
totals = collections.defaultdict(lambda: [0.0, 0])
for e in kernels:
    totals[e["name"]][0] += e["dur"]
    totals[e["name"]][1] += 1
busy = sum(v[0] for v in totals.values())
span = kernels[-1]["ts"] + kernels[-1]["dur"] - kernels[0]["ts"] if kernels else 0.0
print(
    f"== decode window: kernels {len(kernels)} gpu_busy_ms {busy / 1e3:.1f} span_ms {span / 1e3:.1f} steps {steps:.1f}"
)
for name, (us, n) in sorted(totals.items(), key=lambda x: -x[1][0]):
    print(
        f"  {us / 1e3:7.2f} ms {100 * us / busy:5.1f}% n={n:6d} avg={us / n:8.1f}us  {name[:110]}"
    )
