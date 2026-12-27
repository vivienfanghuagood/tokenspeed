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

"""Per-shape w4v decode time vs byte floor: usage w4v_roofline.py TRACE.json.gz SHAPES.txt (W4VSHAPE capture lines)."""

import collections
import gzip
import json
import re
import statistics as st
import sys

d = json.load(gzip.open(sys.argv[1]))
ev = sorted(
    [
        e
        for e in d["traceEvents"]
        if e.get("ph") == "X" and e.get("cat") in ("kernel", "gpu_op")
    ],
    key=lambda e: e["ts"],
)
w = [e for e in ev if e["name"].startswith("w4v_kernel")]
shapes = [
    l.split("W4VSHAPE ")[1].split(" qptr")[0]
    for l in open(sys.argv[2])
    if "W4VSHAPE" in l
]
per = 93
cand = shapes[:per]
lmpos = [i for i, s in enumerate(cand) if "n=248320" in s][0]
lm = [j for j, e in enumerate(w) if e["dur"] > 200]
print("lm-head-like calls", len(lm), [round(w[j]["dur"]) for j in lm])
groups = collections.defaultdict(list)
nst = 0
for j in lm:
    s0 = j - lmpos
    if s0 < 0 or s0 + per > len(w):
        continue
    nst += 1
    for i in range(per):
        groups[cand[i]].append(w[s0 + i]["dur"])
print("aligned steps", nst)
tot = 0
for k, v in sorted(groups.items(), key=lambda kv: -sum(kv[1])):
    n_per = len(v) / nst
    qb = int(re.search(r"qbytes=(\d+)", k).group(1))
    sb = int(re.search(r"sbytes=(\d+)", k).group(1))
    floor = (qb + sb) / 860e9 * 1e6
    m = st.median(v)
    tot += m * n_per
    print(
        f"{n_per:4.0f}/step median {m:7.2f} us  floor@860 {floor:7.2f} us  ratio {m/floor:5.2f}  us/step {m*n_per:7.1f}  floor/step {floor*n_per:7.1f}  {k.split(' kc')[0]} {'swiglu' if 'swiglu=1' in k else ''}{'conv' if 'conv=1' in k else ''}{'gnorm' if 'gn=1' in k else ''}"
    )
print("sum us/step", round(tot, 1))
