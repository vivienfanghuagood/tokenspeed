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


"""Paired per-prompt TTFT, decode and end-to-end latency (TTFT + (completion-1)/decode) of two arms of an ab-run7 directory.
usage: e2e_stats.py AB_DIR"""

import glob
import json
import math
import re
import statistics as S
import sys

d = sys.argv[1]
rows = {}
for f in glob.glob(d + "/*.sweep/n*-r*.json"):
    m = re.search(r"/(\w+)-([ab])\d+-g\d\.sweep/n(\d+)-r(\d+)\.json$", f)
    r = json.load(open(f))["row"]
    e2e = r["ttft"] + (r["completion"] - 1) / r["decode"]
    rows.setdefault((m.group(3), int(m.group(4))), {}).setdefault(
        m.group(2), []
    ).append((r["ttft"], r["decode"], e2e, r["completion"]))
for n in ("4096", "16384"):
    keys = sorted(k for k in rows if k[0] == n and "a" in rows[k] and "b" in rows[k])
    for i, name in ((0, "ttft"), (1, "decode"), (2, "e2e")):
        a = [S.mean(x[i] for x in rows[k]["a"]) for k in keys]
        b = [S.mean(x[i] for x in rows[k]["b"]) for k in keys]
        dd = [y - x for x, y in zip(a, b)]
        t = (
            S.mean(dd) / (S.stdev(dd) / math.sqrt(len(dd)))
            if len(dd) > 1
            else float("nan")
        )
        print(
            n,
            name,
            "prompts",
            len(keys),
            "a %.3f b %.3f paired diff %.3f t %.2f"
            % (S.mean(a), S.mean(b), S.mean(dd), t),
        )
