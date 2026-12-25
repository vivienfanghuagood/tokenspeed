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

"""Mean decode tok/s per engine and prompt length from other_engines_same_card.tsv.

usage: engines.py other_engines_same_card.tsv
"""

import csv
import statistics as st
import sys
from collections import defaultdict

by = defaultdict(list)
for r in csv.DictReader(open(sys.argv[1]), delimiter="\t"):
    by[(r["engine"], int(r["prompt"]))].append(r)
print(
    "| engine | prompt | requests | decode tok/s mean (min-max) | accepted / drafted |"
)
print("|---|---|---|---|---|")
for (engine, n), rs in sorted(by.items()):
    t = [float(r["decode_tok_s"]) for r in rs]
    acc = sum(int(r["accepted"]) for r in rs) / sum(int(r["drafts"]) for r in rs)
    print(
        f"| {engine} | {n // 1024}K | {len(rs)} | {st.mean(t):.1f} ({min(t):.1f}-{max(t):.1f}) | {acc:.2f} |"
    )
