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


"""Per-arm table of a wide-prompt-set answer TSV (tools/w7900d/bench/collect_answers.py).

usage: answers_table.py ANSWERS.tsv REF_ARM [ARM=label ...]

Per arm and prompt length: requests, mean decode tok/s, mean tokens per step, refusals, retrieval passes, and the
share of answers whose first 64 tokens equal the reference arm's most common answer for the same prompt.
"""

import collections
import csv
import statistics as st
import sys

rows = list(csv.DictReader(open(sys.argv[1]), delimiter="\t"))
ref_arm = sys.argv[2]
labels = dict(x.split("=", 1) for x in sys.argv[3:])
ref = {}
for key in {(r["n"], r["seed"]) for r in rows if r["arm"] == ref_arm}:
    heads = [
        r["head64"] for r in rows if r["arm"] == ref_arm and (r["n"], r["seed"]) == key
    ]
    ref[key] = collections.Counter(heads).most_common(1)[0][0]
print(
    "| configuration | prompt | requests | decode tok/s | tokens/step | refusals | retrieval pass | first 64 tokens = reference |"
)
print("|---|---|---|---|---|---|---|---|")
for arm in sorted({r["arm"] for r in rows}):
    for n in sorted({r["n"] for r in rows}, key=int):
        rs = [r for r in rows if r["arm"] == arm and r["n"] == n]
        if not rs:
            continue
        same = sum(r["head64"] == ref.get((r["n"], r["seed"])) for r in rs)
        print(
            f"| {labels.get(arm, arm)} | {int(n) // 1024}K | {len(rs)} | {st.mean(float(r['decode']) for r in rs):.1f} |"
            f" {st.mean(float(r['tok_per_chunk']) for r in rs):.3f} | {sum(int(r['refusal']) for r in rs)} |"
            f" {sum(r['retrieval'] == 'pass' for r in rs)} | {same}/{len(rs)} |"
        )
