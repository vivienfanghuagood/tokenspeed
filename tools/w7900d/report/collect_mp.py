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


"""Collect multi_prompt.py runs (one `<exp>-<arm><i>-g<gpu>.out` per server) into a TSV and print per-arm means.

usage: collect_mp.py RUN_DIR OUT.tsv
"""

import re
import statistics as st
import sys
from pathlib import Path

d, out = Path(sys.argv[1]), Path(sys.argv[2])
rows = ["run\tarm\tgpu\tprompts\ttokens\tchunks\ttok_per_chunk\tdecode_tok_s"]
per = {}
for f in sorted(d.glob("*.out")):
    m = re.match(r"^[^-]+-([a-z]+)\d+-g(\d)$", f.stem)
    s = re.search(
        r"prompts (\d+) tokens (\d+) chunks (\d+) tok/chunk ([\d.]+) decode ([\d.]+)",
        f.read_text(),
    )
    if not (m and s):
        continue
    rows.append("\t".join([f.stem, m.group(1), m.group(2), *s.groups()]))
    per.setdefault(m.group(1), []).append((float(s.group(4)), float(s.group(5))))
out.write_text("\n".join(rows) + "\n")
print("| arm | servers | tokens/step (mean) | decode tok/s (mean) |")
print("|---|---|---|---|")
for arm, v in sorted(per.items()):
    print(
        f"| {arm} | {len(v)} | {st.mean(x for x, _ in v):.3f} | {st.mean(y for _, y in v):.1f} |"
    )
