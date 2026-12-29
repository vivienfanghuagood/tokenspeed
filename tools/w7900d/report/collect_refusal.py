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

"""Per-start TSV of the fresh-start refusal test (first-token probe after a cache flush, then the 256-token request).

usage: collect_refusal.py PROBE_DIR CONFIG=LABEL [CONFIG=LABEL ...] > OUT.tsv

PROBE_DIR/probe-<CONFIG>[-<start>].jsonl holds one line per prompt of one fresh server start: the first-token top
logprobs of a fresh (flushed) prefill, then whether the full request opened with a refusal phrase. The label names the
build the configuration ran. Margin = top-1 minus top-2 logprob of the fresh first token.
"""

import json
import re
import sys
from pathlib import Path

FILE = re.compile(r"^probe-(?P<cfg>.+?)(-(?P<start>\d+))?\.jsonl$")

probe_dir = Path(sys.argv[1])
labels = dict(x.split("=", 1) for x in sys.argv[2:])
print("config\tbuild\tstart\tn\tseed\trefused\tfirst_token\tsecond_token\tmargin")
for f in sorted(probe_dir.glob("probe-*.jsonl")):
    m = FILE.match(f.name)
    if m is None or m["cfg"] not in labels:
        continue
    for line in f.read_text().splitlines():
        d = json.loads(line)
        top = d["fresh"]["top"]
        print(
            f"{m['cfg']}\t{labels[m['cfg']]}\t{m['start'] or 1}\t{d['n']}\t{d['seed']}\t{int(bool(d.get('refused')))}"
            f"\t{json.dumps(top[0][0])}\t{json.dumps(top[1][0])}\t{d['fresh']['margin']}"
        )
