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

"""Per-request TSV from the client outputs of A/B runs (tools/w7900d/bench/client_sweep.py `*.sweep` directories).

usage: collect_sweeps.py AB_DIR [AB_DIR ...] > OUT.tsv

Every `<name>-<arm><k>-g<gpu>.sweep/n<len>-r<seed>.json` becomes one row: run, arm, gpu, prompt length, seed, TTFT (s),
decode tok/s, completion tokens and the retrieval check. The arm is the letter(s) before the run number in the
directory name.
"""

import json
import re
import sys
from pathlib import Path

NAME = re.compile(r"^(?P<run>.+-(?P<arm>[a-z]+)\d+-g(?P<gpu>\d+))\.sweep$")
FILE = re.compile(r"^n(?P<n>\d+)-r(?P<seed>\d+)\.json$")

print("run\tarm\tgpu\tn\tseed\tttft_s\tdecode_tok_s\tcompletion\tretrieval")
for ab_dir in sys.argv[1:]:
    for sweep in sorted(Path(ab_dir).glob("*.sweep")):
        m = NAME.match(sweep.name)
        if m is None:
            raise SystemExit(f"unexpected sweep directory name: {sweep}")
        files = [(FILE.match(f.name), f) for f in sweep.glob("n*-r*.json")]
        for fm, f in sorted(files, key=lambda x: (int(x[0]["n"]), int(x[0]["seed"]))):
            row = json.loads(f.read_text())["row"]
            print(
                f"{m['run']}\t{m['arm']}\t{m['gpu']}\t{fm['n']}\t{fm['seed']}\t{row['ttft']:.4f}\t{row['decode']:.2f}"
                f"\t{row['completion']}\t{row.get('retrieval', '')}"
            )
