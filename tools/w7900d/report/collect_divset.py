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

"""Per-request TSV of diverse-set runs (one client_sweep_div.py output directory per server run).

usage: collect_divset.py RUNS_DIR RUN=ARM [RUN=ARM ...] > OUT.tsv

RUNS_DIR/<RUN>/<task>-n<len>-r<i>.json are the client's per-request files. Tokens per verify step come from the
server log RUNS_DIR/<RUN>.server.log (`Req: <id> Finish! Accept_num_tokens_avg: X`), matched by the streamed response
id; a request without exactly one match gets an empty value. The opening column keeps the first 80 characters of the
answer (newlines escaped) for the refusal and style checks.
"""

import json
import re
import sys
from pathlib import Path

FINISH = re.compile(r"Req: (\S+) Finish! Accept_num_tokens_avg: ([0-9.]+)")
ANSI = re.compile(r"\x1b\[[0-9;]*m")

runs_dir = Path(sys.argv[1])
print(
    "run\tarm\ttask\tn\trep\tlanguage\tprompt_tokens\tcached\tttft_s\tdecode_tok_s\tcompletion\tfinish\ttok_step"
    "\tcheck\trefusal\topening"
)
for spec in sys.argv[2:]:
    run, arm = spec.split("=", 1)
    log = runs_dir / f"{run}.server.log"
    finish = (
        FINISH.findall(ANSI.sub("", log.read_text(errors="replace")))
        if log.exists()
        else []
    )
    for f in sorted((runs_dir / run).glob("*-n*-r*.json")):
        d = json.loads(f.read_text())
        r = d["row"]
        rid = r.get("resp_id") or ""
        hits = [v for x, v in finish if rid and (x == rid or x.startswith(rid + "-"))]
        acc = hits[0] if len(hits) == 1 else ""
        opening = (
            (d.get("content") or "")[:80]
            .replace("\\", "\\\\")
            .replace("\n", "\\n")
            .replace("\t", " ")
            .rstrip()
        )
        print(
            f"{run}\t{arm}\t{r['task']}\t{r['n']}\t{r['rep']}\t{r.get('language', '')}\t{r['prompt_tokens']}"
            f"\t{r['cached']}\t{r['ttft']:.4f}\t{r['decode']:.2f}\t{r['completion']}\t{r.get('finish_reason', '')}"
            f"\t{acc}\t{r['check']}\t{int(bool(r.get('refusal')))}\t{opening}"
        )
