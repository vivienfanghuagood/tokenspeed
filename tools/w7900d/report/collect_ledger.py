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

"""Per-item TSV of the ledger reasoning check (reason-v1 ledger sets) from client output directories.

usage: collect_ledger.py SET_ROOT ARM=DIR[,DIR...] [ARM=DIR...] > OUT.tsv

SET_ROOT is the reason-v1 directory with the frozen prompt sets. Each DIR is a client output directory containing
<set>-c1024/<prompt>-r<i>.json files for any of synth4k-v1, ledger4k-v1, synth16k-v1, ledger16k-v1. The ledger items
are every ledger*-v1 prompt plus the synth*-v1 prompts whose meta names a ledger account (the rule of the bisect's
score.py / score16.py). One row per arm, length and item: check (correct / incorrect / truncated, truncated = not
correct and stopped at the token cap), client decode tok/s and completion tokens.
"""

import glob
import json
import os
import sys

root = sys.argv[1]
print("arm\tn\titem\tcheck\tdecode_tok_s\tcompletion")
for spec in sys.argv[2:]:
    arm, dirs = spec.split("=", 1)
    seen = set()
    for d in dirs.split(","):
        for setn, n in (
            ("synth4k-v1", 4096),
            ("ledger4k-v1", 4096),
            ("synth16k-v1", 16384),
            ("ledger16k-v1", 16384),
        ):
            for f in sorted(glob.glob(f"{d}/{setn}-c1024/*-r*.json")):
                rec = json.load(open(f))
                pid = rec["prompt_id"]
                if (setn, pid) in seen:
                    continue
                prompt = json.load(
                    open(os.path.join(root, setn, "prompts", f"{pid}.json"))
                )
                if setn.startswith("synth") and "ledger_account" not in str(
                    prompt.get("meta")
                ):
                    continue
                seen.add((setn, pid))
                row = rec["row"]
                check = row["check"]
                if check != "correct" and row.get("finish_reason") == "length":
                    check = "truncated"
                print(
                    f"{arm}\t{n}\t{setn}/{pid}\t{check}\t{row.get('decode', 0):.2f}\t{row.get('completion', '')}"
                )
