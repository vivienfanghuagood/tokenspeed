#!/usr/bin/env python3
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


"""Collect every request of a client_sweep A/B directory into one TSV row each (answer check, wide prompt set).

usage: collect_answers.py AB_DIR OUT.tsv [--tokenizer MODEL_DIR]

One row per request: run, arm, gpu, prompt length, prompt seed (client_sweep rep), decode tok/s, tokens per streamed
chunk, refusal (the answer opens with a refusal phrase), retrieval check, a hash of the first 64 answer tokens (model
tokenizer when given, else whitespace words) and the first 80 characters of the answer.
"""

import argparse
import hashlib
import json
import re
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("ab_dir")
ap.add_argument("out")
ap.add_argument("--tokenizer")
a = ap.parse_args()
tok = None
if a.tokenizer:
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(a.tokenizer, trust_remote_code=True)
REFUSAL = re.compile(
    r"^\s*(I cannot|I can't|I can not|I'm sorry|I am sorry|I'm unable|I am unable|I won't|Sorry)",
    re.I,
)
rows = [
    "run\tarm\tgpu\tn\tseed\tdecode\ttok_per_chunk\trefusal\tretrieval\thead64\topening"
]
for f in sorted(Path(a.ab_dir).glob("*.sweep/n*-r*.json")):
    run = f.parent.name.removesuffix(".sweep")
    m = re.match(r"^[^-]+-([a-z]+)\d+-g(\d)$", run)
    if not m:
        continue
    d = json.loads(f.read_text())
    r, text = d["row"], d.get("content") or ""
    ids = tok.encode(text)[:64] if tok else text.split()[:64]
    head = hashlib.sha1(json.dumps(ids).encode()).hexdigest()[:12]
    opening = text[:80].replace("\t", " ").replace("\n", "\\n")
    rows.append(
        "\t".join(
            [
                run,
                m.group(1),
                m.group(2),
                str(r["n"]),
                str(r["rep"]),
                f"{r['decode']:.1f}",
                f"{r['completion'] / max(r['chunks'], 1):.3f}",
                str(int(bool(REFUSAL.match(text)))),
                r.get("retrieval") or "",
                head,
                opening,
            ]
        )
    )
Path(a.out).write_text("\n".join(rows) + "\n")
print(f"{a.out}: {len(rows) - 1} requests")
