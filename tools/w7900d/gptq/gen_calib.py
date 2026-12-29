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
# gen_calib.py PARQUET OUT.json -- GPTQ calibration texts: wikitext-2-raw-v1 train articles longer than 6000 chars,
# shuffled with a fixed seed, the first 96, first 9000 chars each. Disjoint from every eval set used here (ledger,
# synth, GSM8K, diverse set, old set, kl-ref): wikitext prose only.
import json
import random
import sys

import pyarrow.parquet as pq

rows = pq.read_table(sys.argv[1]).column("text").to_pylist()
arts, cur = [], []
for r in rows:
    if r.startswith(" = ") and not r.startswith(" = = ") and cur:
        arts.append("".join(cur))
        cur = []
    cur.append(r)
if cur:
    arts.append("".join(cur))
arts = [a for a in arts if len(a) > 6000]
SEED = 20261229
random.Random(SEED).shuffle(arts)
texts = [a[:9000] for a in arts[:96]]
json.dump(
    {
        "source": "Salesforce/wikitext wikitext-2-raw-v1 train parquet",
        "seed": SEED,
        "texts": texts,
    },
    open(sys.argv[2], "w"),
)
print(len(arts), len(texts), sum(map(len, texts)))
