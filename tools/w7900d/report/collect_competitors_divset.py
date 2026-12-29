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

"""Convert the same-card diverse-set comparison (headline TSV + per-arm TSV) into competitors/divset.tsv for
final_tables.py: one row per engine and weight format, mean-of-task-medians decode and median TTFT per prompt length,
refusals summed over both lengths (the comparison's English refusal-phrase detector), tokens per verify step per
length as the comparison reports it (tokenspeed: mean of the per-request accept averages; Strata-family engines: ratio
of sums over the engine's per-request log lines), the derived weight GB per single-row step, and the answer checks
(correct / checked, summed over the tasks that have a key) per length and for the reasoning task alone. Engine names
are normalized and commit dates dropped for the public report.

usage: collect_competitors_divset.py competitors/divset_headline_src.tsv competitors/divset_arms.tsv > competitors/divset.tsv
"""

import csv
import re
import sys

RENAME = {
    "Strata-rdna3 (nicejunjie fork)": "Strata-rdna3 (community fork)",
    "Tokenspeed w56 (ours; pending eager-NaN fix)": "tokenspeed, final candidate (this branch)",
    "Tokenspeed w57 (ours; dev build, gates passed; eager-NaN item open)": "tokenspeed, w57 (previous build)",
    "Tokenspeed w61 (ours; dev build, gates passed)": "tokenspeed, final candidate (this branch)",
    "Tokenspeed upstream (fork base)": "tokenspeed upstream (fork base + gfx1100 platform fix)",
    "Strata upstream": "Strata upstream",
}


def rows(path):
    with open(path) as f:
        return list(csv.DictReader(f, delimiter="\t"))


head, arms = rows(sys.argv[1]), rows(sys.argv[2])
version, refusals, runs, extra = {}, {}, {}, {}
for r in arms:
    key = (r["engine"], r["quant"])
    version.setdefault(key, re.sub(r" \((main )?\d{4}-\d{2}-\d{2}\)", "", r["version"]))
    refusals[key] = refusals.get(key, 0) + int(r["refusals"] or 0)
    runs[key] = max(runs.get(key, 0), int(r["starts"] or 0))
    e = extra.setdefault(key, {"gb": r["gb_per_token"]})
    e["tok_step_" + r["n"]] = r["tok_step"]
    ok, tot = (int(x) for x in r["check"].split("/"))
    c = e.setdefault("checks_" + r["n"], [0, 0])
    c[0] += ok
    c[1] += tot
    if r["task"] == "reasoning":
        e["reasoning_" + r["n"]] = r["check"]


def extras(key):
    e = extra.get(key, {})
    checks = [
        "/".join(str(x) for x in e[f"checks_{n}"]) if f"checks_{n}" in e else ""
        for n in ("4096", "16384")
    ]
    return (
        [e.get("tok_step_4096", ""), e.get("tok_step_16384", ""), e.get("gb", "")]
        + checks
        + [
            e.get("reasoning_4096", ""),
            e.get("reasoning_16384", ""),
        ]
    )


out = {}
for r in head:
    key = (r["engine"], r["quant"])
    d = out.setdefault(key, {})
    d["decode_" + r["n"]] = r["headline_decode"]
    d["ttft_" + r["n"]] = r["ttft"]
cols = [
    "engine",
    "version",
    "quant",
    "runs",
    "decode_4096",
    "decode_16384",
    "ttft_4096",
    "ttft_16384",
    "refusals",
    "tok_step_4096",
    "tok_step_16384",
    "gb_per_token",
    "checks_4096",
    "checks_16384",
    "reasoning_4096",
    "reasoning_16384",
]
print("\t".join(cols))
for key in sorted(out, key=lambda k: -float(out[k].get("decode_4096", 0))):
    eng, quant = key
    name = RENAME.get(eng, eng)
    if "Strata-rdna3" in eng:
        name = f"{name}, {quant}"
    d = out[key]
    ver = version.get(key, "")
    if eng.startswith(("Tokenspeed w56", "Tokenspeed w57")):
        ver = "this branch: flags_best.env (prefill kernels)"
    print(
        "\t".join(
            [
                name,
                ver,
                quant,
                str(runs.get(key, "")),
                d.get("decode_4096", ""),
                d.get("decode_16384", ""),
                d.get("ttft_4096", ""),
                d.get("ttft_16384", ""),
                str(refusals.get(key, "")),
            ]
            + extras(key)
        )
    )
