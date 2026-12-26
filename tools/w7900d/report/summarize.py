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

"""Per-arm means of the collected A/B experiments (docs/w7900d-data/runs/*.tsv) as a markdown table.

usage: summarize.py RUNS_DIR

replay = mean of each run's first TSW7_STEP replay_gpu value (ms per decode step over the first 100 decode
steps of the run: the client's warm-up requests and the start of the first prompt);
4K / 16K = mean over runs of the client-side median decode tok/s of that run (2 requests per run);
accepted drafts/step = mean of the TSW7_DCONF raw_acc value: accepted drafts per verify step before the
confidence cut (only runs with TSW7_DCONF_STATS=1);
between-replay ms = mean of each run's first TSW7_STEP median gap between two decode replays (eager work);
step period ms = mean of each run's first TSW7_STEP median replay-start to replay-start time (the whole step);
tokens/step 4K / 16K = output tokens over streamed chunks of all requests of that length (one chunk per decode step),
mean over runs (runs collected before this column existed leave it empty).
"""

import csv
import statistics as st
import sys
from pathlib import Path


def mean(xs):
    xs = [float(x) for x in xs if x]
    return (st.mean(xs), len(xs)) if xs else (None, 0)


print(
    "| experiment | arm | runs | replay ms | decode 4K tok/s | decode 16K tok/s | accepted drafts/step (raw_acc) | between-replay ms | step period ms | tokens/step 4K | tokens/step 16K |"
)
print("|---|---|---|---|---|---|---|---|---|---|---|")
for f in sorted(Path(sys.argv[1]).glob("*.tsv")):
    rows = list(csv.DictReader(f.open(), delimiter="\t"))
    for arm in sorted({r["arm"] for r in rows}):
        rs = [r for r in rows if r["arm"] == arm]
        rp, n_rp = mean(r["replay_first_ms"] for r in rs)
        d4, n4 = mean(r["med4k"] for r in rs)
        d16, n16 = mean(r["med16k"] for r in rs)
        acc, _ = mean(r["raw_acc"] for r in rs)
        btw, _ = mean(r.get("between_ms") for r in rs)
        per, _ = mean(r.get("period_ms") for r in rs)
        t4, _ = mean(r.get("tpc4k") for r in rs)
        t16, _ = mean(r.get("tpc16k") for r in rs)
        fmt = lambda v, p: "" if v is None else f"{v:.{p}f}"
        print(
            f"| {f.stem} | {arm} | {len(rs)} | {fmt(rp, 3)} | {fmt(d4, 1)} | {fmt(d16, 1)} | {fmt(acc, 2)} | {fmt(btw, 3)} | {fmt(per, 3)} | {fmt(t4, 3)} | {fmt(t16, 3)} |"
        )


# Pooled rows: summarize.py RUNS_DIR --pool LABEL=file:arm[,file:arm...] ...
args = sys.argv[2:]
if args and args[0] == "--pool":
    print()
    print(
        "| pooled set | runs | replay ms (min-max of runs) | decode 4K tok/s (min-max of runs) | decode 16K tok/s |"
    )
    print("|---|---|---|---|---|")
    for spec in args[1:]:
        label, members = spec.split("=", 1)
        rows = []
        for m in members.split(","):
            fname, arm = m.split(":")
            rows += [
                r
                for r in csv.DictReader(
                    (Path(sys.argv[1]) / f"{fname}.tsv").open(), delimiter="\t"
                )
                if r["arm"] == arm
            ]
        rp, _ = mean(r["replay_first_ms"] for r in rows)
        rps = [float(r["replay_first_ms"]) for r in rows if r["replay_first_ms"]]
        d4 = [float(r["med4k"]) for r in rows if r["med4k"]]
        d16, _ = mean(r["med16k"] for r in rows)
        rp_s = "" if rp is None else f"{rp:.3f} ({min(rps):.2f}-{max(rps):.2f})"
        print(
            f"| {label} | {len(rows)} | {rp_s} | {st.mean(d4):.1f} ({min(d4):.1f}-{max(d4):.1f}) | {d16:.1f} |"
        )

# Retrieval check (needle in the prompt) over every request of every run, per prompt length.
ret = {4096: [], 16384: []}
for f in sorted(Path(sys.argv[1]).glob("*.tsv")):
    for r in csv.DictReader(f.open(), delimiter="\t"):
        for n, part in zip((4096, 16384), (r.get("retrieval") or "|").split("|")):
            ret[n] += [x for x in part.split(",") if x]
print()
print("| retrieval check | requests | pass |")
print("|---|---|---|")
for n, xs in ret.items():
    print(f"| {n // 1024}K prompts, all experiments | {len(xs)} | {xs.count('pass')} |")
