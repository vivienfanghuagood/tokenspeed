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

"""Collect per-run decode measurements of one A/B experiment directory into a TSV.

usage: collect.py EXPERIMENT_DIR OUT.tsv

An experiment directory holds one `<run>.out` per server run (client_sweep stdout: lines
`n4096 r0: ... decode 245.3 ...`, `MEDIAN n4096 ...`, and optionally the `TSW7_DCONF ...` line; `ret=` is the
retrieval check of each request; `out N chunks C` gives the tokens per streamed chunk, i.e. tokens per decode step) and
optionally a
`summary.txt` / `summary2.txt` whose lines start with the run name followed by the TSW7_STEP replay_gpu values (ms per
decode step, one per 100 steps; the first value covers the client's warm-up requests
and the start of the first prompt).
"""

import re
import sys
from pathlib import Path

d, out = Path(sys.argv[1]), Path(sys.argv[2])
replay = {}
for name in ("summary2.txt", "summary.txt"):
    p = d / name
    if not p.exists():
        continue
    lines = p.read_text().splitlines()
    for i, line in enumerate(lines):
        if line.startswith("== ") and i + 1 < len(lines):
            # older format: "== <run>" followed by a line of replay values
            line = line[3:].split()[0] + " " + lines[i + 1]
        parts = line.split()
        if len(parts) > 1 and re.fullmatch(r"\d+\.\d+", parts[1]):
            vals = []
            for x in parts[1:]:
                if re.fullmatch(r"\d+\.\d+", x):
                    vals.append(x)
                else:
                    break
            replay.setdefault(parts[0], vals)
between = {}
if (d / "between.txt").exists():
    # "<run> <median gap between two decode replays, ms, per TSW7_STEP window> ..."
    for line in (d / "between.txt").read_text().splitlines():
        parts = line.split()
        if len(parts) > 1:
            between[parts[0]] = parts[1]
period = {}
if (d / "periods.txt").exists():
    # "<run> <median replay-start to replay-start time, ms, per TSW7_STEP window> ..."
    for line in (d / "periods.txt").read_text().splitlines():
        parts = line.split()
        if len(parts) > 1:
            period[parts[0]] = parts[1]
rows = [
    "run\tarm\tgpu\treplay_first_ms\treplay_all_ms\tdec4k\tdec16k\tmed4k\tmed16k\traw_acc\tretrieval\tbetween_ms"
    "\tperiod_ms\ttpc4k\ttpc16k"
]
for f in sorted(d.glob("*.out")):
    run = f.stem
    t = f.read_text(errors="replace")
    m = re.match(r"^([^-]+)-(.*)-g(\d)$", run)
    if not m:
        continue  # not an A/B arm run (e.g. a GSM or profiling run kept in the same directory)
    if re.fullmatch(r"dc[\d.]+", m.group(1)):
        arm = m.group(1)[2:]  # DCONF threshold sweeps: dc<threshold>-<i>-g<gpu>
    else:
        arm = re.sub(r"(?<=[a-z])\d+$|-\d+$", "", m.group(2))
    gpu = m.group(3)
    dec = {
        n: re.findall(rf"^n{n} r\d+: .*? decode ([\d.]+)", t, re.M)
        for n in (4096, 16384)
    }
    med = {
        n: (re.findall(rf"^MEDIAN n{n} \w+: .*? decode ([\d.]+)", t, re.M) or [""])[0]
        for n in (4096, 16384)
    }
    acc = (re.findall(r"raw_acc ([\d.]+)", t) or [""])[-1]
    # long-context retrieval check of every request (client_sweep `ret=`), e.g. "pass,pass|pass,pass" (4K|16K)
    ret = "|".join(
        ",".join(re.findall(rf"^n{n} r\d+: .*? ret=(\S+)", t, re.M))
        for n in (4096, 16384)
    )
    # tokens per streamed chunk (= accepted tokens per decode step), summed over the requests of each length
    tpc = {}
    for n in (4096, 16384):
        oc = re.findall(rf"^n{n} r\d+: .*?out (\d+) chunks (\d+)", t, re.M)
        chunks = sum(int(c) for _, c in oc)
        tpc[n] = f"{sum(int(o) for o, _ in oc) / chunks:.3f}" if chunks else ""
    rv = replay.get(run, [])
    rows.append(
        "\t".join(
            [
                run,
                arm,
                gpu,
                rv[0] if rv else "",
                ",".join(rv),
                ",".join(dec[4096]),
                ",".join(dec[16384]),
                med[4096],
                med[16384],
                acc,
                ret,
                between.get(run, ""),
                period.get(run, ""),
                tpc[4096],
                tpc[16384],
            ]
        )
    )
out.write_text("\n".join(rows) + "\n")
print(f"{out}: {len(rows) - 1} runs")
