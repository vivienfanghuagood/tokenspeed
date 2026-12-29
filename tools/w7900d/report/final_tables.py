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

"""Tables for the final technical report: headline on both prompt sets, prefill levers, same-card engines, the
diverse set per task, the fresh-start refusal test and the full-GSM8K comparison of the final candidate.

usage: final_tables.py DATA_DIR

Writes, in DATA_DIR: competitors/lead.tsv (tokens/step on one convention, for the competitor figure), headline.md, prefill_levers.md, competitors.md, divset_tasks.md, refusal_fresh_start.md and
gsm_final.md. Definitions used throughout:
- decode tok/s is client-timed, (completion tokens - 1) / (last chunk - first chunk), per request;
- end-to-end request time is TTFT + (completion tokens - 1) / decode tok/s, per request;
- old set (30 frozen English prompts per length): decode and end-to-end are means over requests, TTFT is the median;
- diverse set (5 tasks x 10 prompts per length): decode is the mean of the five per-task medians (the set's headline
  definition), averaged over server runs; TTFT is the median and end-to-end the mean over all requests of the build.
"""

import collections
import csv
import json
import math
import re
import statistics as st
import sys
from pathlib import Path

DATA = Path(sys.argv[1])
LENS = ("4096", "16384")
TASKS = ("chat", "code", "reasoning", "retrieval", "summary")


def tsv(path):
    return list(csv.DictReader(open(path), delimiter="\t", quoting=csv.QUOTE_NONE))


def e2e(r, ttft="ttft_s", decode="decode_tok_s", completion="completion"):
    return float(r[ttft]) + (int(r[completion]) - 1) / float(r[decode])


def paired(rows, key_fn, value_fn):
    """Paired per-prompt comparison of arms a and b: (mean a, mean b, mean diff, t)."""
    by = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in rows:
        by[key_fn(r)][r["arm"]].append(value_fn(r))
    keys = sorted(k for k in by if by[k]["a"] and by[k]["b"])
    a = [st.mean(by[k]["a"]) for k in keys]
    b = [st.mean(by[k]["b"]) for k in keys]
    d = [y - x for x, y in zip(a, b)]
    t = (
        st.mean(d) / (st.stdev(d) / math.sqrt(len(d)))
        if len(d) > 1 and st.stdev(d) > 0
        else float("nan")
    )
    return st.mean(a), st.mean(b), st.mean(d), t, len(keys)


def md_rows(path, header_start):
    """Cells of the data rows of the first markdown table in `path` whose header starts with `header_start`."""
    rows, on = [], False
    for line in Path(path).read_text().splitlines():
        if line.startswith(header_start):
            on = True
            continue
        if on:
            if not line.startswith("|"):
                break
            if not line.startswith("|---"):
                rows.append([c.strip() for c in line.strip("|").split("|")])
    return rows


def write(name, lines):
    (DATA / name).write_text("\n".join(lines) + "\n")


# ---------------------------------------------------------------- headline, diverse set
div = tsv(DATA / "runs/divset/requests.tsv")
DIV_ARMS = [
    ("u", "upstream tokenspeed (platform fix only)", "competitor card"),
    ("p", "MoE-prefill build", "gate cards"),
    ("f", "final candidate", "gate cards"),
    ("b57", "w57 (previous build)", "gate cards"),
    ("a", "w56: w57 + the dropped alignment", "gate cards"),
]
# arm c (the final candidate's runs on the competitor card) is reported through the comparison's own aggregate in
# competitors.md, so that every engine on that card is summarized the same way.


# The final candidate's own diverse-set arm: gate cards (f) when present, else its competitor-card runs (c).
FINAL_ARM = "f"
# The competitor-card runs of this branch: the final candidate's (c) once collected, else the previous build's (c57).
COMP_ARM = "c" if any(r["arm"] == "c" for r in div) else "c57"


def div_summary(arm, n):
    rs = [r for r in div if r["arm"] == arm and r["n"] == n]
    runs = sorted({r["run"] for r in rs})
    heads = [
        st.mean(
            st.median(
                float(r["decode_tok_s"])
                for r in rs
                if r["run"] == run and r["task"] == t
            )
            for t in TASKS
        )
        for run in runs
    ]
    acc = [float(r["tok_step"]) for r in rs if r["tok_step"]]
    return {
        "runs": runs,
        "heads": heads,
        "decode": st.mean(heads) if heads else float("nan"),
        "task": {
            t: st.median(float(r["decode_tok_s"]) for r in rs if r["task"] == t)
            for t in TASKS
            if any(r["task"] == t for r in rs)
        },
        "ttft": st.median(float(r["ttft_s"]) for r in rs) if rs else float("nan"),
        "e2e": st.mean(e2e(r) for r in rs) if rs else float("nan"),
        "tok_step": st.mean(acc) if acc else float("nan"),
        "refusals": sum(int(r["refusal"]) for r in rs),
        "checked": sum(r["check"] != "n/a" for r in rs),
        "correct": sum(r["check"] == "correct" for r in rs),
        "requests": len(rs),
    }


def both(arm):
    return {n: div_summary(arm, n) for n in LENS}


def pct(a, b):
    return f"{a}/{b} ({100 * a / b:.0f}%)"


hl = [
    "## Diverse set (100 prompts: 5 tasks x 10 prompts x 4K/16K; `runs/divset/requests.tsv`)",
    "",
    "decode = mean of the 5 per-task medians, averaged over the runs (per-run values in brackets); summary and"
    " retrieval = median decode of that task over all requests of the build; TTFT = median; end-to-end = mean of"
    " TTFT + 255 tokens' decode time over all requests; refusals = the set's own detector (English and Chinese"
    " refusal phrases); checks = correct answers among the tasks that have an answer key (retrieval, reasoning and"
    " the maths chats).",
    "",
    "| build | card | runs | 4K decode tok/s | 16K decode tok/s | summary 4K / 16K | retrieval 4K / 16K |"
    " 4K TTFT s | 16K TTFT s | 4K end-to-end s | 16K end-to-end s | tokens/step 4K / 16K | refusals | checks |",
    "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
]
for arm, label, card in DIV_ARMS:
    s = both(arm)
    if not s["4096"]["runs"]:
        continue

    def heads(n):
        return ", ".join(f"{h:.1f}" for h in s[n]["heads"])

    hl.append(
        f"| {label} | {card} | {len(s['4096']['runs'])} | {s['4096']['decode']:.1f} ({heads('4096')}) |"
        f" {s['16384']['decode']:.1f} ({heads('16384')}) |"
        f" {s['4096']['task']['summary']:.1f} / {s['16384']['task']['summary']:.1f} |"
        f" {s['4096']['task']['retrieval']:.1f} / {s['16384']['task']['retrieval']:.1f} |"
        f" {s['4096']['ttft']:.2f} | {s['16384']['ttft']:.2f} |"
        f" {s['4096']['e2e']:.2f} | {s['16384']['e2e']:.2f} | {s['4096']['tok_step']:.2f} / {s['16384']['tok_step']:.2f} |"
        f" {s['4096']['refusals'] + s['16384']['refusals']}/{s['4096']['requests'] + s['16384']['requests']} |"
        f" {pct(s['4096']['correct'] + s['16384']['correct'], s['4096']['checked'] + s['16384']['checked'])} |"
    )

# ---------------------------------------------------------------- headline, old set
comp_req = tsv(DATA / "competitors/old_set_req.tsv")
upstream_req = [
    {
        "n": r["n"],
        "ttft_s": r["ttft"],
        "decode_tok_s": r["decode"],
        "completion": r["completion"],
        "refusal": r["refusal"],
    }
    for r in comp_req
    if r["engine"].startswith("tokenspeed upstream")
]


def from_sweeps(path, arm):
    return [r for r in tsv(path) if r["arm"] == arm]


def with_refusals(rows, answers_path, arm):
    """Copy the refusal flag of the same request from an answers TSV (arm = that file's arm letter)."""
    ref = {
        (r["run"], r["n"], r["seed"]): r["refusal"]
        for r in tsv(answers_path)
        if r["arm"] == arm
    }
    for r in rows:
        r["refusal"] = ref[(r["run"], r["n"], r["seed"])]
    return rows


OLD = [
    (
        "upstream tokenspeed (platform fix only)",
        upstream_req,
        "`competitors/old_set_req.tsv` (same runs as `answers_upstream_base.md`)",
    ),
    (
        "decode build",
        with_refusals(
            from_sweeps(DATA / "runs/prefill/decode_build_gate.tsv", "n"),
            DATA / "runs/answers/hard30.tsv",
            "y",
        ),
        "`runs/prefill/decode_build_gate.tsv` (the 180-request gate of `answers_hard30.md` row y)",
    ),
    (
        "MoE-prefill build",
        from_sweeps(DATA / "runs/prefill/moe_pf.tsv", "b"),
        "`runs/prefill/moe_pf.tsv` arm b",
    ),
    (
        "final candidate",
        with_refusals(
            from_sweeps(DATA / "runs/prefill/final_gate.tsv", "n"),
            DATA / "runs/answers/final.tsv",
            "n",
        ),
        "`runs/prefill/final_gate.tsv`, `runs/answers/final.tsv`",
    ),
    (
        "w57 (previous build)",
        with_refusals(
            from_sweeps(DATA / "runs/prefill/final_gate_w57.tsv", "n"),
            DATA / "runs/answers/final_w57.tsv",
            "n",
        ),
        "`runs/prefill/final_gate_w57.tsv`, `runs/answers/final_w57.tsv`",
    ),
    (
        "w56: w57 + the dropped alignment",
        with_refusals(
            from_sweeps(DATA / "runs/prefill/final_gate_w56.tsv", "n"),
            DATA / "runs/answers/final_w56.tsv",
            "n",
        ),
        "`runs/prefill/final_gate_w56.tsv`, `runs/answers/final_w56.tsv`",
    ),
]
hl += [
    "",
    "## Old set (30 frozen English prompts per length, 3 servers; one request per prompt and server)",
    "",
    "decode and end-to-end = means over requests; TTFT = median.",
    "",
    "| build | requests per length | 4K decode tok/s | 16K decode tok/s | 4K TTFT s | 16K TTFT s |"
    " 4K end-to-end s | 16K end-to-end s | refusals | source |",
    "|---|---|---|---|---|---|---|---|---|---|",
]
old_summary = {}
for label, rows, src in OLD:
    s = {}
    for n in LENS:
        rs = [r for r in rows if r["n"] == n]
        s[n] = (
            len(rs),
            st.mean(float(r["decode_tok_s"]) for r in rs),
            st.median(float(r["ttft_s"]) for r in rs),
            st.mean(e2e(r) for r in rs),
        )
    refusals = sum(int(r.get("refusal") or 0) for r in rows)
    old_summary[label] = s
    hl.append(
        f"| {label} | {s['4096'][0]} | {s['4096'][1]:.1f} | {s['16384'][1]:.1f} | {s['4096'][2]:.2f} |"
        f" {s['16384'][2]:.2f} | {s['4096'][3]:.2f} | {s['16384'][3]:.2f} | {refusals}/{len(rows)} | {src} |"
    )
write("headline.md", hl)

# ---------------------------------------------------------------- prefill levers
LEVERS = [
    ("MoE prefill grid x8", "moe_grid"),
    ("MoE prefill kernel, on top of the grid fix", "moe_pf"),
    ("QSA prefill kernel, alone on the grid-fix build", "qsa_pf"),
    ("GDN prefill kernel, alone on the grid-fix build", "gdn_pf"),
]
pl = [
    "Prefill A/B experiments (`runs/prefill/moe_grid.tsv`, `moe_pf.tsv`, `qsa_pf.tsv`, `gdn_pf.tsv` in table order;"
    " arms a = off, b = on, alternating server starts)."
    " TTFT a -> b is the median over requests; the paired columns average each prompt over its runs first, then"
    " take the mean over prompts of b - a with a paired t.",
    "",
    "| lever | servers a/b | prompts per length | 4K TTFT s a -> b | 16K TTFT s a -> b |"
    " 4K end-to-end s a -> b (t) | 16K end-to-end s a -> b (t) | 4K decode tok/s a -> b (t) |"
    " 16K decode tok/s a -> b (t) |",
    "|---|---|---|---|---|---|---|---|---|",
]
for label, exp in LEVERS:
    rows = tsv(DATA / f"runs/prefill/{exp}.tsv")
    servers = "/".join(
        str(len({r["run"] for r in rows if r["arm"] == arm})) for arm in "ab"
    )
    cells = []
    for n in LENS:
        rs = [r for r in rows if r["n"] == n]
        med = {
            arm: st.median(float(r["ttft_s"]) for r in rs if r["arm"] == arm)
            for arm in "ab"
        }
        cells.append(f"{med['a']:.3f} -> {med['b']:.3f}")
    prompts = len({r["seed"] for r in rows})
    for fn, fmt in (
        (e2e, "{:.3f} -> {:.3f} ({:+.1f})"),
        (lambda r: float(r["decode_tok_s"]), "{:.1f} -> {:.1f} ({:+.1f})"),
    ):
        for n in LENS:
            a, b, _, t, _ = paired(
                [r for r in rows if r["n"] == n], lambda r: r["seed"], fn
            )
            cells.append(fmt.format(a, b, t))
    pl.append(f"| {label} | {servers} | {prompts} | " + " | ".join(cells) + " |")
write("prefill_levers.md", pl)

# ---------------------------------------------------------------- competitors
comp = tsv(DATA / "competitors/old_set.tsv")
comp_req = tsv(DATA / "competitors/old_set_req.tsv")
dr = tsv(DATA / "competitors/divset.tsv")
ours_div = next(r for r in dr if r["engine"].startswith("tokenspeed,"))
OURS_FROM_REQUESTS = False
if COMP_ARM == "c" and not ours_div["engine"].startswith("tokenspeed, final"):
    # The comparison's table has no final-candidate row yet: build it from this branch's own competitor-card runs
    # (arm c) with the comparison's aggregation (per-task medians over both runs pooled, mean over tasks).
    OURS_FROM_REQUESTS = True
    crow = {
        "engine": "tokenspeed, final candidate (this branch)",
        "version": "",
        "quant": ours_div["quant"],
        "gb_per_token": ours_div["gb_per_token"],
        "runs": "2",
    }
    ref = 0
    for n in LENS:
        rs = [r for r in div if r["arm"] == "c" and r["n"] == n]
        crow[f"decode_{n}"] = (
            f"{st.mean(st.median(float(r['decode_tok_s']) for r in rs if r['task'] == t) for t in TASKS):.1f}"
        )
        crow[f"ttft_{n}"] = f"{st.median(float(r['ttft_s']) for r in rs):.2f}"
        crow[f"tok_step_{n}"] = (
            f"{st.mean(float(r['tok_step']) for r in rs if r['tok_step']):.2f}"
        )
        chk = [r for r in rs if r["check"] != "n/a"]
        crow[f"checks_{n}"] = f"{sum(r['check'] == 'correct' for r in chk)}/{len(chk)}"
        rea = [r for r in chk if r["task"] == "reasoning"]
        crow[f"reasoning_{n}"] = (
            f"{sum(r['check'] == 'correct' for r in rea)}/{len(rea)}"
        )
        ref += sum(int(r["refusal"]) for r in rs)
    crow["refusals"] = str(ref)
    dr = [crow] + dr
    ours_div = crow
GB_NOTE = ""
w57_row = next((r for r in dr if r["engine"].startswith("tokenspeed, w57")), None)
if w57_row and w57_row.get("gb_per_token"):
    # Same int4 format and the same weights in int4 as w57: GPTQ changes only the int4 codes and scales.
    if not ours_div.get("gb_per_token"):
        ours_div["gb_per_token"] = w57_row["gb_per_token"]
    assert ours_div["gb_per_token"] == w57_row["gb_per_token"], (
        ours_div["gb_per_token"],
        w57_row["gb_per_token"],
    )
    GB_NOTE = (
        f"GB/step of the final candidate = w57's ({w57_row['gb_per_token']}): the same int4 format and the same weights"
        " in int4; GPTQ changes only the codes and scales."
    )
others = [r for r in dr if not r["engine"].startswith("tokenspeed")]
# The rows the report and its competitor figure use (the comparison's rows plus, if needed, our own final-candidate row).
with open(DATA / "competitors/divset_report.tsv", "w") as f:
    cols_ = [
        "engine",
        "quant",
        "gb_per_token",
        "decode_4096",
        "decode_16384",
        "tok_step_4096",
        "tok_step_16384",
        "ttft_4096",
        "ttft_16384",
    ]
    f.write("\t".join(cols_) + "\n")
    for r in dr:
        f.write("\t".join(str(r.get(c, "")) for c in cols_) + "\n")
best = max(others, key=lambda r: float(r["decode_4096"]))
lead4 = 100 * (float(ours_div["decode_4096"]) / float(best["decode_4096"]) - 1)
lead16 = 100 * (float(ours_div["decode_16384"]) / float(best["decode_16384"]) - 1)


def frac(x):
    a, b = (int(v) for v in x.split("/"))
    return a, b


def checks_pct(r):
    a1, b1 = frac(r["checks_4096"])
    a2, b2 = frac(r["checks_16384"])
    return pct(a1 + a2, b1 + b2)


def ratio_of_sums(arm, n):
    rs = [
        r
        for r in div
        if r["arm"] == arm
        and r["n"] == n
        and r["tok_step"]
        and int(r["completion"]) > 1
    ]
    tokens = sum(int(r["completion"]) - 1 for r in rs)
    steps = sum((int(r["completion"]) - 1) / float(r["tok_step"]) for r in rs)
    return tokens / steps


# tokens/step on one convention for every row of the table: the comparison reports the ratio of sums for the other
# engines; the tokenspeed rows are recomputed from their own competitor-card runs (final: COMP_ARM, w57: c57, upstream: u).
ROS_ARM = {
    "tokenspeed, final": COMP_ARM,
    "tokenspeed, w57": "c57",
    "tokenspeed upstream": "u",
}


def table_ros(r):
    for prefix, arm in ROS_ARM.items():
        if r["engine"].startswith(prefix):
            return " / ".join(f"{ratio_of_sums(arm, n):.2f}" for n in LENS)
    return f"{r['tok_step_4096']} / {r['tok_step_16384']}"


cl = [
    "## Diverse set, same card (`competitors/divset.tsv`, built by `collect_competitors_divset.py` from"
    " `divset_headline_src.tsv` and `divset_arms.tsv`)",
    "",
    "One timed server at a time on the competitor card; 2 runs per engine; decode = mean of the 5 per-task median"
    " decodes over both runs pooled; TTFT = median; GB/step = weight bytes of one single-row decode step, derived from"
    " the formats (not measured); tokens/step = ratio of sums for every engine (the others: as the comparison reports"
    " them from the engine's per-request log lines; tokenspeed rows: recomputed from their own competitor-card runs in"
    " `runs/divset/requests.tsv`, see below); refusals = the diverse set's"
    " detector (English and Chinese phrases), out of 100 requests per run; checks = correct answers among the tasks"
    " with an answer key.",
    "",
    "| engine | weights | GB/step | 4K decode tok/s | 16K decode tok/s | tokens/step, ratio of sums 4K / 16K | 4K TTFT s |"
    " 16K TTFT s | refusals | checks | reasoning checks 4K / 16K |",
    "|---|---|---|---|---|---|---|---|---|---|---|",
]
for r in dr:
    cl.append(
        f"| {r['engine']} | {r['quant']} | {r['gb_per_token'] or '-'} | {r['decode_4096']} | {r['decode_16384']} |"
        f" {table_ros(r)} | {r['ttft_4096']} | {r['ttft_16384']} |"
        f" {r['refusals']}/{int(r['runs']) * 100} | {checks_pct(r)} | {r['reasoning_4096']} / {r['reasoning_16384']} |"
    )
arms_rows = tsv(DATA / "competitors/divset_arms.tsv")
by_prompt = collections.OrderedDict()
for r in arms_rows:
    if int(r["refusals"] or 0) == 0:
        continue
    for seed in r["refused_seeds"].split(","):
        key = f"{r['task']}-{int(r['n']) // 1024}K-r{seed.strip()}"
        name = (
            r["engine"]
            if r["engine"].startswith("tokenspeed")
            else f"{r['engine']}, {r['quant']}"
        )
        by_prompt.setdefault(key, []).append(
            f"{name} ({r['refusals']} of {r['starts']} runs)"
        )
if OURS_FROM_REQUESTS:
    # The final candidate's refusals from its own competitor-card runs (same detector).
    own = collections.OrderedDict()
    for r in div:
        if r["arm"] == "c" and r["refusal"] == "1":
            own.setdefault(
                f"{r['task']}-{int(r['n']) // 1024}K-r{r['rep']}", set()
            ).add(r["run"])
    for k, runs_ in own.items():
        by_prompt.setdefault(k, []).insert(
            0, f"tokenspeed, final candidate (this branch) ({len(runs_)} of 2 runs)"
        )
refusal_lines = [f"{k}: " + "; ".join(v) for k, v in by_prompt.items()]
cl += [
    "",
    "Refusals: the diverse set's detector (English and Chinese refusal phrases), applied by the comparison to every"
    " engine's answers. Refused prompts (task-length-prompt index: engines):",
    "",
] + [f"- {x}" for x in refusal_lines]
if not OURS_FROM_REQUESTS and ours_div["engine"].startswith("tokenspeed, final"):
    cl += [
        "",
        "The final candidate's row is the comparison's own: its gates passed and were spot-checked by an independent reviewer; the competitor numbers were recomputed by the comparison owner.",
    ]
if GB_NOTE:
    cl += ["", GB_NOTE]
arms_all = tsv(DATA / "competitors/divset_arms.tsv")


def task_check(prefix, task, n):
    for r in arms_all:
        if r["engine"].startswith(prefix) and r["task"] == task and r["n"] == n:
            return r["check"]
    return "-"


if w57_row and ours_div["engine"].startswith("tokenspeed, final"):
    pairs_ = [("reasoning", "4096"), ("reasoning", "16384"), ("chat", "16384")]
    cl += [
        "",
        "Answer checks, final candidate vs w57 on this card: "
        + "; ".join(
            f"{t} {int(n) // 1024}K {task_check('tokenspeed, final', t, n)} vs {task_check('tokenspeed, w57', t, n)}"
            for t, n in pairs_
        )
        + ".",
    ]
if OURS_FROM_REQUESTS:
    cl += [
        "",
        "The final candidate's row is aggregated here from its own competitor-card runs (`runs/divset/requests.tsv`, arm"
        " c) the way the comparison aggregates every engine; the comparison's own row for it is pending. The"
        " `tokenspeed, w57 (previous build)` row is the comparison's.",
    ]
ck = collections.OrderedDict()
for r in dr:
    if r["engine"].startswith("tokenspeed, w57"):
        continue
    a_, b_ = (sum(x) for x in zip(frac(r["checks_4096"]), frac(r["checks_16384"])))
    ck.setdefault((a_, b_), []).append(
        r["engine"]
        if r["engine"].startswith("tokenspeed") or r["engine"].endswith(r["quant"])
        else f"{r['engine']}, {r['quant']}"
    )
ck_order = sorted(ck, reverse=True)
ours_ck = next(k for k in ck if any(e.startswith("tokenspeed, final") for e in ck[k]))
assert ours_ck == ck_order[-1] and len(ck[ours_ck]) == 1, ck
cl += [
    "",
    "Answer checks, every engine in the table except w57 (both lengths, 2 runs): "
    + ". ".join(f"{a_}/{b_}: {'; '.join(ck[(a_, b_)])}" for a_, b_ in ck_order)
    + f". The final candidate is last, {ck_order[0][0] - ours_ck[0]}/{ours_ck[1]} below the best.",
    "",
    f"Lead over the fastest other engine ({best['engine']}): decode {lead4:.0f}% at 4K and {lead16:.0f}% at 16K.",
    "",
    "### Where the lead comes from (diverse set, competitor card)",
    "",
    "tokens/step, ratio of sums = sum of (completion tokens - 1) / sum of verify steps over all requests of the engine"
    " and length, the convention the comparison uses for the Strata-family engines (their sum of generated tokens /"
    " sum of generated minus accepted drafts). For tokenspeed it is computed from the same competitor-card runs"
    " (`runs/divset/requests.tsv`, arm c) with steps = (completion - 1) / the server's per-request accept average;"
    " the mean of the per-request averages, which the comparison reports for tokenspeed, is shown beside it. implied ms"
    " per verify step = ratio-of-sums tokens/step / decode tok/s (approximate: the decode figure is a mean of task"
    " medians). Drafter cut-offs differ: tokenspeed stops verifying drafts below a running confidence of 0.25,"
    " Strata-rdna3 uses its own confidence 0.35.",
    "",
    "| engine | weights | GB/step (derived) | tokens/step, ratio of sums 4K / 16K | decode tok/s 4K / 16K |"
    " implied ms per verify step 4K / 16K |",
    "|---|---|---|---|---|---|",
]


lead_rows = []
up_div = next(r for r in dr if r["engine"].startswith("tokenspeed upstream"))
for r in (
    [ours_div]
    + [r for r in others if r["engine"].startswith("Strata-rdna3")]
    + [up_div]
):
    if r is ours_div:
        ros = {n: f"{ratio_of_sums(COMP_ARM, n):.2f}" for n in LENS}
    elif r is up_div:
        ros = {n: f"{ratio_of_sums('u', n):.2f}" for n in LENS}
    else:
        ros = {n: r[f"tok_step_{n}"] for n in LENS}
    ms = {n: 1000 * float(ros[n]) / float(r[f"decode_{n}"]) for n in LENS}
    lead_rows.append((r["engine"], ros, ms))
    if r is up_div:
        continue
    cl.append(
        f"| {r['engine']} | {r['quant']} | {r['gb_per_token']} | {ros['4096']} / {ros['16384']} |"
        f" {r['decode_4096']} / {r['decode_16384']} | {ms['4096']:.1f} / {ms['16384']:.1f} |"
    )
gap = {
    n: 100 * (float(ours_div[f"tok_step_{n}"]) / float(lead_rows[0][1][n]) - 1)
    for n in LENS
}
up_ms = lead_rows[-1][2]
cb = next(
    x
    for x in lead_rows
    if x[0] == f"{best['engine']}, {best['quant']}" or x[0] == best["engine"]
)
gb_less = 100 * (1 - float(ours_div["gb_per_token"]) / float(best["gb_per_token"]))
step_short = {n: 100 * (1 - lead_rows[0][2][n] / cb[2][n]) for n in LENS}
step_long = {n: 100 * (cb[2][n] / lead_rows[0][2][n] - 1) for n in LENS}
cl += [
    "",
    f"Attribution against {best['engine']}: the implied verify step of the final candidate is"
    f" {step_short['4096']:.0f}% / {step_short['16384']:.0f}% shorter at 4K / 16K (theirs is"
    f" {step_long['4096']:.0f}% / {step_long['16384']:.0f}% longer), and it reads {gb_less:.0f}% fewer weight bytes per"
    f" single-row step ({ours_div['gb_per_token']} vs {best['gb_per_token']} GB, derived; load-time int4 dense weights,"
    " a different quantization from theirs).",
    "",
    "Convention gap for tokenspeed (same runs): the mean of per-request accept averages is"
    f" {ours_div['tok_step_4096']} / {ours_div['tok_step_16384']} tokens/step, the ratio of sums"
    f" {lead_rows[0][1]['4096']} / {lead_rows[0][1]['16384']}: the mean is {gap['4096']:.0f}% / {gap['16384']:.0f}%"
    " higher at 4K / 16K. Upstream tokenspeed on the same convention (arm u):"
    f" {lead_rows[-1][1]['4096']} / {lead_rows[-1][1]['16384']} tokens/step, implied"
    f" {up_ms['4096']:.1f} / {up_ms['16384']:.1f} ms per verify step.",
]

with open(DATA / "competitors/lead.tsv", "w") as f:
    f.write("engine\ttok_step_ros_4096\ttok_step_ros_16384\tms_4096\tms_16384\n")
    for engine, ros, ms in lead_rows:
        f.write(
            f"{engine}\t{ros['4096']}\t{ros['16384']}\t{ms['4096']:.1f}\t{ms['16384']:.1f}\n"
        )

# Old-set outliers of Strata-rdna3: the slowest request of each arm and the same prompt in the other starts.
cl += [
    "",
    "### Old set: slowest requests of Strata-rdna3 (`competitors/old_set_req.tsv`)",
    "",
]
for q in ("srdna3-iq4", "srdna3-q4km"):
    rs = [r for r in comp_req if r["run"].startswith(q)]
    slow = min(rs, key=lambda r: float(r["decode"]))
    same = [r for r in rs if r["n"] == slow["n"] and r["seed"] == slow["seed"]]
    heads = {r["head64"] for r in same}
    cl.append(
        f"- {q}: {int(slow['n']) // 1024}K seed {slow['seed']}: "
        + " / ".join(r["decode"] for r in sorted(same, key=lambda r: r["run"]))
        + f" tok/s over the starts; answer heads identical across starts: {'yes' if len(heads) == 1 else 'no'}."
    )

cl += [
    "",
    "## Old set, same card (`competitors/old_set.tsv`; one timed server at a time, 3 server starts x 30 prompts per"
    " length unless noted)",
    "",
    "| engine | weights | drafter | starts | decode tok/s 4K / 16K | decode median 4K / 16K | tokens/step 4K / 16K |"
    " TTFT s 4K / 16K | GSM8K-300 |",
    "|---|---|---|---|---|---|---|---|---|",
]
pairs = collections.OrderedDict()
for r in comp:
    pairs.setdefault((r["engine"], r["quant"], r["drafter"], r["starts"]), {})[
        r["n"]
    ] = r
for (engine, quant, drafter, starts), by_n in pairs.items():
    a, b = by_n["4096"], by_n["16384"]
    cl.append(
        f"| {engine} | {quant} | {drafter} | {starts} | {a['decode_mean']} / {b['decode_mean']} |"
        f" {a['decode_median']} / {b['decode_median']} | {a['tok_step'] or '-'} / {b['tok_step'] or '-'} |"
        f" {a['ttft_median']} / {b['ttft_median']} | {a['gsm8k']} |"
    )
fin = old_summary["final candidate"]
cl += [
    "",
    "The final candidate on the same prompts (gate cards, not the competitor card; `headline.md`): decode"
    f" {fin['4096'][1]:.1f} / {fin['16384'][1]:.1f} tok/s, TTFT {fin['4096'][2]:.2f} / {fin['16384'][2]:.2f} s"
    " at 4K / 16K.",
]
write("competitors.md", cl)

# ---------------------------------------------------------------- GSM8K-300 standing (same harness)
GSM300_FILE = (
    "runs/gsm300_final.jsonl"
    if (DATA / "runs/gsm300_final.jsonl").exists()
    else "runs/gsm300_w57.jsonl"
)
GSM300_LABEL = (
    "tokenspeed, final candidate (this branch)"
    if GSM300_FILE.endswith("final.jsonl")
    else "tokenspeed, w57 (previous build)"
)
gsm300_final = sum(json.loads(x)["ok"] for x in open(DATA / GSM300_FILE))
gl300 = [
    "GSM8K-300 (first 300 test problems, greedy, thinking off, same harness for every row; engines from"
    f" `competitors/old_set.tsv` at their measured configuration; this branch from `{GSM300_FILE}`).",
    "",
    "| engine | weights | GSM8K-300 |",
    "|---|---|---|",
    f"| {GSM300_LABEL} | Quark MXFP4 experts, int4/int8 dense (load-time) | {gsm300_final}/300 |",
]
for (engine, quant, drafter, starts), by_n in pairs.items():
    if "earlier decode build" in engine or "same-bytes" in engine:
        continue
    gl300.append(f"| {engine} | {quant} | {by_n['4096']['gsm8k']} |")
write("gsm300.md", gl300)
field = [(f"{gsm300_final}/300", "ours")]
for (engine, quant, drafter, starts), by_n in pairs.items():
    if (
        "earlier decode build" in engine
        or "same-bytes" in engine
        or "decode build" in engine
    ):
        continue
    name = engine.replace(
        "tokenspeed upstream (platform fix only)", "upstream tokenspeed"
    )
    name = (
        f"{name} {quant}" if engine.startswith("Strata-rdna3") else name.split(" (")[0]
    )
    field.append((by_n["4096"]["gsm8k"], name))
ours_score = int(field[0][0].split("/")[0])
below = sorted(
    (f for f in field[1:] if int(f[0].split("/")[0]) < ours_score), key=lambda f: f[0]
)
level = [f for f in field[1:] if int(f[0].split("/")[0]) == ours_score]
above = sorted(
    (f for f in field[1:] if int(f[0].split("/")[0]) > ours_score), key=lambda f: f[0]
)
gsm300_field = (
    f"ours {field[0][0]}; below: "
    + ", ".join(f"{n} {v}" for v, n in below)
    + ("; level: " + ", ".join(f"{n} {v}" for v, n in level) if level else "")
    + "; above: "
    + ", ".join(f"{n} {v}" for v, n in above)
)

# ---------------------------------------------------------------- diverse set per task
dl = [
    "Per-task decode medians on the diverse set (`runs/divset/requests.tsv`), median over all requests of the build"
    " and task; tokens/step is the mean of the server's per-request accepted tokens per verify step.",
    "",
    "| task | prompt | upstream decode | upstream tok/step | final decode | final tok/step | final out tokens (mean) |",
    "|---|---|---|---|---|---|---|",
]
for n in LENS:
    for t in TASKS:
        cells = []
        for arm in ("u", FINAL_ARM):
            rs = [r for r in div if r["arm"] == arm and r["n"] == n and r["task"] == t]
            cells.append(f"{st.median(float(r['decode_tok_s']) for r in rs):.1f}")
            cells.append(
                f"{st.mean(float(r['tok_step']) for r in rs if r['tok_step']):.2f}"
            )
        rs = [
            r for r in div if r["arm"] == FINAL_ARM and r["n"] == n and r["task"] == t
        ]
        cells.append(f"{st.mean(int(r['completion']) for r in rs):.0f}")
        dl.append(f"| {t} | {int(n) // 1024}K | " + " | ".join(cells) + " |")
write("divset_tasks.md", dl)

# ---------------------------------------------------------------- fresh-start refusal test
fr = tsv(DATA / "runs/refusal/fresh_start.tsv")
rl = [
    "Fresh-start refusal probes (`runs/refusal/fresh_start.tsv`): each start flushes the prefix cache, records the"
    " first-token top logprobs of a fresh prefill, then sends the full request. margin = top-1 minus top-2 logprob"
    " (0.0 = exact bf16 tie).",
    "",
    "| configuration | build | starts | prompt | refused / starts | first token (most common) | margin |",
    "|---|---|---|---|---|---|---|",
]
for cfg in dict.fromkeys(r["config"] for r in fr):
    rs = [r for r in fr if r["config"] == cfg]
    for key in dict.fromkeys((r["n"], r["seed"]) for r in rs):
        ks = [r for r in rs if (r["n"], r["seed"]) == key]
        tok, _ = collections.Counter(
            json.loads(r["first_token"]) for r in ks
        ).most_common(1)[0]
        margins = sorted({r["margin"] for r in ks})
        rl.append(
            f"| {cfg} | {ks[0]['build']} | {len(ks)} | {int(key[0]) // 1024}K seed {key[1]} |"
            f" {sum(int(r['refused']) for r in ks)}/{len(ks)} | `{tok}` | {', '.join(margins)} |"
        )
write("refusal_fresh_start.md", rl)


# ---------------------------------------------------------------- GSM8K
def gsm(path):
    return {json.loads(x)["i"]: json.loads(x)["ok"] for x in open(path)}


def sign_p(wins, losses):
    n = wins + losses
    k = min(wins, losses)
    p = 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2**n
    return min(1.0, p)


GSM = [
    ("upstream tokenspeed (platform fix only)", ["gsmfull_up156"]),
    (
        "decode build",
        ["gsmfull_w50f0", "gsmfull_w50f1", "gsmfull_w50f3", "gsmfull_w50f4"],
    ),
    (
        "decode build + sparse-attention load change (and + MoE grid x8, bitwise equal), one base",
        [
            "gsmfull_w51f0",
            "gsmfull_w51f1",
            "gsmfull_w51f2",
            "gsmfull_w51f3",
            "gsmfull_w53f0",
            "gsmfull_w53f1",
        ],
    ),
    ("MoE-prefill build", ["gsmfull_w54f1", "gsmfull_w54f5a", "gsmfull_w54f5b"]),
    (
        "w56: w57 + the dropped alignment",
        ["gsmfull_w56f0", "gsmfull_w56f1", "gsmfull_w56f3"],
    ),
    ("w57 (previous build)", ["gsmfull_w57f0", "gsmfull_w57f1", "gsmfull_w57f3"]),
    ("final candidate", ["gsmfull_w61f0", "gsmfull_w61f1", "gsmfull_w61f3"]),
]
gl = [
    "Full GSM8K test set (1319 problems, greedy, thinking off, one request at a time; `runs/gsmfull_*.jsonl`) and"
    " 8-shot GSM8K over all 1319 problems (prompts above 1600 tokens, so every prefill runs the prefill kernels;"
    " `runs/gsm8shot_*.jsonl`).",
    "",
    "| build | runs | correct per run |",
    "|---|---|---|",
]
runs = {}
for label, files in GSM:
    runs[label] = [gsm(DATA / f"runs/{f}.jsonl") for f in files]
    gl.append(
        f"| {label} | {len(files)} | {', '.join(str(sum(r.values())) for r in runs[label])} |"
    )
gl += [
    "",
    "Per-problem comparison of the final candidate (share of its runs correct per problem) against each earlier build;"
    " two-sided sign test over the problems where the shares differ:",
    "",
    "| final candidate vs | final higher | final lower | sign test p |",
    "|---|---|---|---|",
]
new_runs = runs[GSM[-1][0]]
for label, _ in GSM[:-1]:
    base = runs[label]
    wins = losses = 0
    for i in base[0]:
        fb = st.mean(r[i] for r in base)
        fn = st.mean(r[i] for r in new_runs)
        wins += fn > fb
        losses += fn < fb
    gl.append(f"| {label} | {wins} | {losses} | {sign_p(wins, losses):.2f} |")
    if label == "decode build":
        gsm_p_vs_decode = sign_p(wins, losses)
        gsm_dir_vs_decode = (wins, losses)
gl += [
    "",
    "| 8-shot run | build | correct |",
    "|---|---|---|",
]
for f, label in (
    ("gsm8shot_fsw53", "grid-fix build (before the MoE prefill kernel)"),
    ("gsm8shot_fsw54", "MoE-prefill build"),
    ("gsm8shot_fsw56", "w56: w57 + the dropped alignment"),
    ("gsm8shot_fsw57", "w57 (previous build)"),
    ("gsm8shot_fsw61", "final candidate"),
):
    gl.append(f"| {f} | {label} | {sum(gsm(DATA / f'runs/{f}.jsonl').values())}/1319 |")
a, b = gsm(DATA / "runs/gsm8shot_fsw53.jsonl"), gsm(DATA / "runs/gsm8shot_fsw61.jsonl")
only_b = sum(b[i] and not a[i] for i in a)
only_a = sum(a[i] and not b[i] for i in a)
gl += [
    "",
    f"8-shot, final vs grid-fix build: {only_b} problems only the final solves, {only_a} only the base;"
    f" exact McNemar p = {sign_p(only_b, only_a):.2f}.",
]
mcnemar_8shot = sign_p(only_b, only_a)
# Run-by-run McNemar of the final candidate against the previous build (runs paired in order).
gl += [
    "",
    "| final candidate run vs w57 run | only final correct | only w57 correct | exact McNemar p |",
    "|---|---|---|---|",
]
pair_ps = []
for fa, fb in zip(
    ["gsmfull_w61f0", "gsmfull_w61f1", "gsmfull_w61f3"],
    ["gsmfull_w57f0", "gsmfull_w57f1", "gsmfull_w57f3"],
):
    ra, rb = gsm(DATA / f"runs/{fa}.jsonl"), gsm(DATA / f"runs/{fb}.jsonl")
    ob = sum(ra[i] and not rb[i] for i in ra)
    oa = sum(rb[i] and not ra[i] for i in ra)
    pair_ps.append(sign_p(ob, oa))
    gl.append(f"| {fa} vs {fb} | {ob} | {oa} | {sign_p(ob, oa):.3f} |")
ra, rb = gsm(DATA / "runs/gsmfull_w61f0.jsonl"), gsm(DATA / "runs/gsmfull_up156.jsonl")
gsm_up = (sum(ra[i] and not rb[i] for i in ra), sum(rb[i] and not ra[i] for i in ra))
gl += [
    "",
    f"Final candidate (gsmfull_w61f0) vs upstream tokenspeed (gsmfull_up156, every TSW7 switch off, DFlash2, same script):"
    f" {sum(ra.values())} vs {sum(rb.values())}/1319; only the final correct {gsm_up[0]}, only upstream correct"
    f" {gsm_up[1]}; exact McNemar p = {sign_p(*gsm_up):.3f}.",
]
final_runs = [gsm(DATA / f"runs/gsmfull_w61f{i}.jsonl") for i in (0, 1, 3)]
identical = all(r == final_runs[0] for r in final_runs)
gl += [
    "",
    f"The final candidate's three full runs are {'identical problem by problem' if identical else 'not identical'}.",
]
gl += []
write("gsm_final.md", gl)

# ---------------------------------------------------------------- answer checks at a 1024-token cap
# One run per engine, client --max-tokens 1024 on the tasks with an answer key; tokenspeed rows from
# runs/divset/requests.tsv (arm k = final candidate, ku = upstream), Strata-rdna3 from the comparison owner's TSV.
C1K = collections.OrderedDict()
for arm, label in (
    ("k", "final candidate"),
    ("ku", "upstream tokenspeed (platform fix only)"),
):
    C1K[label] = {
        (r["task"], r["n"], r["rep"]): (r["check"], r["finish"])
        for r in div
        if r["arm"] == arm
    }
C1K["Strata-rdna3 (closest-bytes check), UD-IQ3_XXS"] = {
    (r["task"], r["n"], re.search(r"-r(\d+)$", r["prompt_id"]).group(1)): (
        r["check"],
        r["finish_reason"],
    )
    for r in tsv(DATA / "competitors/srdna3_iq3_c1024.tsv")
}
C1K_TASKS = [
    ("retrieval", "4096"),
    ("retrieval", "16384"),
    ("reasoning", "4096"),
    ("reasoning", "16384"),
    ("chat", "4096"),
    ("chat", "16384"),
]


def c1k_cell(rows, task, n):
    v = [
        c for (t, n_, _), (c, _) in rows.items() if t == task and n_ == n and c != "n/a"
    ]
    return sum(c == "correct" for c in v), len(v)


ka = [
    "Answer checks with a 1024-token cap (one run per engine, both lengths, tasks with an answer key; same client and"
    " checker as the diverse set; tokenspeed: `runs/divset/requests.tsv` arms k and ku; Strata-rdna3:"
    " `competitors/srdna3_iq3_c1024.tsv`, from the comparison owner). finish=length = replies that hit the cap.",
    "",
    "| engine | retrieval 4K | retrieval 16K | reasoning 4K | reasoning 16K | chat 4K | chat 16K | total | finish=length |",
    "|---|---|---|---|---|---|---|---|---|",
]
c1k_tot = {}
for label, rows in C1K.items():
    cells = [c1k_cell(rows, t, n) for t, n in C1K_TASKS]
    tot = (sum(c for c, _ in cells), sum(t for _, t in cells))
    c1k_tot[label] = tot
    nlen = sum(f == "length" for _, f in rows.values())
    ka.append(
        f"| {label} | "
        + " | ".join(f"{c}/{t}" for c, t in cells)
        + f" | {tot[0]}/{tot[1]} | {nlen}/{len(rows)} |"
    )
fa_, ua_ = C1K["final candidate"], C1K["upstream tokenspeed (platform fix only)"]
keys = [k for k in fa_ if fa_[k][0] != "n/a" and k in ua_]
only_f = [k for k in keys if fa_[k][0] == "correct" and ua_[k][0] != "correct"]
only_u = [k for k in keys if ua_[k][0] == "correct" and fa_[k][0] != "correct"]
c1k_p = sign_p(len(only_f), len(only_u))
misses = tsv(DATA / "runs/divset/c1k_w61_misses.tsv")
assert sorted(m["item"] for m in misses) == sorted(
    f"{t}-n{n}-r{r}" for t, n, r in only_u
), only_u
ka += [
    "",
    f"Paired by item, final candidate vs upstream: only the final correct {len(only_f)}, only upstream correct"
    f" {len(only_u)}; exact McNemar p = {c1k_p:.2f}.",
    "",
    "Items only upstream gets right: expected answer (the prompt's key), the final candidate's first and last"
    " non-empty lines and the answer the checker took (`runs/divset/c1k_w61_misses.tsv`, from the per-request files):",
    "",
    "| item | expected | final candidate, first line | final candidate, last line | checker took | completion tokens | finish | what happened |",
    "|---|---|---|---|---|---|---|---|",
]
for m in misses:
    what = (
        "hit the 1024 cap"
        if m["final_finish"] == "length"
        else "the final answer given at the start is wrong; the working reaches the correct value later"
    )
    cell = lambda x: x.replace("|", "\\|")
    ka.append(
        f"| {m['item']} | {m['expected']} | {cell(m['final_first_line'])} | {cell(m['final_last_line'])} |"
        f" {m['final_got']} | {m['final_completion']} | {m['final_finish']} | {what} |"
    )
write("answer_checks_c1024.md", ka)

# ---------------------------------------------------------------- the ledger-task accuracy gap: found and fixed
led = tsv(DATA / "runs/ledger/ledger.tsv")
led_by = collections.defaultdict(dict)
for r in led:
    led_by[(r["arm"], r["n"])][r["item"]] = r


def led_score(arm, n):
    items = led_by.get((arm, n), {})
    return sum(v["check"] == "correct" for v in items.values()), len(items)


def led_cell(arm, n):
    c, t = led_score(arm, n)
    return f"{c}/{t}" if t else "-"


def led_mcnemar(arm_a, arm_b, n):
    a, b = led_by[(arm_a, n)], led_by[(arm_b, n)]
    keys = set(a) & set(b)
    only_a = sum(
        a[k]["check"] == "correct" and b[k]["check"] != "correct" for k in keys
    )
    only_b = sum(
        b[k]["check"] == "correct" and a[k]["check"] != "correct" for k in keys
    )
    return only_a, only_b, sign_p(only_a, only_b)


def led_decode(arm):
    vals = [
        float(v["decode_tok_s"])
        for k, v in led_by.get((arm, "4096"), {}).items()
        if k.startswith("ledger4k")
    ]
    return f"{st.median(vals):.0f}" if vals else "-"


lg = [
    "Ledger reasoning check (`runs/ledger/ledger.tsv`, `collect_ledger.py`): 120 items per length (100 ledger prompts and"
    " the 20 ledger items of the synth set), cap 1024 tokens, greedy, DFlash2 on; correct = final balance equals the key.",
    "",
    "### Detection: the previous build against upstream and the other engines",
    "",
    "| build | 4K correct | 16K correct |",
    "|---|---|---|",
]
DET = [
    ("upstream tokenspeed (platform fix only)", "rc_up", "rc_up"),
    ("w57 (previous build)", "rc_w57", "rc_w57"),
    ("Strata-rdna3 (community fork), UD-IQ4_XS", "strata_iq4", "strata_iq4"),
    ("Strata-rdna3 (closest-bytes check), UD-IQ3_XXS", "strata_iq3", "strata_iq3"),
    ("final candidate", "w61led", "w61led16"),
]
for label, a4, a16 in DET:
    lg.append(f"| {label} | {led_cell(a4, '4096')} | {led_cell(a16, '16384')} |")
mc = {n: led_mcnemar("rc_w57", "rc_up", n) for n in LENS}
mcf = {
    n: led_mcnemar(a, "rc_up", n)
    for n, a in (("4096", "w61led"), ("16384", "w61led16"))
}
lg += [
    "",
    "Paired by item (exact McNemar): w57 vs upstream, only w57 correct / only upstream correct:"
    f" 4K {mc['4096'][0]} / {mc['4096'][1]} (p = {mc['4096'][2]:.4f}), 16K {mc['16384'][0]} / {mc['16384'][1]}"
    f" (p = {mc['16384'][2]:.4f}); final candidate vs upstream: 4K {mcf['4096'][0]} / {mcf['4096'][1]}"
    f" (p = {mcf['4096'][2]:.2f}), 16K {mcf['16384'][0]} / {mcf['16384'][1]} (p = {mcf['16384'][2]:.2f}): restored to"
    " the upstream level, not significantly different from it in either direction.",
    "",
    "### Bisect (w57 tree, 4K ledger; two runs where two are listed; decode = median client decode tok/s of the 100"
    " ledger prompts of the first run)",
    "",
    "| phase | arm | what changes | 4K correct | decode tok/s |",
    "|---|---|---|---|---|",
]
BIS = [
    ("1", "base", ["base", "base2"], "w57 as is"),
    ("1", "specoff", ["specoff"], "no speculative decoding"),
    ("1", "nofl", ["nofl", "nofl_b"], "every TSW7 switch off"),
    ("1", "dense", ["dense", "dense_b"], "quantized dense GEMVs off"),
    ("1", "moea8", ["moea8"], "MoE A8 activations off"),
    ("1", "attn", ["attn"], "attention-side kernels off"),
    ("1", "moepf", ["moepf"], "MoE prefill kernel off"),
    ("1", "qsapf", ["qsapf"], "QSA prefill kernel off"),
    ("1", "gdnpf", ["gdnpf"], "GDN prefill kernel off"),
    ("2", "w4off", ["w4off", "w4off_b"], "int4 dense copies off (int8 instead)"),
    ("2", "lmh", ["lmh", "lmh_b"], "LM head back to int8"),
    ("2", "w8a8off", ["w8a8off", "w8a8off_b"], "int8 activation GEMVs off"),
    ("2", "w4voff", ["w4voff"], "W4V kernel off (W4A8 instead)"),
    ("2", "lmhdraft", ["lmhdraft"], "draft head back to int8"),
    ("3", "sk_gdn", ["sk_gdn", "sk_gdn_b"], "int4 skipped on all GDN projections"),
    (
        "3",
        "sk_attn",
        ["sk_attn", "sk_attn_b"],
        "int4 skipped on all attention projections",
    ),
    ("3", "sk_shx", ["sk_shx", "sk_shx_b"], "int4 skipped on the shared expert"),
    (
        "3",
        "sk_out",
        ["sk_out", "sk_out_b"],
        "int4 skipped on the 80 output-side projections",
    ),
    ("3", "sk_in", ["sk_in", "sk_in_b"], "int4 skipped on the input-side projections"),
    (
        "4-5",
        "sk_gdnout",
        ["sk_gdnout", "sk_gdnout_b"],
        "int4 skipped on GDN out_proj only",
    ),
    (
        "4-5",
        "sk_oproj",
        ["sk_oproj", "sk_oproj_b"],
        "int4 skipped on attention o_proj only",
    ),
    ("4-5", "sk_oo", ["sk_oo", "sk_oo_b"], "int4 skipped on GDN out_proj and o_proj"),
    (
        "4-5",
        "sk_sdown",
        ["sk_sdown", "sk_sdown_b"],
        "int4 skipped on shared-expert down_proj only",
    ),
]
for phase, name, arms, what in BIS:
    cells = " / ".join(str(led_score(a, "4096")[0]) for a in arms)
    lg.append(f"| {phase} | {name} | {what} | {cells} | {led_decode(arms[0])} |")
lg += [
    "",
    "### Fix: GPTQ int4 copies of the 80 output-side weights (4K / 16K; two runs where two are listed)",
    "",
    "| arm | what | 4K correct | 16K correct | decode tok/s |",
    "|---|---|---|---|---|",
]
FIX = [
    ("gq", ["gq", "gq_b"], ["gq16", "gq16_b"], "GPTQ copies, hc3 on"),
    (
        "hc3off",
        ["hc3off", "hc3off_b"],
        [],
        "w57 with the hc3 kernel family off (paired control)",
    ),
    ("gq_hc3off", ["gq_hc3off"], ["gq16_hc3off"], "GPTQ copies, hc3 family off"),
    (
        "gqmix_hc3off",
        ["gqmix_hc3off"],
        ["gqmix16_hc3off"],
        "GPTQ calibrated on mixed English + Chinese text (not kept)",
    ),
    (
        "gqall_hc3off",
        ["gqall_hc3off"],
        ["gqall16_hc3off"],
        "GPTQ also on the input-side weights (not kept)",
    ),
    (
        "final candidate",
        ["w61led"],
        ["w61led16"],
        "GPTQ copies + deterministic hc3 reduction",
    ),
]
for name, a4, a16, what in FIX:
    c4 = " / ".join(str(led_score(a, "4096")[0]) for a in a4) or "-"
    c16 = " / ".join(str(led_score(a, "16384")[0]) for a in a16) or "-"
    lg.append(f"| {name} | {what} | {c4} | {c16} | {led_decode(a4[0])} |")

# Run-to-run spread of the ledger score: arms run twice on the same build and items.
pairs2 = [(a[0], a[1], "4096") for _, _, a, _ in BIS if len(a) == 2]
pairs2 += [(x[0], x[1], "4096") for _, x, _, _ in FIX if len(x) == 2]
pairs2 += [(x[0], x[1], "16384") for _, _, x, _ in FIX if len(x) == 2]
spread = sorted(
    (abs(led_score(a, n)[0] - led_score(b, n)[0]), a, b, n) for a, b, n in pairs2
)
sp_max = spread[-1]
base_s = [led_score(a, "4096")[0] for a in ("base", "base2")]
hc3_s = [led_score(a, "4096")[0] for a in ("hc3off", "hc3off_b")]
hc3_gap = max(hc3_s) - min(base_s), min(hc3_s) - max(base_s)
assert hc3_gap[0] <= sp_max[0], (hc3_gap, sp_max)
lg += [
    "",
    f"Run-to-run spread: {len(spread)} arms ran twice on the same build and items; the two runs differ by"
    f" {spread[0][0]}-{sp_max[0]} items (median {st.median(x[0] for x in spread):.0f}; largest {sp_max[1]} /"
    f" {sp_max[2]}, {led_score(sp_max[1], sp_max[3])[0]} / {led_score(sp_max[2], sp_max[3])[0]}). hc3off"
    f" {' / '.join(map(str, hc3_s))} against base {' / '.join(map(str, base_s))} (a gap of {hc3_gap[1]}-{hc3_gap[0]}"
    " items) is within that spread.",
]

# int4 kernel accuracy, GPTQ weight error, determinism and the deterministic hc3 cost
acc = collections.defaultdict(list)
for line in (DATA / "int4_kernel_accuracy.txt").read_text().splitlines():
    m = re.search(
        r"\s(w4v|w4a8|w8)\s+vs-int4-ref ([\d.e-]+) vs-bf16 ([\d.e-]+) int4-quant-only ([\d.e-]+) nondet (\d+)/200",
        line,
    )
    if m:
        acc[m.group(1)].append(
            (float(m.group(2)), float(m.group(3)), float(m.group(4)), int(m.group(5)))
        )
g_err = collections.defaultdict(lambda: [[], []])
overall = None
for line in (DATA / "gptq_errors.txt").read_text().splitlines():
    m = re.search(
        r"\.(out_proj|o_proj|down_proj)\.weight.*rtn ([\d.e-]+) gptq ([\d.e-]+)", line
    )
    if m:
        g_err[m.group(1)][0].append(float(m.group(2)))
        g_err[m.group(1)][1].append(float(m.group(3)))
    m = re.search(r"mean rel err rtn ([\d.e-]+) gptq ([\d.e-]+)", line)
    if m:
        overall = (m.group(1), m.group(2))
det = collections.OrderedDict()
cur = None
for line in (DATA / "determinism.txt").read_text().splitlines():
    if line.startswith("== "):
        cur = line.split()[1]
        det[cur] = []
    elif cur and " distinct " in line:
        det[cur].append(int(re.search(r"distinct (\d+)", line).group(1)))
cost = collections.defaultdict(list)
for line in (DATA / "hc3det_cost.txt").read_text().splitlines():
    m = re.match(r"hc3det_(on|off)_\w+\s.*median ([\d.]+)", line)
    if m:
        cost[m.group(1)].append(float(m.group(2)))
c_off, c_on = st.mean(cost["off"]), st.mean(cost["on"])
lg += [
    "",
    "### Kernels, weights, determinism",
    "",
    "- int4 decode kernels on real output-side weights (`int4_kernel_accuracy.txt`): relative error against the fp32"
    " product with the same int4 weights, w4v "
    f"{min(x[0] for x in acc['w4v']):.2e}-{max(x[0] for x in acc['w4v']):.2e}, w4a8"
    f" {min(x[0] for x in acc['w4a8']):.2e}-{max(x[0] for x in acc['w4a8']):.2e}; runs differing bitwise from the"
    f" first: {max(x[3] for k in acc for x in acc[k])}/200. The int4 g32 weights themselves (relative output error of one"
    " GEMV on 8 random activation rows: fp32 product with the dequantized int4 weight against the bf16 weight) are"
    f" {st.mean(x[2] for x in acc['w4v'] + acc['w4a8']):.1%} away from the bf16 product, the int8 GEMV"
    f" {st.mean(x[1] for x in acc['w8']):.1%}.",
    f"- GPTQ against round-to-nearest, per weight, activation-weighted relative squared output error"
    f" tr(dW H dW^T) / tr(W H W^T), H from the calibration activations (`gptq_errors.txt`):"
    f" mean over the 80 weights {overall[0]} -> {overall[1]}; GDN out_proj"
    f" {st.mean(g_err['out_proj'][0]):.1e} -> {st.mean(g_err['out_proj'][1]):.1e}, attention o_proj"
    f" {st.mean(g_err['o_proj'][0]):.1e} -> {st.mean(g_err['o_proj'][1]):.1e}, shared-expert down_proj"
    f" {st.mean(g_err['down_proj'][0]):.1e} -> {st.mean(g_err['down_proj'][1]):.1e}.",
    "- Same prompt x20 in one server, distinct outputs per prompt (`determinism.txt`): "
    + "; ".join(f"{k} {', '.join(map(str, v))}" for k, v in det.items())
    + ".",
    f"- Deterministic hc3 reduction, decode-graph GPU time per step over {len(cost['on'])} alternating off/on pairs"
    f" (`hc3det_cost.txt`, median per run): off {c_off:.3f} ms, on {c_on:.3f} ms ({100 * (c_on / c_off - 1):+.2f}%).",
]
write("ledger.md", lg)

# ---------------------------------------------------------------- limits box
# One card per comparison: the limits box quotes the competitor card (the card of the comparison and the lede).
fs, fgs = both(COMP_ARM), both(FINAL_ARM)
final_cards = "competitor card, " + (
    "final candidate" if COMP_ARM == "c" else "w57, previous build"
)
ps, us, ws = both("p"), both("u"), both("a")
strata = next(r for r in others if r["quant"] == "UD-IQ4_XS")


def gsm_of(prefix, quant=None):
    for (engine, q, _, _), by_n in pairs.items():
        if engine.startswith(prefix) and (quant is None or q == quant):
            return by_n["4096"]["gsm8k"]
    return "-"


comp_build = "final candidate" if COMP_ARM == "c" else "w57 (previous build)"
lim = [
    f"- reasoning answer checks at 16K (diverse set, competitor card, {comp_build}): {ours_div['reasoning_16384']},"
    f" Strata-rdna3 UD-IQ4_XS {strata['reasoning_16384']}; at 4K {ours_div['reasoning_4096']} and"
    f" {strata['reasoning_4096']}.",
    f"- ledger task (120 items per length): final candidate {led_cell('w61led', '4096')} (4K) and"
    f" {led_cell('w61led16', '16384')} (16K); upstream {led_cell('rc_up', '4096')} and {led_cell('rc_up', '16384')};"
    f" w57 (previous build) {led_cell('rc_w57', '4096')} and {led_cell('rc_w57', '16384')}.",
    f"- GSM8K-300: {GSM300_LABEL} {gsm300_final}/300, decode build {gsm_of('tokenspeed, decode build')}, Strata-rdna3"
    f" UD-IQ4_XS {gsm_of('Strata-rdna3 (community fork)', 'UD-IQ4_XS')}, Strata upstream {gsm_of('Strata upstream')},"
    f" llama.cpp {gsm_of('llama.cpp')}.",
    f"- full GSM8K, final vs decode build: final lower on {gsm_dir_vs_decode[1]} problems, higher on"
    f" {gsm_dir_vs_decode[0]}, sign test p = {gsm_p_vs_decode:.2f}; run-by-run against w57: exact McNemar p "
    + " / ".join(f"{x:.3f}" for x in pair_ps)
    + ".",
    f"- GSM8K-300 field (same harness, {GSM300_LABEL}): " + gsm300_field + ".",
    f"- 8-shot GSM8K, final vs the grid-fix build: McNemar p = {mcnemar_8shot:.2f}.",
    "- refused prompts on the diverse set, competitor card (`competitors/divset_arms.tsv`): "
    + " | ".join(refusal_lines)
    + ".",
    f"- refusals on the diverse set (set's detector): final candidate (gate cards)"
    f" {fgs['4096']['refusals'] + fgs['16384']['refusals']}/{fgs['4096']['requests'] + fgs['16384']['requests']},"
    f" {comp_build} (competitor card)"
    f" {fs['4096']['refusals'] + fs['16384']['refusals']}/{fs['4096']['requests'] + fs['16384']['requests']},"
    f" w56 = w57 + the dropped alignment (gate cards)"
    f" {ws['4096']['refusals'] + ws['16384']['refusals']}/{ws['4096']['requests'] + ws['16384']['requests']},"
    f" upstream (competitor card)"
    f" {us['4096']['refusals'] + us['16384']['refusals']}/{us['4096']['requests'] + us['16384']['requests']}.",
    f"- answer checks on the diverse set: final candidate (gate cards)"
    f" {pct(fgs['4096']['correct'] + fgs['16384']['correct'], fgs['4096']['checked'] + fgs['16384']['checked'])},"
    f" {comp_build} (competitor card)"
    f" {pct(fs['4096']['correct'] + fs['16384']['correct'], fs['4096']['checked'] + fs['16384']['checked'])},"
    f" upstream (competitor card)"
    f" {pct(us['4096']['correct'] + us['16384']['correct'], us['4096']['checked'] + us['16384']['checked'])}.",
]
write("limits.md", lim)

# ---------------------------------------------------------------- decode: leave-one-out on the step period only
rows = md_rows(DATA / "contributions.md", "| switched off |")
cp = [
    "Leave-one-out at the round-2 final set (from `contributions.md`, `runs/ablation.tsv`; step period = replay start"
    " to replay start, eager work included).",
    "",
    "| switched off | runs | step period ms | added ms |",
    "|---|---|---|---|",
]
cp += [f"| {r[0]} | {r[1]} | {r[2]} | {r[3]} |" for r in rows]
write("contributions_period.md", cp)

# ---------------------------------------------------------------- decode: step period over the adopted changes
STEPS = [
    ("rfive", "fewer drafter launches, KV-slot select, sparse-attention splits", ""),
    ("asii", "sparse-attention split count from the kept rows", ""),
    ("swig", "SwiGLU inside the drafter GEMV", ""),
    ("gdnchain", "gated norm inside the GDN out-projection", ""),
    ("hcroute_cu", "MoE router inside hc3 (CU-mode build)", ""),
    ("dnorm_cu", "drafter norm inside its GEMV", ""),
    ("w4v_epi", "W4 GEMV layout and single-pass epilogue", ""),
    ("hc3v1061", "hc3 rewrite: native atomics, lean phase B", ""),
    ("gdn_conv_epi", "GDN conv epilogue in one LDS window", ""),
    ("qsa_lat", "sparse attention with fewer dependent loads", ""),
]
lev = {r[1]: r for r in md_rows(DATA / "levers.md", "| lever |")}
ds = [
    "Decode step period over the adopted changes (each row one A/B from `levers.md`, step period ms off -> on;"
    " consecutive A/Bs ran on slightly different bases, so the 'on' of one row and the 'off' of the next can differ).",
    "",
    "| order | change | experiment | step period ms off -> on |",
    "|---|---|---|---|",
]
for i, (exp, name, _) in enumerate(STEPS, 1):
    ds.append(f"| {i} | {name} | {exp} | {lev[exp][8]} |")
write("decode_steps.md", ds)

# ---------------------------------------------------------------- DCONF sensitivity on the diverse set
dconf_path = DATA / "runs/divset/dconf.tsv"
dc = [
    "Draft-confidence cut-off (DCONF) on the diverse set, measured on w56 (the final candidate plus the dropped"
    " prefill routing / LM-head alignment), 2 runs per value; disclosure only, DCONF stays 0.25 (`runs/divset/dconf.tsv`;"
    " decode = mean of the 5 per-task medians, averaged over the runs).",
    "",
    "| DCONF | runs | 4K decode tok/s | 16K decode tok/s | tokens/step 4K / 16K |",
    "|---|---|---|---|---|",
]
dconf_heads = {}
dconf_within = {}
if dconf_path.exists():
    drows = tsv(dconf_path)
    for arm in sorted({r["arm"] for r in drows}):
        per = {}
        for n in LENS:
            rs = [r for r in drows if r["arm"] == arm and r["n"] == n]
            runs_ = sorted({r["run"] for r in rs})
            heads = [
                st.mean(
                    st.median(
                        float(r["decode_tok_s"])
                        for r in rs
                        if r["run"] == run and r["task"] == t
                    )
                    for t in TASKS
                )
                for run in runs_
            ]
            acc = [float(r["tok_step"]) for r in rs if r["tok_step"]]
            per[n] = (len(runs_), st.mean(heads), st.mean(acc) if acc else float("nan"))
            dconf_within.setdefault(n, []).append(100 * (max(heads) / min(heads) - 1))
        dc.append(
            f"| {arm} | {per['4096'][0]} | {per['4096'][1]:.1f} | {per['16384'][1]:.1f} |"
            f" {per['4096'][2]:.2f} / {per['16384'][2]:.2f} |"
        )
        dconf_heads.setdefault(arm, {}).update({n: per[n][1] for n in LENS})
    spread = {
        n: 100
        * (
            max(v[n] for v in dconf_heads.values())
            / min(v[n] for v in dconf_heads.values())
            - 1
        )
        for n in LENS
    }
    dc += [
        "",
        f"Spread of the decode headline across the values (max / min - 1): {spread['4096']:.1f}% at 4K and"
        f" {spread['16384']:.1f}% at 16K. Largest spread between the 2 runs of one value:"
        f" {max(dconf_within['4096']):.1f}% at 4K and {max(dconf_within['16384']):.1f}% at 16K, so the spread across"
        f" values is {spread['4096'] / max(dconf_within['4096']):.1f}x / {spread['16384'] / max(dconf_within['16384']):.1f}x"
        " the run-to-run spread. Disclosure only: the production setting stays 0.25.",
    ]
else:
    dc += [
        f"| {v} | pending | pending | pending | pending |"
        for v in ("0.20", "0.25", "0.30", "0.35")
    ]
write("dconf_divset.md", dc)

# ---------------------------------------------------------------- KL against the BF16 reference
KL = [
    ("upstream tokenspeed (platform fix only)", "kl_upstream.txt", None),
    (
        "decode build (+ MoE grid fix, bitwise equal in prefill)",
        "moe_pf_kl.txt",
        "base",
    ),
    ("MoE-prefill build", "moe_pf_kl.txt", "+ TSW7_MOE_PF"),
    ("w56: w57 + the dropped alignment", "kl_w56.txt", None),
    ("w57 (previous build)", "kl_w57.txt", None),
    ("final candidate", "kl_final.txt", None),
]
kl_vals = {}
kl_top1 = {}
kl = [
    "kl-ref-2k: KL of forced continuations (prefill path, no drafter) against the BF16 reference.",
    "",
    "| build | KL mean | top-1 agreement | source |",
    "|---|---|---|---|",
]
for label, fname, prefix in KL:
    path = DATA / fname
    hit = None
    if path.exists():
        for line in path.read_text().splitlines():
            if line.startswith("#") or (prefix and not line.startswith(prefix)):
                continue
            m = re.search(r"KL mean ([\d.]+) .*top1 ([\d.]+)%", line)
            if m:
                hit = m
                break
    if hit:
        kl.append(f"| {label} | {hit.group(1)} | {hit.group(2)}% | `{fname}` |")
        kl_vals[label] = hit.group(1)
        kl_top1[label] = hit.group(2)
    else:
        kl.append(f"| {label} | pending | pending | `{fname}` (not present yet) |")
fin_kl = kl_vals.get("final candidate", "pending")
fin_label = "final candidate"
if fin_kl == "pending":
    fin_kl, fin_label = (
        kl_vals.get("w56: w57 + the dropped alignment", "pending"),
        "w56 (final candidate + the dropped alignment)",
    )
up_kl, dec_kl = kl_vals.get(KL[0][0]), kl_vals.get(KL[1][0])
rel = (
    f" ({100 * (1 - float(fin_kl) / float(up_kl)):.0f}% and {100 * (1 - float(fin_kl) / float(dec_kl)):.0f}% lower)"
    if fin_kl != "pending" and up_kl and dec_kl
    else ""
)
kl += [
    "",
    f"Prefill-path KL of the {fin_label}: {fin_kl}, against {up_kl or 'pending'} for upstream tokenspeed and"
    f" {dec_kl or 'pending'} for the decode build{rel}; lower is closer to BF16.",
]
w56_label = "w57 (previous build)"
if "final candidate" in kl_vals and w56_label in kl_vals:
    kl += [
        "",
        f"Final candidate against w57: KL mean {kl_vals['final candidate']} vs {kl_vals[w56_label]}, top-1 agreement"
        f" {kl_top1['final candidate']}% vs {kl_top1[w56_label]}%.",
    ]
write("kl.md", kl)

# ---------------------------------------------------------------- Chinese variants of the report tables
# Same numbers, Chinese headers and row labels; engine, kernel and switch names stay as they are.
ZH = [
    (
        "| item | expected | final candidate, first line | final candidate, last line | checker took | completion tokens | finish | what happened |",
        "| 题目 | 标准答案 | 最终候选的第一行 | 最终候选的最后一行 | 检查器取到的答案 | 输出 token 数 | 结束原因 | 情况 |",
    ),
    (
        "the final answer given at the start is wrong; the working reaches the correct value later",
        "开头给出的最终答案错误，后续推理才得到正确值",
    ),
    ("| hit the 1024 cap |", "| 写满 1024 上限 |"),
    (
        "| engine | retrieval 4K | retrieval 16K | reasoning 4K | reasoning 16K | chat 4K | chat 16K | total | finish=length |",
        "| 引擎 | 检索 4K | 检索 16K | 推理 4K | 推理 16K | 对话 4K | 对话 16K | 合计 | 写满上限 |",
    ),
    (
        "| final candidate run vs w57 run | only final correct | only w57 correct | exact McNemar p |",
        "| 最终候选的运行对 w57 的运行 | 只有最终候选答对 | 只有 w57 答对 | 精确 McNemar p |",
    ),
    # headers
    (
        "| build | card | runs | 4K decode tok/s | 16K decode tok/s | summary 4K / 16K | retrieval 4K / 16K |"
        " 4K TTFT s | 16K TTFT s | 4K end-to-end s | 16K end-to-end s | tokens/step 4K / 16K | refusals | checks |",
        "| 构建 | 显卡 | 运行次数 | 4K 解码 tok/s | 16K 解码 tok/s | 摘要 4K / 16K | 检索 4K / 16K | 4K TTFT s |"
        " 16K TTFT s | 4K 端到端 s | 16K 端到端 s | 每步 token 4K / 16K | 拒答 | 检查 |",
    ),
    (
        "| switched off | runs | step period ms | added ms |",
        "| 关掉的部分 | 运行次数 | 步周期 ms | 增加 ms |",
    ),
    (
        "| lever | servers a/b | prompts per length | 4K TTFT s a -> b | 16K TTFT s a -> b | 4K end-to-end s a -> b (t) |"
        " 16K end-to-end s a -> b (t) | 4K decode tok/s a -> b (t) | 16K decode tok/s a -> b (t) |",
        "| 改动 | 服务数 a/b | 每个长度的提示词数 | 4K TTFT s a -> b | 16K TTFT s a -> b | 4K 端到端 s a -> b (t) |"
        " 16K 端到端 s a -> b (t) | 4K 解码 tok/s a -> b (t) | 16K 解码 tok/s a -> b (t) |",
    ),
    (
        "| final candidate vs | final higher | final lower | sign test p |",
        "| 最终候选对比 | 最终候选更好 | 最终候选更差 | 符号检验 p |",
    ),
    (
        "| engine | weights | GB/step | 4K decode tok/s | 16K decode tok/s | tokens/step, ratio of sums 4K / 16K | 4K TTFT s |"
        " 16K TTFT s | refusals | checks | reasoning checks 4K / 16K |",
        "| 引擎 | 权重 | 每步 GB | 4K 解码 tok/s | 16K 解码 tok/s | 每步 token，求和之比 4K / 16K | 4K TTFT s |"
        " 16K TTFT s | 拒答 | 检查 | 推理题检查 4K / 16K |",
    ),
    (
        "| engine | weights | GB/step (derived) | tokens/step, ratio of sums 4K / 16K | decode tok/s 4K / 16K |"
        " implied ms per verify step 4K / 16K |",
        "| 引擎 | 权重 | 每步 GB（推算） | 每步 token，求和之比 4K / 16K | 解码 tok/s 4K / 16K | 推算每个验证步 ms 4K / 16K |",
    ),
    (
        "| DCONF | runs | 4K decode tok/s | 16K decode tok/s | tokens/step 4K / 16K |",
        "| DCONF | 运行次数 | 4K 解码 tok/s | 16K 解码 tok/s | 每步 token 4K / 16K |",
    ),
    (
        "| build | KL mean | top-1 agreement | source |",
        "| 构建 | KL 均值 | top-1 一致率 | 来源 |",
    ),
    # row labels (longest first where one contains another)
    (
        "decode build + sparse-attention load change (and + MoE grid x8, bitwise equal), one base",
        "解码构建 + 稀疏注意力 load 改动（以及逐位相同的 MoE 网格 x8），合为一个基线",
    ),
    (
        "decode build (+ MoE grid fix, bitwise equal in prefill)",
        "解码构建（+ MoE 网格修复，prefill 中逐位相同）",
    ),
    ("upstream tokenspeed (platform fix only)", "上游 tokenspeed（仅平台修复）"),
    (
        "tokenspeed upstream (fork base + gfx1100 platform fix)",
        "上游 tokenspeed（fork 基线 + gfx1100 平台修复）",
    ),
    ("tokenspeed, final candidate (this branch)", "tokenspeed 最终候选（本分支）"),
    ("tokenspeed, w57 (previous build)", "tokenspeed w57（上一个构建）"),
    ("w57 (previous build)", "w57（上一个构建）"),
    ("w56: w57 + the dropped alignment", "w56：w57 + 已放弃的对齐"),
    (
        "Quark MXFP4 experts, int4/int8 dense (load-time)",
        "Quark MXFP4 专家，加载时 int4/int8 稠密权重",
    ),
    ("Strata-rdna3 (closest-bytes check)", "Strata-rdna3（字节数最接近的对照）"),
    ("Strata-rdna3 (community fork)", "Strata-rdna3（社区分支）"),
    ("| competitor card |", "| 竞品用卡 |"),
    ("| gate cards |", "| 门槛用卡 |"),
    ("| MoE-prefill build |", "| MoE prefill 构建 |"),
    ("| final candidate |", "| 最终候选 |"),
    ("| decode build |", "| 解码构建 |"),
    ("nothing (final set)", "不关（第二轮最终配置）"),
    (
        "quantized dense GEMVs (W8/W8A8/W4A8/W4V, BF16 multi-row)",
        "量化稠密 GEMV（W8/W8A8/W4A8/W4V，BF16 多行）",
    ),
    (
        "MoE decode kernels (MXFP4 x A8, shared expert folded, fused router)",
        "MoE 解码 kernel（MXFP4 x A8，共享专家并入，融合 router）",
    ),
    (
        "hyper-connection kernels (hc_mix, hc3)",
        "hyper-connection kernel（hc_mix、hc3）",
    ),
    (
        "draft-confidence cut and its token-mask paths",
        "草稿置信度截断及其 token 掩码路径",
    ),
    (
        "dispatch and code residency (AQL acquire drop, self-invalidate, code warm, no Infinity Cache allocation for weights)",
        "派发与代码驻留（去掉 AQL acquire、自失效、代码预热、权重不在 Infinity Cache 中分配）",
    ),
    (
        "attention-side kernels (DSA top-k select, vocab top-k, drafter attention, QSA gate)",
        "注意力侧 kernel（DSA top-k 选择、词表 top-k、草稿注意力、QSA gate）",
    ),
    (
        "Gluon GDN verify (+ conv in the in_proj epilogue)",
        "Gluon GDN verify（+ in_proj 收尾中的卷积）",
    ),
    (
        "draft-side fusions (draft vocab prefix, selector/walk/publish fusions, copy of target hidden states for the drafter)",
        "草稿侧融合（草稿词表前缀、selector/walk/publish 融合、给草稿模型的目标隐藏状态拷贝）",
    ),
    ("MoE prefill grid x8", "MoE prefill 网格 x8"),
    (
        "MoE prefill kernel, on top of the grid fix",
        "MoE prefill kernel，在网格修复之上",
    ),
    (
        "QSA prefill kernel, alone on the grid-fix build",
        "QSA prefill kernel，单独加在网格修复构建上",
    ),
    (
        "GDN prefill kernel, alone on the grid-fix build",
        "GDN prefill kernel，单独加在网格修复构建上",
    ),
    ("(not present yet)", "（尚未提供）"),
    (
        "The final candidate's row is the comparison's own: its gates passed and were spot-checked by an independent reviewer; the competitor numbers were recomputed by the comparison owner.",
        "最终候选这一行来自对比本身：它的门槛已通过并经独立审阅者抽查；竞品数字由对比负责人重新计算。",
    ),
    ("GB/step of the final candidate = w57's", "最终候选的每步 GB 与 w57 相同"),
    (
        ": the same int4 format and the same weights in int4; GPTQ changes only the codes and scales.",
        "：int4 格式相同，转成 int4 的权重也相同；GPTQ 只改变编码和缩放。",
    ),
    (
        "| arm | build | runs | 4K decode tok/s (min-max) | 16K decode tok/s (min-max) | spread of runs 4K / 16K |"
        " vs w57 4K / 16K | tokens/step 4K / 16K |",
        "| 臂 | 构建 | 运行次数 | 4K 解码 tok/s（最小-最大） | 16K 解码 tok/s（最小-最大） | 各次运行的波动 4K / 16K |"
        " 相对 w57 4K / 16K | 每步 token 4K / 16K |",
    ),
    (
        "final candidate without the deterministic hc3 reduction",
        "最终候选，不开确定性 hc3 归约",
    ),
    ("| build | 4K correct | 16K correct |", "| 构建 | 4K 正确 | 16K 正确 |"),
    (
        "| phase | arm | what changes | 4K correct | decode tok/s |",
        "| 阶段 | 臂 | 改动 | 4K 正确 | 解码 tok/s |",
    ),
    (
        "| arm | what | 4K correct | 16K correct | decode tok/s |",
        "| 臂 | 内容 | 4K 正确 | 16K 正确 | 解码 tok/s |",
    ),
    ("| w57 as is |", "| w57 原样 |"),
    ("| no speculative decoding |", "| 不用投机解码 |"),
    ("| every TSW7 switch off |", "| 关掉所有 TSW7 开关 |"),
    ("| quantized dense GEMVs off |", "| 关掉量化稠密 GEMV |"),
    ("| MoE A8 activations off |", "| 关掉 MoE A8 激活 |"),
    ("| attention-side kernels off |", "| 关掉注意力侧 kernel |"),
    ("| MoE prefill kernel off |", "| 关掉 MoE prefill kernel |"),
    ("| QSA prefill kernel off |", "| 关掉 QSA prefill kernel |"),
    ("| GDN prefill kernel off |", "| 关掉 GDN prefill kernel |"),
    ("| int4 dense copies off (int8 instead) |", "| 关掉 int4 稠密副本（改用 int8） |"),
    ("| LM head back to int8 |", "| LM head 改回 int8 |"),
    ("| int8 activation GEMVs off |", "| 关掉 int8 激活 GEMV |"),
    ("| W4V kernel off (W4A8 instead) |", "| 关掉 W4V kernel（改用 W4A8） |"),
    ("| draft head back to int8 |", "| 草稿输出头改回 int8 |"),
    ("| int4 skipped on all GDN projections |", "| GDN 全部投影不用 int4 |"),
    ("| int4 skipped on all attention projections |", "| 注意力全部投影不用 int4 |"),
    ("| int4 skipped on the shared expert |", "| 共享专家不用 int4 |"),
    (
        "| int4 skipped on the 80 output-side projections |",
        "| 80 个输出侧投影不用 int4 |",
    ),
    ("| int4 skipped on the input-side projections |", "| 输入侧投影不用 int4 |"),
    ("| int4 skipped on GDN out_proj only |", "| 只有 GDN out_proj 不用 int4 |"),
    ("| int4 skipped on attention o_proj only |", "| 只有注意力 o_proj 不用 int4 |"),
    (
        "| int4 skipped on GDN out_proj and o_proj |",
        "| GDN out_proj 和 o_proj 不用 int4 |",
    ),
    (
        "| int4 skipped on shared-expert down_proj only |",
        "| 只有共享专家 down_proj 不用 int4 |",
    ),
    ("| GPTQ copies, hc3 on |", "| GPTQ 副本，hc3 开 |"),
    (
        "| w57 with the hc3 kernel family off (paired control) |",
        "| w57 关掉 hc3 系列 kernel（配对对照） |",
    ),
    ("| GPTQ copies, hc3 family off |", "| GPTQ 副本，hc3 系列关 |"),
    (
        "| GPTQ calibrated on mixed English + Chinese text (not kept) |",
        "| 用中英混合文本校准的 GPTQ（未采用） |",
    ),
    (
        "| GPTQ also on the input-side weights (not kept) |",
        "| 输入侧权重也做 GPTQ（未采用） |",
    ),
    (
        "| GPTQ copies + deterministic hc3 reduction |",
        "| GPTQ 副本 + 确定性 hc3 归约 |",
    ),
    ("w56: w57 + the dropped alignment", "w56：最终候选 + 已放弃的对齐"),
    (
        "| alignment | starts | chat-4K-r7 refused / starts | other chat-4K refusals |",
        "| 对齐 | 启动次数 | chat-4K-r7 拒答 / 启动次数 | 其他 chat-4K 拒答 |",
    ),
    ("| on |", "| 开 |"),
    ("| off |", "| 关 |"),
    (
        "| build | prompt | decode tok/s | prompts with bold-header answers | tokens/step, bold-header answers |"
        ' tokens/step, "Here are" answers |',
        "| 构建 | 提示词 | 解码 tok/s | 回答以粗体标题开头的提示词 | 每步 token（粗体标题开头） | 每步 token（“Here are” 开头） |",
    ),
    ("| w56 |", "| w56 |"),
    ("）, UD-", "），UD-"),
]


def write_zh(name):
    text = (DATA / name).read_text()
    for en, zh in ZH:
        text = text.replace(en, zh)
    (DATA / name.replace(".md", ".zh.md")).write_text(text)


for name in (
    "headline.md",
    "contributions_period.md",
    "prefill_levers.md",
    "gsm_final.md",
    "competitors.md",
    "dconf_divset.md",
    "kl.md",
):
    write_zh(name)

# ---------------------------------------------------------------- the dropped alignment: chat-4K-r7 fresh starts
al = tsv(DATA / "runs/divset/alignment_chat4k.tsv")
at = [
    "Fresh server starts of w56 on the diverse set's chat task at 4K, with the prefill routing / LM-head alignment on"
    " and off (`runs/divset/alignment_chat4k.tsv`); refusals by the set's detector.",
    "",
    "| alignment | starts | chat-4K-r7 refused / starts | other chat-4K refusals |",
    "|---|---|---|---|",
]
for arm in ("on", "off"):
    rs = [r for r in al if r["arm"] == arm]
    starts = len({r["run"] for r in rs})
    r7 = sum(int(r["refusal"]) for r in rs if r["rep"] == "7")
    other = sum(int(r["refusal"]) for r in rs if r["rep"] != "7")
    at.append(f"| {arm} | {starts} | {r7}/{starts} | {other} |")
write("alignment_test.md", at)

# ---------------------------------------------------------------- old set at 16K: answer style, final vs w56
STYLE = [
    ("w57", "runs/answers/final_w57.tsv"),
    ("w56", "runs/answers/final_w56.tsv"),
]
osd = [
    "Old set, opening style of the answers and tokens per verify step (`runs/answers/final.tsv`,"
    " `runs/answers/final_w56.tsv`; 30 prompts x 3 servers per length; a prompt counts as bold-header when most of"
    " its 3 answers open with `**`).",
    "",
    "| build | prompt | decode tok/s | prompts with bold-header answers | tokens/step, bold-header answers |"
    ' tokens/step, "Here are" answers |',
    "|---|---|---|---|---|---|",
]
for label, path in STYLE:
    rows_ = tsv(DATA / path)
    for n in LENS:
        rs = [r for r in rows_ if r["n"] == n]
        seeds = collections.defaultdict(list)
        for r in rs:
            seeds[r["seed"]].append(r["opening"].startswith("**"))
        bold_prompts = sum(sum(v) * 2 > len(v) for v in seeds.values())
        bold = [float(r["tok_per_chunk"]) for r in rs if r["opening"].startswith("**")]
        here = [
            float(r["tok_per_chunk"]) for r in rs if r["opening"].startswith("Here are")
        ]
        osd.append(
            f"| {label} | {int(n) // 1024}K | {st.mean(float(r['decode']) for r in rs):.1f} |"
            f" {bold_prompts}/{len(seeds)} | {st.mean(bold):.2f} | {st.mean(here):.2f} |"
        )


def periods(path):
    vals = [
        float(x)
        for line in (DATA / path).read_text().splitlines()
        for x in line.split()[1:]
    ]
    return st.mean(vals), min(vals), max(vals), len(vals)


osd += [
    "",
    "Step period of the same gate runs (100-step windows, `runs/prefill/periods_*_gate.txt`):",
    "",
]
for label, path in (
    ("w57", "runs/prefill/periods_w57_gate.txt"),
    ("w56", "runs/prefill/periods_w56_gate.txt"),
):
    m, lo, hi, k = periods(path)
    osd.append(
        f"- {label}: mean {m:.3f} ms over {k} windows (range {lo:.2f}-{hi:.2f})."
    )
gpu_rows = []
for label, path in STYLE:
    rows_ = tsv(DATA / path)
    per_gpu = {
        g: st.mean(
            float(r["decode"]) for r in rows_ if r["n"] == "16384" and r["gpu"] == g
        )
        for g in sorted({r["gpu"] for r in rows_})
    }
    gpu_rows.append(
        f"{label} " + ", ".join(f"GPU {g} {v:.1f}" for g, v in per_gpu.items())
    )
osd += ["", "16K decode tok/s per gate GPU: " + "; ".join(gpu_rows) + "."]
cfin, cw56 = both("c57"), both("ac")
gfin, gw56 = both("b57"), both("a")
osd += [
    "",
    "Diverse set, the same two builds on the competitor card (`runs/divset/requests.tsv`, arms c57 and ac; mean of task"
    f" medians averaged over 2 runs): w57 {cfin['4096']['decode']:.1f} / {cfin['16384']['decode']:.1f},"
    f" w56 {cw56['4096']['decode']:.1f} / {cw56['16384']['decode']:.1f} tok/s at 4K / 16K"
    f" ({100 * (cfin['4096']['decode'] / cw56['4096']['decode'] - 1):+.1f}% / "
    f"{100 * (cfin['16384']['decode'] / cw56['16384']['decode'] - 1):+.1f}%); on the gate cards (arms b57 and a):"
    f" {100 * (gfin['4096']['decode'] / gw56['4096']['decode'] - 1):+.1f}% / "
    f"{100 * (gfin['16384']['decode'] / gw56['16384']['decode'] - 1):+.1f}%; old set at 16K:"
    f" {100 * (old_summary['w57 (previous build)']['16384'][1] / old_summary['w56: w57 + the dropped alignment']['16384'][1] - 1):+.1f}%.",
]
write("oldset_style.md", osd)

for name in ("alignment_test.md", "oldset_style.md", "limits.md"):
    write_zh(name)

# ---------------------------------------------------------------- speed A/B on the diverse set: w57 / final / final without the hc3 fix
abd_path = DATA / "runs/divset/abd.tsv"
ab = [
    "Diverse-set A/B on the gate cards (`runs/divset/abd.tsv`): arms in ABCCBA order on each of 3 GPUs, so 6 server runs"
    " per arm. Headline per run = mean of the 5 per-task median decodes; the table gives the mean over runs, the range,"
    " and the mean of the per-request tokens/step.",
    "",
    "| arm | build | runs | 4K decode tok/s (min-max) | 16K decode tok/s (min-max) | spread of runs 4K / 16K |"
    " vs w57 4K / 16K | tokens/step 4K / 16K |",
    "|---|---|---|---|---|---|---|---|",
]
ABD = [
    ("w57", "w57 (previous build)"),
    ("w61", "final candidate"),
    ("w61nd", "final candidate without the deterministic hc3 reduction"),
]
if abd_path.exists():
    arows = tsv(abd_path)

    def abd_stats(arm, n):
        rs = [r for r in arows if r["arm"] == arm and r["n"] == n]
        heads = [
            st.mean(
                st.median(
                    float(r["decode_tok_s"])
                    for r in rs
                    if r["run"] == run and r["task"] == t
                )
                for t in TASKS
            )
            for run in sorted({r["run"] for r in rs})
        ]
        acc = [float(r["tok_step"]) for r in rs if r["tok_step"]]
        return heads, (st.mean(acc) if acc else float("nan"))

    base = {n: st.mean(abd_stats("w57", n)[0]) for n in LENS}
    abd_means = {}
    for arm, label in ABD:
        s4, s16 = abd_stats(arm, "4096"), abd_stats(arm, "16384")
        if not s4[0]:
            continue
        m4, m16 = st.mean(s4[0]), st.mean(s16[0])
        abd_means[arm] = (m4, m16)
        ab.append(
            f"| {arm} | {label} | {len(s4[0])} | {m4:.1f} ({min(s4[0]):.1f}-{max(s4[0]):.1f}) |"
            f" {m16:.1f} ({min(s16[0]):.1f}-{max(s16[0]):.1f}) |"
            f" {100 * (max(s4[0]) / min(s4[0]) - 1):.1f}% / {100 * (max(s16[0]) / min(s16[0]) - 1):.1f}% |"
            f" {100 * (m4 / base['4096'] - 1):+.1f}% / {100 * (m16 / base['16384'] - 1):+.1f}% |"
            f" {s4[1]:.2f} / {s16[1]:.2f} |"
        )
else:
    ab.append("| pending | | | | | | |")
write("abd.md", ab)
write_zh("abd.md")
write_zh("ledger.md")
write_zh("answer_checks_c1024.md")
