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

"""Per-lever A/B deltas (kept and dropped levers) from docs/w7900d-data/runs/*.tsv as a markdown table.

usage: bridge.py RUNS_DIR

Each row compares two arms of one experiment file; both arms ran on the same 3 GPUs in alternating order.
"""

import csv
import statistics as st
import sys
from pathlib import Path

# (lever, experiment file, baseline arm, lever arm, verdict)
LEVERS = [
    ("W4V: VOPD W4 GEMV for M=8 verify GEMMs", "w4v", "off", "on", "kept"),
    ("W4V_10K: also the 10240x2048 / 2048x10240 GEMMs", "w4v_10k", "off", "on", "kept"),
    ("W4V_ALLM: also M<8 (draft) GEMMs", "w4v_allm", "off", "on", "dropped"),
    (
        "MOE_QI=0: non-fused gate_up + separate activation quant",
        "moe_qi",
        "off",
        "on",
        "dropped",
    ),
    ("TAPCOPY alone", "tapcopy", "off", "on", "kept (bitwise, batched)"),
    (
        "DVOCAB alone (first version, unsorted candidates)",
        "hc_tm_vs_dvocab",
        "base",
        "dv",
        "superseded",
    ),
    ("HC3_TM alone", "hc_tm_vs_dvocab", "base", "hc", "superseded"),
    (
        "HC3_TM + DVOCAB (sorted merge) + TAPCOPY",
        "hc_tm+dvocab+tapcopy",
        "off",
        "on",
        "kept",
    ),
    ("Draft-vocab remap to 40192 ids", "dvocab_remap40k", "off", "on", "dropped"),
    (
        "DCONF_FUSED: confidence bookkeeping in 3 Triton kernels",
        "dconf_fused",
        "off",
        "on",
        "kept",
    ),
    ("QSA_GATE: output gate in the QSA merge kernel", "qsa_gate", "off", "on", "kept"),
    (
        "QI_CFG / DN_CFG: MoE launch shapes from real routing",
        "moe_cfg",
        "off",
        "on",
        "kept",
    ),
    ("CONV_FUSE: GDN conv in the in_proj epilogue", "conv_fuse", "off", "on", "kept"),
    ("HC3_GS=2: grouped grid barrier in hc3", "hc3_gs2", "off", "on", "dropped"),
    # round 2
    (
        "HC3_GS=4: hc3 CTAs without a phase-B tile arrive and exit",
        "hc3_gs4",
        "off",
        "on",
        "kept",
    ),
    (
        "HC3_CKRB=512:16: half the hc3 phase-A atomics",
        "hc3_ckrb_dnswap",
        "a",
        "b",
        "kept",
    ),
    ("MOE_DN_SWAP=0: token-slow down2s grid", "hc3_ckrb_dnswap", "b", "c", "dropped"),
    (
        "PLE_FILL + GDN_COMMIT_SPLIT1: eager work between replays",
        "eager_trim",
        "a",
        "b",
        "kept",
    ),
    (
        "SCORE2 + WALK_FUSE: DFlash2 selector and walk tail",
        "drafter_fuse",
        "a",
        "b",
        "kept",
    ),
    (
        "MOE_LIVEFIRST: live tokens' MoE CTAs first",
        "moe_livefirst",
        "a",
        "b",
        "dropped",
    ),
    (
        "PUBLISH_FUSE + REPEAT_FUSE: draft publish, first-layer repeat",
        "glue_fuse",
        "a",
        "b",
        "kept",
    ),
    # round 3
    (
        "DCONV_FUSE: drafter finish conv in the next residual + RMSNorm",
        "dconv_fuse",
        "a",
        "b",
        "dropped (no change)",
    ),
    (
        "DCONV_FUSE + GLUE2: plus two-op drafter tails",
        "draft_overlap",
        "a",
        "b",
        "dropped (no change)",
    ),
    (
        "DFLASH_OVERLAP: draft tail on a second stream",
        "draft_overlap",
        "b",
        "c",
        "dropped",
    ),
    # round 4 (acceptance verdicts from runs/multi_prompt, see multi_prompt.md)
    ("NOP_NODES: probe, 60 empty graph nodes per step", "nop_nodes", "a", "b", "probe"),
    ("TAP_HC3: hc3 writes the DFlash tap", "tap_hc3", "a", "b", "kept (in the set)"),
    (
        "DCONV_FUSE + GLUE2 + TAP_HC3",
        "smallfuse",
        "a",
        "b",
        "kept",
    ),
    (
        "QSA BN16/NW2 + AS (on DCONV_FUSE + GLUE2 + TAP_HC3)",
        "qsacfg",
        "a",
        "b",
        "BN16/NW2 dropped",
    ),
    ("QSA BN16/NW2 tile (same base)", "qsasplit", "a", "b", "dropped (acceptance)"),
    ("QSA_AS=64:4 adaptive splits (same base)", "qsasplit", "a", "c", "kept"),
    (
        "batch: DCONV_FUSE + GLUE2 + TAP_HC3 + QSA_AS + SEL3_SLOTS + RMSG_BR (vs round-2 final)",
        "rfour",
        "a",
        "b",
        "RMSG_BR dropped",
    ),
    (
        "SEL3_SLOTS (on DCONV_FUSE + GLUE2 + TAP_HC3 + QSA_AS)",
        "bisect",
        "a",
        "b",
        "kept",
    ),
    (
        "RMSG_BR (on DCONV_FUSE + GLUE2 + TAP_HC3 + QSA_AS)",
        "bisect",
        "a",
        "c",
        "dropped (acceptance)",
    ),
    (
        "round-4 set: DCONV_FUSE + GLUE2 + TAP_HC3 + QSA_AS + SEL3_SLOTS (vs round-2 final)",
        "rfive",
        "a",
        "b",
        "kept",
    ),
    (
        "QSA_AS2=192 instead of QSA_AS=64:4 (on the round-4 set)",
        "asii",
        "a",
        "b",
        "kept (round-4 final set)",
    ),
    (
        "W4V_SWIGLU: SwiGLU epilogue in the drafter gate_up GEMV (on the round-4 final set)",
        "swig",
        "a",
        "b",
        "kept (bitwise equal)",
    ),
    (
        "GDN_CHAIN: gated RMSNorm inside the w4v out_proj (norm phase, grid barrier, GEMV)",
        "gdnchain",
        "a",
        "b",
        "kept (bitwise equal)",
    ),
    (
        "DRAFT_NORM_GEMV: drafter residual + RMSNorm inside the next w8a8f GEMV",
        "dnorm",
        "a",
        "b",
        "cleared by the bisect (180 requests, no invalid token); off until re-measured",
    ),
    (
        "HC3_ROUTE: MoE router (GEMV, A8 quantize, top-k) as extra phases of the pre-MLP hc3",
        "hcroute",
        "a",
        "b",
        "WGP-mode build; exposed the invalid tokens (warm pass), reworked",
    ),
    (
        "HC3_ROUTE (router CTAs idle during phase B) on the CU-mode build",
        "hcroute_cu",
        "a",
        "b",
        "kept (gate 180, guard 3x60, GSM 291)",
    ),
    (
        "DRAFT_NORM_GEMV on the CU-mode build with HC3_ROUTE",
        "dnorm_cu",
        "a",
        "d",
        "kept (2 gates of 180, GSM 291; 20 vs 20, t 4.1)",
    ),
    (
        "w4v: layout 1 for N=2048 and a single-pass epilogue (bitwise equal)",
        "w4v_epi",
        "a",
        "b",
        "kept (gate 180, guard 3x60, in-model bitwise check)",
    ),
    (
        "hc3 V=1061: native fp32 atomics, one-atomic barrier, lean phase B (<= 1 bf16 ulp)",
        "hc3v1061",
        "a",
        "b",
        "kept (gate 180, guard 3x60, full GSM8K paired: 12 vs 8)",
    ),
    (
        "GDN in_proj: the conv epilogue in one LDS window (bitwise equal)",
        "gdn_conv_epi",
        "a",
        "b",
        "kept (gate 180, guard 3x60, full GSM8K x3, problem-547 replay; see lab notes)",
    ),
    (
        "TSW7_TRIPWIRE host-side degenerate-decode tripwire (no GPU work)",
        "tripwire",
        "a",
        "b",
        "kept (no cost; logging only)",
    ),
    (
        "hc3 router form without the code warm-up prologue (V bit 65536)",
        "hc3_rt_nocw",
        "a",
        "b",
        "rejected (slower)",
    ),
    (
        "w4v pipelined K loop, activation prefetch, LM-head peel (bitwise in isolation)",
        "w4v_pipe",
        "a",
        "b",
        "rejected (on the build with the hc3 wait: correct, but pooled 16 vs 16 A/B t 2.98; the 12-27 GSM8K failure was the hc3 TRANS hazard)",
    ),
    (
        "w4v pipelined K loop on the build with the hc3 wait (16 vs 16, GPU 2)",
        "w4v_pipe_b",
        "a",
        "b",
        "rejected (t 2.98)",
    ),
    (
        "QSA_LAT: QSA split attention with fewer dependent loads, merge vectorized (P=384; <= 2 bf16 ulp), GPU 2",
        "qsa_lat",
        "a",
        "b",
        "kept (with qsa_lat_b; gate 180, guard 3x60, full GSM8K x4 vs x4 sign test p 0.62)",
    ),
    (
        "QSA_LAT, second A/B on GPUs 0/1",
        "qsa_lat_b",
        "a",
        "b",
        "kept (see qsa_lat)",
    ),
    (
        "MoE prefill persistent grid x8 (TSW7_MOE_GRID_MULT=8; prefill only, outputs unchanged)",
        "moe_grid",
        "a",
        "b",
        "kept (TTFT 4K 1.605 -> 1.240 s, 16K 6.25 -> 5.15 s: moe_grid_ttft.tsv; gate 180, GSM8K)",
    ),
]


def arm_means(rows, arm):
    rs = [r for r in rows if r["arm"] == arm]

    def m(key, p):
        xs = [float(r[key]) for r in rs if r.get(key)]
        return f"{st.mean(xs):.{p}f}" if xs else ""

    return (
        len(rs),
        m("replay_first_ms", 3),
        m("med4k", 1),
        m("med16k", 1),
        m("between_ms", 3),
        m("period_ms", 3),
        m("tpc4k", 3),
        m("tpc16k", 3),
    )


print(
    "| lever | experiment | runs/arm | ms/step off -> on | delta ms | 4K tok/s off -> on | 16K tok/s off -> on |"
    " between-replay ms off -> on | step period ms off -> on | tokens/step 4K off -> on | verdict |"
)
print("|---|---|---|---|---|---|---|---|---|---|---|")
for label, exp, base, lever, verdict in LEVERS:
    rows = list(
        csv.DictReader((Path(sys.argv[1]) / f"{exp}.tsv").open(), delimiter="\t")
    )
    n0, ms0, a0, b0, g0, p0, t0, _ = arm_means(rows, base)
    n1, ms1, a1, b1, g1, p1, t1, _ = arm_means(rows, lever)
    tps = f"{t0} -> {t1}" if t0 and t1 else ""
    gap = f"{g0} -> {g1}" if g0 and g1 else ""
    per = f"{p0} -> {p1}" if p0 and p1 else ""
    delta = f"{float(ms1) - float(ms0):+.3f}" if ms0 and ms1 else ""
    print(
        f"| {label} | {exp} | {n0}/{n1} | {ms0} -> {ms1} | {delta} | {a0} -> {a1} | {b0} -> {b1} | {gap} | {per} | {tps} | {verdict} |"
    )
