# Single-user decode on a Radeon PRO W7900D: optimization report

This report covers the step-time work that took single-user decode of Qwen4-35B-A3B (MXFP4) with DFlash2 speculative
decoding on one Radeon PRO W7900D (gfx1100) from 10.87 ms to 10.00 ms per decode step (round 1), and then to 9.77 ms
(round 2, section 9). The 4K-prompt decode speed went from about 231 to 249.4 tok/s, then to 257.1 tok/s.

Every number below is taken from a file in [`w7900d-data/`](./w7900d-data/README.md). The tables marked
"generated" are copied from the output of `tools/w7900d/report/regen.sh`, which rebuilds them from the raw per-run
files. Microbenchmark numbers come from [`w7900d-data/lab-notes.md`](./w7900d-data/lab-notes.md), which transcribes
the benchmark output at the time of each run.

Chinese version: [w7900d-optimization-report.zh.md](./w7900d-optimization-report.zh.md).

## 1. Setup

| item | value |
|---|---|
| GPU | one Radeon PRO W7900D (gfx1100, RDNA3, 48 GB), TP1, batch 1 |
| software | ROCm 7.2.1, torch 2.14.1+rocm7.2, upstream commit 65ce34fba plus this branch |
| target model | `amd/Qwen4-35B-A3B-Quark-MXFP4` |
| speculative decoding | DFlash2 drafter (5 layers, block size 8, selector rank 256, top-k 16), 8-token verify window |
| serving | `tools/w7900d/serve.sh` with `tools/w7900d/flags_best.env`; decode runs as one HIP graph per step |
| workload | Strata's frozen English prompts (v2) at 4096 and 16384 tokens, greedy, thinking off, 256 output tokens |
| decode tok/s | client side: (completion tokens - 1) / (last chunk time - first chunk time), per request |
| step time | `TSW7_STEP replay_gpu`: mean GPU time of one decode-graph replay over 100 steps; the reported value is the first 100 steps of a run (client warm-up requests, short context) |

All work in this branch is behind `TSW7_*` environment switches that are off by default. The full list of the
switches used in the measurements is in `tools/w7900d/flags_best.env`. How to run
the setup from a checkout is in `tools/w7900d/README.md`.
A run from a fresh checkout of this branch is logged in
`w7900d-data/fresh_clone_check.txt` (replay 9.98 ms, 4K / 16K decode 234.2 / 223.5 tok/s, all retrieval checks pass).
The fresh checkout was then compared with the tree the measurements ran on, alternating on 3 GPUs
(`runs/fresh_vs_measured.tsv`, generated `summary.md`): fresh checkout 9 runs, 4K 249.3 / 16K 227.0 tok/s; measured tree
6 runs, 251.7 / 224.5. The replay means are 10.438 and 9.975 ms; one fresh run read 13.86 ms in its first window
while the servers on the other GPUs were starting, and the other eight read 9.95-10.08 ms.

### Measurement method

- One server process per run. Each run sends the 4K prompt twice and the 16K prompt twice. A run's 4K or 16K
  number is the median of its two requests.
- A/B comparisons use three GPUs. Each GPU runs the arms in alternating order (off, on, on, off, or a rotation for
  3-4 arms), so each arm runs on each GPU. "n" is the number of server runs per arm. Each run is a separate
  process; there is no cross-process comparison on a single GPU.
- **Decisions use step time (replay ms), not 4K tok/s.** The 4K tok/s of a single run varies by about ±15% with the
  configuration unchanged (section 5). The 16K number and the acceptance count are secondary checks.
- **Acceptance is checked over many prompts (from round 4).** The 4K and 16K numbers come from one prompt each. A
  change that is not bitwise identical (a different reduction order, a few last-bit differences) can flip the first
  greedy token; every run of that arm then follows another, equally correct continuation whose drafts are easier or
  harder to accept. Round 4 hit this twice: the 4K tokens per step fell by 6-14% while the step got faster, and the
  4K answers started with a different heading. Changes that are not bitwise identical therefore also get a
  multi-prompt check: 100 GSM8K questions sent one at a time (streaming, greedy) to 3 servers per arm
  (`tools/w7900d/bench/multi_prompt.py`, `w7900d-data/multi_prompt.md`). Over 300 trajectories one flipped answer
  no longer decides the result.
- **Headline on a wide prompt set (from round 4).** The original benchmark has two prompts per length (seeds 0 and 1),
  and this branch answers the 4K seed-1 prompt with a refusal that drafts much faster (section 11). The headline is
  now 10 different frozen prompts per length (seeds 0-9; seeds 3-9 frozen with
  `tools/w7900d/bench/freeze_more_prompts.py`, hashes in `w7900d-data/frozen_prompts_wide.txt`), each sent once per
  server, 3 servers per configuration, with a refusal count and a first-64-token match against the upstream path
  (`tools/w7900d/bench/collect_answers.py`, `w7900d-data/answers_wide.md`).
- **The draft-confidence threshold is fixed** at TSW7_DCONF=0.25 (set in round 1) and is not tuned to the benchmark
  prompts; gains have to come from kernels, launches, bandwidth and fusion.
- The experiments before `production_nostats` ran with `TSW7_DCONF_STATS=1` (acceptance statistics). It adds a few
  small kernels per step, so absolute numbers in those files are slightly lower. Compare arms within one file only.

## 2. Result

**Headline (wide prompt set, round 4).** Generated (`w7900d-data/answers_wide.md`, `runs/answers/wide.tsv`): 10
different frozen prompts per length (benchmark seeds 0-9), each sent once per server, 3 servers per configuration;
retrieval check on every answer; "refusals" counts answers that open with a refusal; the last column is the share of
answers whose first 64 tokens equal the upstream path's answer to the same prompt.

| configuration | prompt | requests | decode tok/s | tokens/step | refusals | retrieval pass | first 64 tokens = reference |
|---|---|---|---|---|---|---|---|
| round-4 final set | 4K | 30 | 234.5 | 2.425 | 3 | 30 | 0/30 |
| round-4 final set | 16K | 30 | 234.4 | 2.474 | 0 | 30 | 1/30 |
| round-2 final set | 4K | 30 | 236.6 | 2.493 | 3 | 30 | 0/30 |
| round-2 final set | 16K | 30 | 228.4 | 2.447 | 0 | 30 | 2/30 |
| round-4 final set, TOPK_TRITON off | 4K | 30 | 218.5 | 2.482 | 0 | 30 | 4/30 |
| round-4 final set, TOPK_TRITON off | 16K | 30 | 216.3 | 2.507 | 0 | 30 | 14/30 |
| this branch, every TSW7 switch off | 4K | 30 | 61.0 | 2.546 | 0 | 30 | 30/30 |
| this branch, every TSW7 switch off | 16K | 30 | 61.0 | 2.583 | 0 | 30 | 30/30 |

The round-4 final set decodes at 234.5 tok/s (4K) and 234.4 tok/s (16K) on this set. All of its refusals are one
prompt (4K seed 1) on each of the 3 servers; the upstream path refuses none (section 11, "Benchmark composition").

30 prompts per length (seeds 0-29), generated (`w7900d-data/answers_wide30.md`, `runs/answers/wide30.tsv`):

| configuration | prompt | requests | decode tok/s | tokens/step | refusals | retrieval pass | first 64 tokens = reference |
|---|---|---|---|---|---|---|---|
| round-4 final set | 4K | 90 | 234.2 | 2.428 | 3 | 90 | 0/90 |
| round-4 final set | 16K | 90 | 233.9 | 2.469 | 3 | 90 | 10/90 |
| this branch, every TSW7 switch off | 4K | 30 | 61.2 | 2.564 | 1 | 30 | 30/30 |
| this branch, every TSW7 switch off | 16K | 30 | 62.3 | 2.648 | 0 | 30 | 30/30 |

Headline before W4V_SWIGLU and GDN_CHAIN: 234.2 tok/s at 4K and 233.9 tok/s at 16K; with both, on the WGP-mode
build: 237.0 / 236.5. Since then every hc3 launch compiles in CU mode (section 11: the WGP-mode hc3 has a rare
corruption). Generated, `w7900d-data/answers_hard30.md`:

| configuration | prompt | requests | decode tok/s | tokens/step | refusals | retrieval pass | first 64 tokens = reference |
|---|---|---|---|---|---|---|---|
| round-4 final set before W4V_SWIGLU and GDN_CHAIN | 4K | 90 | 234.2 | 2.428 | 3 | 90 | 0/90 |
| round-4 final set before W4V_SWIGLU and GDN_CHAIN | 16K | 90 | 233.9 | 2.469 | 3 | 90 | 10/90 |
| round-4 final set, WGP-mode hc3 | 4K | 90 | 237.0 | 2.426 | 3 | 90 | 0/90 |
| round-4 final set, WGP-mode hc3 | 16K | 90 | 236.5 | 2.473 | 3 | 90 | 11/90 |
| round-4 final set, CU-mode hc3 (hardened) | 4K | 90 | 238.7 | 2.438 | 3 | 90 | 0/90 |
| round-4 final set, CU-mode hc3 (hardened) | 16K | 90 | 234.2 | 2.437 | 3 | 90 | 7/90 |
| + w4v single-pass epilogue + hc3 V=1061 | 4K | 90 | 260.4 | 2.433 | 3 | 90 | 0/90 |
| + w4v single-pass epilogue + hc3 V=1061 | 16K | 90 | 259.2 | 2.486 | 3 | 90 | 6/90 |
| pre-V=1061 hc3 + TRANS-use wait + w4v and GDN conv epilogues (all gates) | 4K | 90 | 247.9 | 2.396 | 3 | 90 | 0/90 |
| pre-V=1061 hc3 + TRANS-use wait + w4v and GDN conv epilogues (all gates) | 16K | 90 | 248.9 | 2.461 | 3 | 90 | 10/90 |
| hc3 V=1061 + TRANS-use wait + w4v and GDN conv epilogues (all gates) | 4K | 90 | 264.0 | 2.443 | 3 | 90 | 0/90 |
| hc3 V=1061 + TRANS-use wait + w4v and GDN conv epilogues (all gates) | 16K | 90 | 259.9 | 2.460 | 3 | 90 | 10/90 |
| hardened build + HC3_ROUTE + DRAFT_NORM_GEMV | 4K | 90 | 244.2 | 2.457 | 3 | 90 | 0/90 |
| hardened build + HC3_ROUTE + DRAFT_NORM_GEMV | 16K | 90 | 239.5 | 2.456 | 3 | 90 | 9/90 |
| hardened build + HC3_ROUTE | 4K | 90 | 241.9 | 2.445 | 3 | 90 | 0/90 |
| hardened build + HC3_ROUTE | 16K | 90 | 238.2 | 2.454 | 3 | 90 | 9/90 |
| this branch, every TSW7 switch off | 4K | 30 | 61.2 | 2.564 | 1 | 30 | 30/30 |
| this branch, every TSW7 switch off | 16K | 30 | 62.3 | 2.648 | 0 | 30 | 30/30 |

> **Status: headline 264.0 tok/s at 4K and 259.9 tok/s at 16K** (30 prompts per length, 3 servers, 90 requests each;
> 3/90 refusals and 90/90 retrieval passes per length; `answers_hard30.md`, "hc3 V=1061 + TRANS-use wait"). The build:
> hc3 V=1061 with the gfx11 TRANS-use wait in its inline asm, the w4v single-pass and GDN conv epilogues, and the
> tripwire. It passed every gate (`hc3_fix_gates.txt`): static scan 0 unprotected inline-asm TRANS uses, 180-request
> gate, guard 3 x 60, full GSM8K x 3 (1273 / 1265 / 1273 of 1319; paired against the earlier builds p >= 0.11) and x 3
> with the guard, and a mixed-length soak (6 x 60), with no guard or tripwire record. The same build without hc3 V=1061
> (earlier hc3 file plus the wait) also passed every gate at 247.9 / 248.9. The earlier 260.4 / 259.2 figure (hc3 V=1061
> without the wait) is withdrawn: that build rarely wrote a nonfinite hc3 output row from finite inputs
> (`hc3v1061_guard_trip.txt`; root cause in the optimization report, section 12). Upstream code with only the gfx1100
> platform fix decodes at 27.9 / 28.0 on the same set (`answers_upstream_base.md`); the 61.2 / 62.3 quoted earlier is
> this branch's runtime with every TSW7 switch off.

**Headline: 260.4 tok/s at 4K and 259.2 tok/s at 16K** (round-4 final set on the hardened build plus HC3_ROUTE,
DRAFT_NORM_GEMV, the w4v single-pass epilogue and hc3 V=1061; 30 prompts per length, 3 servers, 180 requests without
an invalid token; full GSM8K 1274/1319 vs 1270/1319 for the build before the last two changes). Before the w4v and hc3
changes: 244.2 / 239.5; with HC3_ROUTE only: 241.9 / 238.2; the hardened build without either: 238.7 / 234.2. The earlier 237.0 / 236.5 came from the WGP-mode build, which corrupts an hc3 output tile about once in
15M launches under the flush stress (section 11). The hardened build assumes one stream per GPU: its hc3 grid can
deadlock beside another queue's kernels, which the host watchdog then reports by aborting.
Refusals: branch 2/60 prompts (4K seed 1, 16K seed 22, on every server) vs upstream 1/60 (4K seed 19), different
prompts; refusals go both ways, so they are first-token near-ties (gate passed with one prompt of excess over upstream).

**Superseded: the two-seed pools.** The rows below, and every 4K number in sections 3-10, come from the original
benchmark of two prompts per length (seeds 0 and 1). Every flag set of this branch answers 4K seed 1 with a refusal
that drafts much faster than an answer, so those 4K numbers average one answer and one refusal and overstate the 4K
speed; the 250+ tok/s figures (249.4, 257.1, 266.6) are not valid headlines. Seed 0 alone: 240.1 tok/s (round-4 set
with QSA_AS), 239.4 (final set). The 16K pools are not affected (both 16K prompts are answered).

Generated (`w7900d-data/summary.md`, pooled rows, two-seed benchmark):

| configuration | runs | replay ms (min-max of runs) | decode 4K tok/s (min-max of runs) | decode 16K tok/s |
|---|---|---|---|---|
| start of day (W4V off) | 6 | 10.980 (10.95-11.04) | 231.0 (220.3-246.3) | 207.4 |
| final configuration | 24 | 10.001 (9.93-10.05) | 249.4 (207.7-279.7) | 228.0 |
| round-2 final configuration (section 9) | 24 | 9.767 (9.67-9.83) | 257.1 (234.3-277.3) | 230.4 |
| round-4 set with QSA_AS=64:4 (section 11) | 24 | 9.592 (9.48-9.69) | 266.6 (244.0-288.6) | 236.8 |
| round-4 final configuration (section 11) | 24 | 9.549 (9.49-9.63) | 257.4 (241.7-274.8) | 238.9 |

The final pool contains every run of the final flag set: `final2` (3 arms × 3 GPUs), the "on" arm of `conv_fuse`,
the "off" arm of `hc3_gs2` and the 0.25 arm of `dconf_sweep4_partial`.

The step-time baseline for the levers in section 3 is 10.867 ms. That is the "off" arm of the `hc_tm+dvocab+tapcopy`
experiment, with W4V already on. The day started at 10.980 ms (`w4v` "off" arm).

### Step breakdown before and after

Generated (`w7900d-data/kernel_breakdown.md`). These are torch-profiler kernel totals over one decode window of
30 steps on the 4K prompt. "Before" is the state with W4V on (about 10.87 ms per replay). "After" is the final set.
The profiler adds per-kernel overhead, so the busy time per step reads 6-8% above the replay time.

| group | before ms/step | after ms/step | after share of busy |
|---|---|---|---|
| MoE (router, gate_up, down) | 3.70 | 3.65 | 34% |
| dense W4/W8 GEMV (projections, LM head) | 3.11 | 3.00 | 28% |
| hyper-connection (hc3) | 2.00 | 1.85 | 17% |
| GDN linear attention (verify, conv, gated norm) | 0.83 | 0.64 | 6% |
| QSA sparse attention + indexer + drafter attention | 0.99 | 0.99 | 9% |
| everything else (sampling, drafter glue, copies, small ops) | 0.87 | 0.68 | 6% |
| **all kernels (GPU busy)** | 11.51 | 10.82 | |

The ten largest kernels:

| kernel | before | after | calls/step (after) |
|---|---|---|---|
| w4v_kernel | 2.33 | 2.44 | 93 |
| moe_gu2s_kernel | 2.04 | 2.02 | 40 |
| hc3_kernel | 2.00 | 1.85 | 78 |
| moe_down2s_kernel | 1.26 | 1.22 | 40 |
| w4a8f_kernel | 0.64 | 0.42 | 21 |
| _triton_qsa_sparse_attention_kernel | 0.53 | 0.53 | 10 |
| _gdn_verify_kernel | 0.49 | 0.49 | 30 |
| route_kernel | 0.40 | 0.41 | 40 |
| retained_conv1d_update_kernel | 0.18 | - | - |
| _sel3_kernel | 0.17 | 0.17 | 10 |

`w4v_kernel` grows because it absorbed the 10K-shape GEMMs (from `w4a8f`) and the GDN conv (from
`retained_conv1d_update`). The "everything else" group shrinks mostly from the fused draft-confidence kernels.

## 3. Kept levers

Generated (`w7900d-data/levers.md`). "ms/step" is the replay time over the first 100 decode steps of each run. "n" is runs per arm.

| lever | experiment | n | ms/step off -> on | delta ms | 4K tok/s off -> on | 16K tok/s off -> on |
|---|---|---|---|---|---|---|
| W4V | w4v | 6/6 | 10.980 -> 10.860 | -0.120 | 231.0 -> 223.0 | 207.4 -> 209.4 |
| W4V_10K | w4v_10k | 6/6 | 10.868 -> 10.850 | -0.018 | 228.6 -> 240.6 | 206.6 -> 210.1 |
| HC3_TM + DVOCAB + TAPCOPY | hc_tm+dvocab+tapcopy | 6/6 | 10.867 -> 10.360 | -0.507 | 241.4 -> 224.8 | 209.7 -> 218.2 |
| DCONF_FUSED | dconf_fused | 6/6 | 10.298 -> 10.172 | -0.126 | 249.5 -> 244.5 | 218.8 -> 226.2 |
| QSA_GATE | qsa_gate | 6/6 | 10.145 -> 10.137 | -0.008 | 246.9 -> 250.5 | 220.6 -> 225.5 |
| QI_CFG / DN_CFG | moe_cfg | 6/6 | 10.137 -> 10.113 | -0.024 | 251.5 -> 246.1 | 221.9 -> 234.1 |
| CONV_FUSE | conv_fuse | 6/6 | 10.097 -> 10.012 | -0.085 | 245.7 -> 247.0 | 227.2 -> 227.7 |

The 4K tok/s column moves in both directions for levers that only shorten the step (for example W4V). That is the run-to-run spread of section 5, not an effect of the lever.

The step-time deltas from 10.867 ms add up to -0.750 ms. Removing `TSW7_DCONF_STATS` accounts for most of the rest:
the `hc_tm+dvocab+tapcopy` "on" arm (with statistics) measured 10.360 ms and `production_nostats` measured
10.263 / 10.287 ms. Those two are different experiments, so that difference is not an A/B result.

### What each lever does

**TSW7_W4V: W4 GEMV with bf16 activations in scalar registers (-0.120 ms).** At M=8 (the verify window) the
existing W4A8 GEMV is limited by `v_dot4` throughput, not memory. A microbenchmark of gfx1100 instruction rates
showed that WMMA only pays off from M=16, and that the VOPD instruction `v_dual_dot2acc_f32_bf16` runs at full
dual rate only when both halves read the same scalar register. The new kernel keeps the 8 activation rows in SGPRs,
gives each lane two weight rows so that both VOPD halves share the activation, and dequantizes Q4 to bf16 with one
`v_and_or` per pair. It also has a 4-token path that is used when the draft-confidence cut keeps 4 or fewer rows.
Kernel times for the same process, production kernel -> W4V, in µs (8 / 4 kept rows): 12352×2048 28.7/25.3 ->
24.8/24.6, 2048×4096 16.7/13.8 -> 13.6/12.9, LM head 478.6/444.6 -> 436.7/434.1. Shapes with N ≤ 4096 at K=2048 stay
on the old kernel because they have too few CTAs. Relative error is 2-3e-3, against 5-6e-3 for W4A8, because W4V
does not quantize the activations to int8.

**TSW7_W4V_10K (-0.018 ms).** This routes the two 10240×2048 / 2048×10240 GEMMs (one call each per step) to W4V:
24.1 -> 20.9 µs and 42.7 -> 24.5 µs.

**TSW7_HC3_TM, TSW7_DVOCAB=131072, TSW7_TAPCOPY (-0.507 ms together).** These were measured as one batch. The two
large parts were also measured on their own (`hc_tm_vs_dvocab`, n=4): HC3_TM alone -0.265 ms and the first DVOCAB
alone -0.291 ms.

- *HC3_TM.* The draft-confidence cut (`TSW7_DCONF`) marks which of the 8 verify rows are worth computing. The fused
  hyper-connection kernel `hc3` now reads the kept-row count with scalar loads (a vector load raised the register
  count from 238 to 245 and lost an occupancy step) and skips the masked rows in both of its phases. Bench: 23.1 ->
  22.7 µs with 8 rows kept, 20.3 µs with 3 kept. Kept rows are bitwise identical. The masked rows used to stay
  uninitialized, and NaN × 0 in later WMMA tiles corrupted the output. The outputs are now persistent zero-initialized
  buffers, one per mixer.
- *DVOCAB.* The DFlash2 drafter scores candidate tokens against the shared LM head. DVOCAB restricts the draft
  candidates to the first 131072 vocabulary rows. Of the token ids in the English prompts, 0% are ≥ 96K; in Chinese text, 3%
  are ≥ 128K. The verify step still uses the full vocabulary, so the output is unchanged; only a
  draft for a rare token is lost. The candidates must stay sorted (the first version did not sort them and lost
  4.5% tokens per step), so DVOCAB reuses the sorted shard top-k merge.
- *TAPCOPY.* The target layers' hidden-state taps are written straight into the drafter's input block instead of
  through a clone. On its own it is within noise (-0.005 ms, n=6) and bitwise identical; it was kept in the batch
  because it removes copies.

**TSW7_DCONF=0.25 (threshold re-tune).** With masked rows now cheaper, the confidence threshold was swept again
(generated `summary.md`, 4K / 16K decode tok/s; n=4 per arm, sweep 4 n=3-4):

| sweep | thresholds | 4K | 16K |
|---|---|---|---|
| dconf_sweep1 (before HC3_TM/DVOCAB) | 0.2 / 0.3 / 0.4 | 214.4 / 233.2 / 223.2 | 209.9 / 219.3 / 206.0 |
| dconf_sweep2 | 0.25 / 0.3 / 0.35 | 241.7 / 237.1 / 237.5 | 220.9 / 215.7 / 212.5 |
| dconf_sweep3 | 0.15 / 0.2 / 0.25 | 236.0 / 240.9 / 247.1 | 215.6 / 218.3 / 217.2 |
| dconf_sweep4_partial | 0.22 / 0.25 / 0.28 | 249.8 / 247.4 / 249.2 | 227.9 / 231.0 / 226.4 |

The curve is flat between 0.22 and 0.28; 0.25 was kept. A higher threshold shortens the step (sweep 2: 10.422 /
10.348 / 10.242 ms for 0.25 / 0.3 / 0.35) but keeps fewer tokens.

**TSW7_DCONF_FUSED (-0.126 ms, now default on).** The draft-confidence bookkeeping (write the confidences, build
the row mask, clamp the accepted count) ran as a chain of small torch ops. It is now three Triton kernels.

**TSW7_QSA_GATE (-0.008 ms).** The attention output gate is applied inside the QSA merge kernel instead of as a
separate elementwise kernel. The result is bitwise identical. The gain is small but it removes graph nodes (see
section 8).

**TSW7_QI_CFG=16:8:8, TSW7_DN_CFG=8:8:4 (-0.024 ms).** These re-tune the launch shapes of the two MoE kernels.
Earlier tuning used synthetic, balanced routing; this time the benchmark replayed routing recorded from real
requests. gate_up 36.1 -> 34.5-35.5 µs, down 23.2 -> 21.9 µs.

**TSW7_CONV_FUSE (-0.085 ms).** For the GDN (linear-attention) layers, the causal conv (width 4) + SiLU and the
conv-state ring update now run in the epilogue of the `in_proj` W4V GEMM. Before, they ran as a separate kernel.
The unit test against `retained_conv1d_update` is bitwise identical (outputs and ring state), including the seed
and ring heads and partial windows. Bench: in_proj + conv 26.7 µs -> 23.3 µs fused.

## 4. Dropped levers

A/B measured, generated (`w7900d-data/levers.md`):

| lever | experiment | n | ms/step off -> on | delta ms | 4K tok/s off -> on | 16K tok/s off -> on | reason |
|---|---|---|---|---|---|---|---|
| W4V_ALLM: also the M<8 draft GEMMs | w4v_allm | 6/6 | 10.862 -> 11.100 | +0.238 | 231.1 -> 229.5 | 208.8 -> 212.2 | slower |
| MOE_QI=0: separate activation quant | moe_qi | 6/6 | 10.840 -> 11.040 | +0.200 | 222.5 -> 223.0 | 213.9 -> 208.2 | slower in the model (a cold microbenchmark had ranked it faster) |
| draft-vocab remap to 40192 ids | dvocab_remap40k | 6/6 | 10.358 -> 10.195 | -0.163 | 224.8 -> 224.9 | 212.8 -> 207.8 | shorter step but fewer accepted drafts (raw_acc 1.74 -> 1.70 per step, `summary.md`); no tok/s gain |
| HC3_GS=2: grouped grid barrier in hc3 | hc3_gs2 | 6/6 | 9.987 -> 10.085 | +0.098 | 255.4 -> 257.2 | 230.0 -> 232.1 | slower step; the 4K/16K differences are within noise |

Microbenchmark only, never reached an end-to-end test (`w7900d-data/lab-notes.md`):

| idea | measurement | reason |
|---|---|---|
| fp16 dequant + WMMA for the W4 GEMV | WMMA 16×16×16 only matches dot4 at M=8 | no gain at the verify width |
| MoE expert deduplication (one CTA per expert loops over its tokens) | 80.6 µs without dedup vs 65.6 production; dedup adds nothing | duplicate expert reads are already L2 hits |
| MoE padding of the expert stride; MoE config sweeps on synthetic routing | flat | not the limit |
| MALL (Infinity Cache) prefetch of the next GEMM's weights | 12352×2048 29.2 -> 29.4 µs, 9216 23.2 -> 23.2 | no effect |
| fused DFlash2 selector (`TSW7_SCORE`) | 23 -> 8 µs, 1e-3 difference | acceptance collapsed in the model (1.02 accepted per step) |
| gated RMSNorm fused into the GDN verify kernel | 17.3 µs vs 16.1 µs for verify + separate norm | slower |
| `out_proj` K-split partial sums | 2048×4096 13.9 -> 12.8 µs | about 0.03 ms per step, latency-bound |
| hc3 phase-B chunk split onto idle CTAs | 243 VGPRs | loses occupancy; kept 5-8 vs 3 rows costs only about 2 µs |
| W4V for the M=7 draft head | 230-232 µs vs 232 µs | no change |
| W4V depth-4 prefetch | no gain | reverted |
| fp8 (e4m3) KV cache | QSA attention 53.5 -> 108.7 µs | gfx1100 has no fp8 convert; needs an in-kernel bit-twiddle first |

## 5. Run-to-run variance

The 24 final-configuration runs span 207.7-279.7 tok/s at 4K. Their step time spans only 9.93-10.05 ms (generated
`summary.md`). The step is stable to about ±0.6%. The spread comes from the number of tokens each step accepts.

Decoding is greedy, and the drafter is greedy too. Some reductions use fp32 atomics (the split-K projection in hc3
and the MoE accumulation), so their summation order differs from run to run. Now and then this flips one
near-tied token. From that point the two runs generate different text, and draft acceptance depends on the text.
A single 256-token request therefore samples one trajectory out of many. Two consequences:

- One run says little. The final number is a mean over 24 runs on 3 GPUs.
- Per-lever decisions use the replay step time, which this noise does not affect. The 16K tok/s and the
  accepted-drafts count (where `TSW7_DCONF_STATS` was on) are cross-checks for levers that change drafting.

## 6. Accuracy gates

**GSM8K** (first 300 test problems, greedy, thinking off), files `w7900d-data/gsm_<config>.txt`:

| configuration | file | correct |
|---|---|---|
| after W4V | gsm_w4v.txt | 289/300 |
| W4V + 10K shapes | gsm_w4v_10k.txt | 288/300 |
| + HC3_TM + DVOCAB + TAPCOPY | gsm_hc_tm+dvocab+tapcopy.txt | 290/300 |
| final1 (+ DCONF_FUSED, QSA_GATE) | gsm_final1.txt | 290/300 |
| final2 (final set, + MoE cfg, CONV_FUSE) | gsm_final2.txt | 289/300 |
| final set, fresh checkout of this branch, two runs | fresh_clone_check.txt | 287/300, 287/300 |
| final set, the tree used for the measurements, same day as the fresh-checkout runs | fresh_clone_check.txt | 287/300 |
| round 2: + hc3, eager-trim and drafter fusions (before PUBLISH/REPEAT) | gsm_round2_drafterfuse.txt | 288/300 |
| round-2 final set | gsm_round2_final.txt | 288/300 |
| round-4 set with QSA_AS=64:4 (5 runs) | gsm_round4.txt | 288, 289, 289, 288, 288 /300 |
| round-4 final set (5 runs) | gsm_round4.txt | 289, 288, 289, 290, 288 /300 |

The band 287-290 is the run-to-run spread of the same mechanism as section 5. The fresh checkout and the
measured tree score the same on the same day.

**Long-context retrieval.** Each benchmark prompt plants three reference numbers in the context, and the request
asks for them before the code task. Generated (`summary.md`), over all A/B runs in this report:

| retrieval check | requests | pass |
|---|---|---|
| 4K prompts, all experiments | 810 | 810 |
| 16K prompts, all experiments | 810 | 810 |

Speculative decoding with a greedy verify cannot change the output for a draft-side change (DVOCAB, DCONF,
TAPCOPY). Those levers can only change acceptance, which the tables above measure. The kernel changes in the
verify path are bitwise identical (HC3_TM on kept rows, QSA_GATE, CONV_FUSE) or have a lower error than the kernel
they replace (W4V). The round-2 changes are bitwise identical in their unit checks (section 9).

## 7. Comparison with Strata on the same card

Generated (`w7900d-data/other_engines.md`). Same W7900D and the same frozen prompts. These engines report a
server-side `predicted_per_second` per request, which excludes streaming overhead. Our client-side number is
stricter.

| engine | prompt | requests | decode tok/s mean (min-max) |
|---|---|---|---|
| Strata (commit b972053c4) | 4K | 3 | 204.1 (196.4-214.1) |
| Strata (commit b972053c4) | 16K | 3 | 206.9 (200.3-214.2) |
| Crimson | 4K | 3 | 211.0 (208.4-213.7) |
| Crimson | 16K | 3 | 218.5 (209.3-228.2) |
| tokenspeed, this branch | 4K | 24 runs | 249.4 (207.7-279.7) |
| tokenspeed, this branch | 16K | 24 runs | 228.0 |

Carnelian (a Strata fork for gfx1100, tag v2026.12.8) on the same card and prompts, 3 requests each, server decode rate
(`w7900d-data/carnelian_same_card.txt`). Its README reports higher numbers on an RX 7900 XTX; on this card the best
mode is about 160 tok/s:

| Carnelian configuration | 4K decode tok/s mean (min-max) | 16K decode tok/s mean (min-max) |
|---|---|---|
| IQ3_S, DFlash2 drafter | 158.6 (150.0-169.4) | 155.6 (150.4-165.1) |
| IQ3_S, MTP `--spec 5` | 158.9 (150.5-175.0) | 161.2 (154.2-173.9) |
| UD-IQ4_XS, DFlash2 drafter | 157.7 (152.6-161.9) | 153.0 (150.9-155.7) |
| UD-IQ4_XS, MTP `--spec 5` | 163.4 (152.6-174.2) | 156.4 (155.4-157.9) |
| IQ3_S, no drafter | 92.9 (89.6-97.4) | 88.3 (87.9-88.7) |

IQ3_S at 16K needed `STRATA_PF_F16=0` (a prefill setting); with the defaults every 16K prompt stopped with
non-finite output. On Carnelian's own short-prompt panel its DFlash2 mode reaches 288.1 tok/s on a Python coding
prompt and about 153 on the English prompts, so its headline numbers depend on the prompt.

## 8. Remaining headroom and next candidates

**Memory roofline.** A step reads about 3.2 GB of weights and state. At about 850 GB/s that is 3.7-4.0 ms, against
10.0 ms measured. Achieved vs roofline per item (`lab-notes.md`, "Ceiling study"):

| item | achieved | roofline | ratio |
|---|---|---|---|
| MoE layer (real routing, 17.6 distinct experts, 31 MB) | ~75 µs | ~37 µs | 49% |
| GDN `in_proj` | 25 µs | 18.6 µs | 74% |
| GDN `out_proj` | 16 µs | 6.2 µs | 39% |
| LM head | 428 µs | 374 µs | 87% |
| hc3 | 24 µs | 5 µs | 21% |

**Dispatch.** A profiled step has 672 kernels, with 2.56 ms in gaps of under 30 µs. The command-processor floor is
about 2.3 µs per graph node. Every fusion that removes a node is worth about 2.3 µs, whatever the category.

**Decode monokernel (one persistent kernel per layer, as on gfx950) does not transfer to gfx1100.** In a
microbenchmark with 96 CTAs and 32 stages, a graph node costs 2.17-2.28 µs per stage. A persistent kernel that hands
off through a cross-CTA mailbox with acquire-atomic polling costs 23.3 µs per stage. Polling with volatile loads and
a full grid barrier both hung. On this GPU an in-kernel handoff costs more than a graph launch.

Candidates, with estimates. At unchanged acceptance, tok/s scales as 10.0 / (10.0 - saved ms):

| candidate | basis | estimate (ms/step) |
|---|---|---|
| MoE kernel restructure | 40 layers × (75 - 37) µs is the gap to roofline; a gather-read floor of the routed experts is 50 µs per layer; the in-model number is ~81 µs per layer under the profiler | up to ~1.5 theoretical; realistic 0.3-0.6 |
| hc3 rewrite that removes serial latency (persistent phase A, per-token ready counters instead of a grid barrier) | realistic floor 12-14 µs per call vs about 24 µs, 78 calls | 0.3-0.5 |
| node-count reduction (more epilogue fusion of small kernels) | about 2.3 µs per node removed, about 670 kernels per step | 0.1-0.3 |
| `out_proj` | 39% of roofline, but latency-bound: K-split gains only 1.1 µs per call | about 0.03 |
| draft acceptance | 1.74-1.75 accepted drafts per step (raw_acc) in the latest runs that recorded it, so about 2.7 tokens per step; each +0.1 accepted is about +4% tok/s | open: needs a diagnosis of where drafts are rejected |

If the MoE and hc3 items reach their realistic estimates, the step would be about 8.9-9.4 ms, or about 265-280 tok/s
at the current acceptance. Getting closer to the 4 ms roofline needs more tokens per step or a different weight
format, not more kernel tuning.

## 9. Round 2

The ceiling study (section 8) ranked MoE and hc3 first. The MoE plan did not survive measurement; hc3, the eager work
between replays and the DFlash2 drafting glue did. Generated (`w7900d-data/levers.md`), same A/B protocol as
section 3 (3 GPUs, alternating, n runs per arm):

| lever | experiment | n | ms/step off -> on | delta ms | 4K tok/s off -> on | 16K tok/s off -> on | between-replay ms off -> on | verdict |
|---|---|---|---|---|---|---|---|---|
| HC3_GS=4 | hc3_gs4 | 6/6 | 9.993 -> 9.885 | -0.108 | 248.8 -> 244.8 | 217.1 -> 224.8 | | kept |
| HC3_CKRB=512:16 | hc3_ckrb_dnswap | 6/6 | 9.928 -> 9.867 | -0.061 | 241.8 -> 259.7 | 228.1 -> 228.9 | | kept |
| MOE_DN_SWAP=0 | hc3_ckrb_dnswap | 6/6 | 9.867 -> 10.057 | +0.190 | 259.7 -> 246.9 | 228.9 -> 225.2 | | dropped |
| PLE_FILL + GDN_COMMIT_SPLIT1 | eager_trim | 6/6 | 9.852 -> 9.843 | -0.009 | 253.1 -> 252.5 | 223.4 -> 234.8 | 0.198 -> 0.183 | kept |
| SCORE2 + WALK_FUSE | drafter_fuse | 6/6 | 9.832 -> 9.790 | -0.042 | 247.3 -> 259.9 | 229.8 -> 237.2 | 0.187 -> 0.188 | kept |
| MOE_LIVEFIRST | moe_livefirst | 6/6 | 9.793 -> 10.328 | +0.535 | 251.2 -> 243.9 | 225.1 -> 217.7 | 0.190 -> 0.187 | dropped |
| PUBLISH_FUSE + REPEAT_FUSE | glue_fuse | 6/6 | 9.808 -> 9.738 | -0.070 | 254.8 -> 257.2 | 233.5 -> 232.7 | 0.190 -> 0.188 | kept |

"Between-replay ms" is the median gap between two decode replays, the eager work outside the graph (recorded from
round 2 on). The replay time does not include it.

The round-2 final set (all kept levers) over 24 runs is in section 2: 9.767 ms per step, 4K 257.1 tok/s, 16K 230.4
tok/s; GSM 288/300.

### What each round-2 lever does

**TSW7_HC3_GS=4 (-0.108 ms).** hc3 launches 288 CTAs for phase A, but only 128 of them have a phase-B tile. Before,
all 288 waited at the grid barrier. Now the other 160 count themselves in and exit. Bench T=8: 23.3 -> 21.9 µs per
call, outputs equal.

**TSW7_HC3_CKRB=512:16 (-0.061 ms).** Phase A sums the projection partials with fp32 atomics. Replacing them with plain
stores (wrong result, timing only) saved about 1.7 µs per call, so atomics were a real cost (fp32 atomics run at
about 10-50 G/s on this card, `lab-notes.md`). K chunks of 512 with 16 rows per CTA halve the adds per output at the
same register count. Bench with the token mask, keep 8: 21.6 -> 20.5 µs per call; outputs equal.

**TSW7_PLE_FILL, TSW7_GDN_COMMIT_SPLIT1 (between-replay gap 0.198 -> 0.183 ms).** A profile with Python stacks showed
about 33 launches per step outside the graph. Two were redundant: the PLE refresh refilled two block-id buffers that
only need their padding rows reset, and the GDN acceptance round launched 1050 mostly-empty programs where 30 suffice
(it only folds requests that just ended).

**TSW7_SCORE2, TSW7_WALK_FUSE (-0.042 ms).** DFlash2's candidate scorer (`_score_edges`: two codebook gathers, a
concatenation, a product, an einsum and an add) is one Triton kernel: 23.7 -> 7.1 µs, bitwise equal to the torch
spelling. The walk's tail (greedy slot fix-up and the draft-sample record, 7 small torch kernels) is one launch, and
the single-rank candidate pairs no longer go through a landing copy.

**TSW7_PUBLISH_FUSE, TSW7_REPEAT_FUSE (-0.070 ms).** `publish_draft_window` (cast, scatter, ready flags) is one launch,
and the first layer's hyper-connection `repeat` is one vectorized copy. Both bitwise equal.

### Dropped in round 2

| idea | measurement | reason |
|---|---|---|
| fuse the MoE down projection into the gate_up kernel with fp32 atomic accumulation | 460 CTAs adding 2048 values into 3 rows take 101.8 µs (`lab-notes.md`) | atomics cost more than the whole MoE |
| MoE grid order: token-slow down2s (`MOE_DN_SWAP=0`), live tokens first (`MOE_LIVEFIRST`) | bench: masked CTAs cost about 2-3 µs per call; in the model +0.190 and +0.535 ms | both lose L2/MALL locality in the model |
| GPU perf level high / power profiles | hc3 bench: high 26.5-27.0 vs 23.3-23.5 µs; COMPUTE equals the boot default | no gain |

### Remaining headroom after round 2

- The eager work between replays is still about 0.18 ms per step. Hiding it needs the next round's metadata refresh
  to overlap the draft tail on a second stream, as the decode graphs already do for Eagle MTP on NVIDIA.
- MoE: the kernels reach about 60% of the gather-read floor (cold: gate_up + down 70.7 µs vs 41.9 µs). No
  restructure without atomics has helped so far.
- Small torch kernels remain in the graph around sampling and verification, each a few µs plus a dispatch.

## 10. Round 3

Generated (`w7900d-data/levers.md`). From this round the per-run step period (replay start to replay start, eager
work included) is recorded, because with the stream overlap the replay end event fires at the draft release point.

| lever | experiment | n | ms/step off -> on | 4K tok/s off -> on | 16K tok/s off -> on | step period ms off -> on | verdict |
|---|---|---|---|---|---|---|---|
| DCONV_FUSE | dconv_fuse | 6/6 | 9.757 -> 9.757 | 249.3 -> 264.6 | 227.8 -> 234.4 | | no change |
| DCONV_FUSE + GLUE2 | draft_overlap | 6/6 | 9.743 -> 9.803 | 253.9 -> 250.6 | 236.0 -> 232.5 | 9.880 -> 9.873 | no change |
| DFLASH_OVERLAP | draft_overlap | 6/6 | 9.803 -> 9.492 | 250.6 -> 238.3 | 232.5 -> 228.9 | 9.873 -> 10.142 | slower |

- **TSW7_DCONV_FUSE** folds each drafter sublayer's second grouped conv into the residual add + RMSNorm that follows
  it (10 fewer launches per step, verified in a profile; bitwise equal). The step time did not move.
- **TSW7_GLUE2** turns two two-op tails of the drafter into one launch each. No measurable change.
- **TSW7_DFLASH_OVERLAP** (with TSW7_HIP_OVERLAP) reuses the runtime's draft-tail overlap: the decode graph releases the
  forward stream after the draft forward, and the commit and next-round refresh run on it while the candidate
  selection, walk and publish finish on the round stream. It is correct (GSM 290/300), but the draft tail is only
  about 0.25 ms, so at most the 0.18 ms of eager work can hide behind it, and the cross-stream hand-off made the
  step period 0.27 ms longer. Dropped.

None of the three landed, so the round-2 final set and its 24-run number (section 2) stay the reference.

## 11. Round 4

Goal: beyond 257 tok/s. Candidates were MoE efficiency, the serial latency in hc3 and out_proj, and the kernel count.
The same rules apply (ABBA, n >= 6, GSM8K and retrieval gates), plus from this round the multi-prompt acceptance check
of section 1: a change that is not bitwise identical is kept on its step period and on unchanged multi-prompt
acceptance, and the single-prompt 4K/16K numbers are reported next to it.

Result (generated, `w7900d-data/summary.md`, pooled rows; `round4_as` = `rfive` arm b + `finalfour`, `round4_final` =
`asii` arm b + `finalfive`):

| pooled set | runs | replay ms (min-max of runs) | decode 4K tok/s (min-max of runs) | decode 16K tok/s |
|---|---|---|---|---|
| round2_final | 24 | 9.767 (9.67-9.83) | 257.1 (234.3-277.3) | 230.4 |
| round4_as | 24 | 9.592 (9.48-9.69) | 266.6 (244.0-288.6) | 236.8 |
| round4_final | 24 | 9.549 (9.49-9.63) | 257.4 (241.7-274.8) | 238.9 |

The round-4 final set has the shortest step (9.549 ms replay against 9.767 in round 2, -2.2%) and the best 16K
number. Its 4K number is lower than that of the QSA_AS variant because of the benchmark's second 4K request (see
"Benchmark composition" below), not because of a slower step or lower acceptance.

Levers (generated, `w7900d-data/levers.md`):

| lever | experiment | runs/arm | ms/step off -> on | delta ms | 4K tok/s off -> on | 16K tok/s off -> on | between-replay ms off -> on | step period ms off -> on | tokens/step 4K off -> on | verdict |
|---|---|---|---|---|---|---|---|---|---|---|
| NOP_NODES: probe, 60 empty graph nodes per step | nop_nodes | 6/6 | 9.758 -> 9.933 | +0.175 | 250.1 -> 253.2 | 237.3 -> 231.5 | 0.187 -> 0.190 | 9.887 -> 10.060 | 2.589 -> 2.684 | probe |
| TAP_HC3: hc3 writes the DFlash tap | tap_hc3 | 6/6 | 9.757 -> 9.757 | +0.000 | 261.4 -> 258.3 | 237.4 -> 236.1 | 0.190 -> 0.190 | 9.879 -> 9.865 | 2.726 -> 2.632 | kept (in the set) |
| DCONV_FUSE + GLUE2 + TAP_HC3 | smallfuse | 12/12 | 9.758 -> 9.724 | -0.034 | 254.8 -> 255.2 | 234.3 -> 235.2 | 0.188 -> 0.189 | 9.892 -> 9.847 | 2.643 -> 2.665 | kept |
| QSA BN16/NW2 + AS (on DCONV_FUSE + GLUE2 + TAP_HC3) | qsacfg | 12/12 | 9.733 -> 9.609 | -0.124 | 255.0 -> 235.2 | 237.2 -> 226.4 | 0.188 -> 0.183 | 9.853 -> 9.725 | 2.610 -> 2.447 | BN16/NW2 dropped |
| QSA BN16/NW2 tile (same base) | qsasplit | 6/6 | 9.732 -> 9.620 | -0.112 | 265.3 -> 254.4 | 227.5 -> 228.5 | 0.187 -> 0.185 | 9.831 -> 9.738 | 2.730 -> 2.650 | dropped (acceptance) |
| QSA_AS=64:4 adaptive splits (same base) | qsasplit | 6/6 | 9.732 -> 9.635 | -0.097 | 265.3 -> 257.6 | 227.5 -> 231.9 | 0.187 -> 0.190 | 9.831 -> 9.715 | 2.730 -> 2.672 | kept |
| batch: DCONV_FUSE + GLUE2 + TAP_HC3 + QSA_AS + SEL3_SLOTS + RMSG_BR (vs round-2 final) | rfour | 12/12 | 9.762 -> 9.488 | -0.274 | 250.4 -> 221.7 | 233.8 -> 233.4 | 0.186 -> 0.188 | 9.896 -> 9.589 | 2.607 -> 2.245 | RMSG_BR dropped |
| SEL3_SLOTS (on DCONV_FUSE + GLUE2 + TAP_HC3 + QSA_AS) | bisect | 6/6 | 9.635 -> 9.638 | +0.003 | 268.9 -> 275.4 | 230.6 -> 238.8 | 0.187 -> 0.190 | 9.716 -> 9.694 | 2.720 -> 2.797 | kept |
| RMSG_BR (on DCONV_FUSE + GLUE2 + TAP_HC3 + QSA_AS) | bisect | 6/6 | 9.635 -> 9.588 | -0.047 | 268.9 -> 222.4 | 230.6 -> 236.7 | 0.187 -> 0.187 | 9.716 -> 9.668 | 2.720 -> 2.258 | dropped (acceptance) |
| round-4 set: DCONV_FUSE + GLUE2 + TAP_HC3 + QSA_AS + SEL3_SLOTS (vs round-2 final) | rfive | 12/12 | 9.787 -> 9.596 | -0.191 | 252.8 -> 265.6 | 233.6 -> 235.5 | 0.188 -> 0.187 | 9.893 -> 9.702 | 2.611 -> 2.692 | kept |
| QSA_AS2=192 instead of QSA_AS=64:4 (on the round-4 set) | asii | 12/12 | 9.573 -> 9.541 | -0.032 | 261.8 -> 252.4 | 235.1 -> 237.4 | 0.190 -> 0.188 | 9.690 -> 9.637 | 2.668 -> 2.572 | kept (round-4 final set) |

Multi-prompt acceptance (generated, `w7900d-data/multi_prompt.md`; 100 GSM8K questions per server, one at a time):

| experiment | arm | configuration | servers | tokens/step (each server) | tokens/step mean | decode tok/s mean |
|---|---|---|---|---|---|---|
| mpasii | a | round-4 set with QSA_AS=64:4 | 6 | 4.688, 4.781, 4.792, 4.717, 4.771, 4.741 | 4.748 | 411.7 |
| mpasii | b | same with QSA_AS2=192 instead | 6 | 4.723, 4.733, 4.706, 4.760, 4.755, 4.770 | 4.741 | 412.1 |
| mpfinal | a | round-2 final | 3 | 4.742, 4.686, 4.703 | 4.710 | 405.5 |
| mpfinal | b | + round-4 set with QSA_AS=64:4 | 3 | 4.702, 4.731, 4.728 | 4.720 | 409.2 |
| mpflag | a | round-2 final | 3 | 4.695, 4.737, 4.732 | 4.721 | 407.2 |
| mpflag | d | + DCONV_FUSE + GLUE2 | 3 | 4.740, 4.743, 4.718 | 4.734 | 409.0 |
| mpflag | e | + SEL3_SLOTS | 3 | 4.745, 4.744, 4.741 | 4.743 | 409.6 |
| mpflag | n | + QSA BN16/NW2 | 3 | 4.659, 4.712, 4.700 | 4.690 | 406.4 |
| mpflag | r | + RMSG_BR | 3 | 4.648, 4.694, 4.646 | 4.663 | 404.0 |
| mpflag | s | + QSA_AS=64:4 | 3 | 4.767, 4.729, 4.800 | 4.765 | 409.0 |
| mpflag | t | + TAP_HC3 | 3 | 4.766, 4.710, 4.751 | 4.742 | 409.1 |
| mprompt | a | round-2 final | 3 | 4.733, 4.772, 4.723 | 4.743 | 408.3 |
| mprompt | b | + round-4 batch incl. RMSG_BR | 3 | 4.659, 4.660, 4.638 | 4.652 | 407.1 |

GSM8K (300, greedy; `gsm_round4.txt`): round-4 final set 289/288/289/290/288, QSA_AS variant 288/289/289/288/288,
round-2 final 289/289/288/289. Retrieval passes in every run.

### What each round-4 lever does

- **TSW7_DCONV_FUSE + TSW7_GLUE2** (round 3, now kept together with TAP_HC3): drafter conv folded into the next residual +
  RMSNorm and two two-op drafter tails as one launch each; bitwise equal.
- **TSW7_TAP_HC3**: hc3 writes the DFlash tap row (the attention input of a capture layer) as a second output, so the
  tap copy launch disappears; the tap rows equal the copied rows in all 1240 calls checked in an eager run.
- **TSW7_SEL3_SLOTS**: the select3 block top-k writes the physical KV slots itself (column k x 4 + j is block[k] x 4 + j
  through the page table), so the slot-expansion launch disappears; bitwise equal.
- **TSW7_QSA_AS2=192** (replaces TSW7_QSA_AS=64:4): after the DCONF confidence cut usually only 2-4 of the 8 verify rows
  stay, and with the default 13 splits (160 slots each) that leaves 52-78 programs, each with a long serial loop. The
  kernel now reads the kept-row count and picks the split count so that about 192 programs run (at least two key
  blocks per split); the grid carries the largest count and the extra programs exit, and the merge applies the same
  rule. Bench (`bench_round4.txt`): 38.3 -> 25.6 us at 1 kept row, 38.8 -> 29.1 at 2, 40.5 -> 34.7 at 3,
  42.8 -> 37.2 at 4, 44.7 -> 42.7 at 5, within 0.8 us above that. The first version, AS=64:4, switched between two
  fixed split counts and was 6.8 us slower than the default at exactly 4 kept rows.

- **TSW7_W4V_SWIGLU** (after the gate): the drafter's gate/up weight rows are interleaved per 64-row block at load,
  so each lane of the w4v GEMV holds the gate and the up row of one column and the epilogue writes silu(gate) x up;
  the separate activation launch (5 per step) goes. Bitwise equal; step period 9.642 -> 9.618 ms (`swig`, 12 vs 12).

- **TSW7_GDN_CHAIN** (after the review): the gated RMSNorm of each GDN layer runs inside the w4v out_proj GEMV. Every
  CTA normalises 8 of the 256 (token, head) rows, then a grid barrier (a non-returning arrive atomic and one
  cache-bypassing poller per CTA; a cross-CTA hand-off costs 0.6-0.9 us inside a graph, against 2.3-2.9 us per graph
  node), then the unchanged GEMV. One launch fewer per GDN layer (30 per step); bitwise equal; step period 9.625 ->
  9.536 ms (`gdnchain`, 12 vs 12).

- **TSW7_DRAFT_NORM_GEMV** (after the review): the drafter's residual + RMSNorm runs inside the w8a8f GEMV that
  consumes it (row-per-CTA norm and int8 quantisation, grid barrier, GEMV); 9 launches fewer per step; bitwise equal;
  step period 9.532 -> 9.508 ms (`dnorm`, 12 vs 12). Taken off after a 30-prompt run with it and HC3_ROUTE produced
  invalid token ids; the bisect cleared it (DRAFT_NORM_GEMV alone: 60 + 60 + 60 requests on the 30-prompt set, no
  invalid token; `oov_hc3route.txt`). Re-measured on the CU-mode build with HC3_ROUTE: 9.390 -> 9.344 ms (`dnorm_cu`,
  20 vs 20, t 4.1, the same sign on all 4 GPUs), GSM8K 291/300, two 180-request gates clean; kept.

- **TSW7_HC3_ROUTE** (after the review): the MoE router (GEMV over 256 experts, A8 quantisation of the MoE input,
  top-8) runs as extra phases of the pre-MLP hc3, on the CTAs that have no phase-B tile, after a counter wait; one
  launch fewer per MoE layer (40 per step). Router outputs bitwise equal; step period 9.545 -> 9.325 ms (`hcroute`,
  12 vs 12); GSM8K 290/300. **Withdrawn, then reworked:** it exposed the invalid token ids (248319) on the
  30-prompt set (cause below). The router CTAs no longer run their instruction-cache warm-up pass beside phase B;
  they only prefetch and wait. Re-measured on the CU-mode build: step period 9.537 -> 9.387 ms (`hcroute_cu`, 8 vs 8),
  GSM8K 291/300, 180-request gate and 3 x 60 guard requests clean; kept.

- **Invalid tokens: cause and fixes.** A NaN in an hc3 output reached the logits; the greedy sampler then returned
  INT32_MAX, which the engine clamped to 248319. A debug guard (TSW7_GUARD=1: in-graph NaN/Inf checkpoints per layer
  stage and per hc3 call, hc3 state checks, sampled-id checks) names the first bad tensor: the `mixed` output of one
  hc3 launch with finite inputs and clean state. The fault is in hc3 phase B in WGP mode: one CTA uses wrong
  first-chunk activations, so one 16-column output tile is wrong (one row NaN). Its frequency depends on the timing of
  the neighbouring kernels, and the synthetic stress and the model disagree on which timing triggers it, so only
  in-model runs decide (`oov_hc3route.txt`, `hc3_codewarm_arms.txt`, `runs/cfg3.tsv`):

  | configuration | in the model (30-prompt set, requests without an invalid token) | flushed stress (bad launches) |
  |---|---|---|
  | WGP mode, code warm-up on (TSW7_CODEWARM=1) | 180/180 + 60/60 | plain hc3 2 / ~30M; with the router warm pass 18-35 / 600k |
  | WGP mode, code warm-up off | base build: 1 of 3 servers fails (request 13); a build that also carried the in-kernel watchdog: 3 of 3 and 3 of 3 (requests 0-43, also with the AQL patch off) | 0 / 10.2M |
  | WGP mode + HC3_ROUTE with its warm pass | fails (bisect, guard runs) | 14-35 / 600k |
  | CU mode, code warm-up on | 180/180 (headline below) | 0 / 1.2M with the router warm pass |
  | CU mode, code warm-up off | 240/240 | - |

  The mechanism is not explained: not VOPD, not the lgkmcnt waits, not a VGPR reuse after the LDS stores, not the
  acquire-fence removal, not a stale generation/parity read, and all kernel packets carry the barrier bit; in the
  stress the code warm-up of the preceding kernel (scalar loads of its own .text) was enough to trigger it, while in
  the model the base build with the code warm-up off failed on 1 of 3 servers. The clean evidence against WGP mode
  is that stress fault (plain hc3 2 in ~30M on a tree without any watchdog), the HC3_ROUTE guard runs (first bad
  tensor a merged hc3 `mixed`) and that 1 of 3; the WGP + code-warm-up-off guard trip at step 610 and the 3/3
  failures ran on a tree with the in-kernel watchdog and are not counted. Enough to prefer CU mode, not a proof. Fixes:
  - every hc3 launch compiles in CU mode (a workgroup's waves stay on one CU); TSW7_HC3_WGP=1 restores WGP mode;
  - the code warm-up stays on (CU mode is clean both ways; it is worth about 0.35 ms per step: `cfg3`, CU mode 9.840
    ms without vs 9.495 ms with it);
  - HC3_ROUTE's router CTAs no longer compute beside phase B;
  - CU mode cannot keep the 272-CTA grid resident when another queue's kernels hold CU slots (side-stream GEMM test:
    hang), and a smaller grid costs about 7 us per launch (`ckrb` bench: 21.45 us at 272 CTAs, 28.6-28.9 us at
    136-144; 72 CTAs gives wrong results). So the servers keep one stream per GPU (exclusive GPU), and a host-side
    watchdog (TSW7_WATCHDOG_S, default 60 s) watches an event recorded after each decode-graph replay and aborts the
    process with a message if it has not completed, so a co-runner gives a loud failure instead of a silent hang. An
    in-kernel watchdog (spin waits that give up and set a flag the host reads) was tried and dropped: with it the
    model failed on 4 of 5 servers, while each half alone and the unmodified build were clean; `s_trap` is a no-op
    without a trap handler and a deliberate far store hangs the queue. A two-launch hc3 (no grid barrier) is the
    fallback if exclusivity cannot be guaranteed.
  - Lesson: a synthetic stress can miss the model's failure mode (0 in 10.2M where the model failed within 600
    steps); hc3 changes are accepted only after an in-model guard run (3 servers x 60 requests, no bad slot) and the
    180-request gate on the exact artefact.

- **w4v: layout 1 for N=2048 and a single-pass epilogue** (after the round-4 profile, `kernel_profile_round4.txt`,
  `w4v_roofline_round4.txt`: w4v ran at 1.74x its byte floor, the N=2048 GEMVs at 2.7-3.2x). The N=2048 shapes now
  use the step-major weight layout, and the epilogue reads the LDS partials once and sums them per thread (one barrier
  instead of 16 layout conversions with 2 barriers each); it applies to every w4v shape except the conv and swiglu
  epilogues. Bitwise equal (kernel tests, and in the model every non-conv, non-swiglu w4v call recomputed with the old
  module inside the graphs: 0 mismatches over ~1000 steps). K-splits with a deterministic reduction were all slower.
  Step period 9.320 -> 9.044 ms (`w4v_epi`, 8 vs 8, t 25.8); gate 180, guard 3 x 60 clean.

- **hc3 V=1061** (phase-A/B rewrite): native no-return fp32 atomics instead of compare-and-swap loops (which waited for
  the in-flight phase-B weight loads), a barrier with one no-return arrival atomic per CTA (counters alternate by
  launch parity), and a leaner phase B (activations quantized once, the K partials reduced through LDS so the epilogue
  runs once per output); 185 VGPRs (240 with the router). Graph-timed 21.56 -> 14.70 us at 8 kept rows. `mixed` is
  not bitwise equal (at most ~20 of 1.33M elements differ by <= 1 bf16 ulp, within the old kernel's own run-to-run
  spread); combined/inject are bitwise. `hc3()` asserts at launch that the CTAs that wait (129 plain, 209 with the
  router) fit the guaranteed co-residency computed from the compiled kernel (384 / 288 in CU mode); the router form
  falls back to the plain path otherwise. Step period 9.046 -> 8.635 ms (`hc3v1061`, 8 vs 8, t 36); gate 180, guard
  3 x 60 clean, flushed stress 600k launches clean; full GSM8K (1319, one request at a time) paired against the
  previous build: 1262 both, 12 only the new build, 8 only the old.

- **GDN in_proj: the conv epilogue in one LDS window** (`gdn_conv_epi_check.txt`,
  `tools/w7900d/bench/gdn_conv_bench.py`). The in_proj GEMV (N=12352, K=2048) applies the depthwise conv and SiLU in
  its epilogue; that epilogue converted every accumulator through LDS on its own. It now writes the reduced rows and
  the 3 history rows into one LDS window, computes each output once per CTA, and loads the conv taps and history behind
  the first weight tiles. Out, ring and conv_state are bitwise equal to the previous kernel (48 of 48 checks: keep 8 /
  3, ring head 5 / 0). Graph-timed 30.97 -> 27.51 us per layer at 8 kept rows. Step period 8.638 -> 8.528 ms
  (`gdn_conv_epi`, 8 vs 8, t 12.7); gate 180 and guard 3 x 60 clean. The first full GSM8K run hit one degenerate
  request (problem 547: normal decoding, then acceptance 1.00 to the token limit and an HTTP 500; see
  `gsm_w40f1_event.txt`) on a GPU where an unrelated probe had page-faulted 18 minutes before. Three more full GSM8K
  runs (1272, 1280, 1268 / 1319; 0 errors, 0 truncated, paired against the previous build p >= 0.24) and problem 547
  replayed 20 times per GPU on 3 GPUs with the guard on (60 of 60 stop, 0 bad slots; the previous build the same) did
  not reproduce it. Greedy outputs are not run-to-run identical on either build (19-20 distinct outputs of 20), so the
  exact trajectory cannot be replayed; the event stays recorded as unexplained.

- **Tripwire for degenerate decodes** (`TSW7_TRIPWIRE=1`, on in `flags_best.env`): the host checks each decode step's
  already-copied results for an invalid token id or NaN flag, or 64 consecutive steps that keep one token, and logs the
  request, its last tokens and the flag set, so a recurrence leaves evidence. No GPU work; step period 8.519 -> 8.513 ms
  (`tripwire`, 8 vs 8, no cost); both triggers fire in a smoke with lowered thresholds (`tripwire_check.txt`).

- **QSA_LAT** (`TSW7_QSA_LAT=1`): the QSA split-attention kernel issues fewer dependent loads (Q.K^T as four 64-wide
  dots in place, V gathered once, the next block's slot ids prefetched, the kept-row count read once), the merge is
  vectorized in the same accumulation order, and the split budget is 384 (`TSW7_QSA_LAT_P`). The old kernel spilled
  44 VGPRs; this one uses 229 with no spill. Outputs are within 2 bf16 ulp of the previous path (bitwise at 1-2 kept
  rows; bitwise at every row count with P=192, which saves nothing). Step period 8.570 -> 8.511 ms on GPU 2 (`qsa_lat`,
  8 vs 8, t 3.6) and 8.512 -> 8.451 ms on GPUs 0/1 (`qsa_lat_b`, 8 vs 8, t 5.0); gate 180, guard 3 x 60, mixed soak
  4 x 60 clean; full GSM8K 4 runs against 4 runs of the previous build, per-problem sign test p 0.62 (`gsm_round4.txt`).

- **MoE prefill grid** (`TSW7_MOE_GRID_MULT=8`): the routed-MoE prefill kernels launch a persistent grid of
  `multi_processor_count` programs, which is 48 on gfx1100 (WGPs, not the 96 CUs), so most wave slots sat idle in
  prefill. Eight programs per reported multiprocessor (384) leave every tile's computation unchanged (outputs
  bitwise equal). TTFT 1.605 -> 1.240 s at 4K and 6.25 -> 5.15 s at 16K (`moe_grid_ttft.tsv`, 8 servers per arm on GPUs
  0/1; one 4K request on the first server of the new tree took 3.29 s with a cold compile cache and is excluded from the
  4K figure); decode step unchanged (`moe_grid`, 8.480 vs 8.468 ms). Gate 180 clean, full GSM8K 1262 / 1273 vs the base
  x 4, sign test p 0.35. A sweep of every device-property-sized grid that runs on gfx1100 found no other one that
  costs time (`~` 1 ms of TTFT at most).

- **MoE prefill kernel** (`TSW7_MOE_PF=1`, batches over 512 tokens): MXFP4 weights unpacked exactly (E2M1 x E8M0, via
  `v_perm_b32`) once per tile and reused across 64 tokens, bf16 activations with fp32 accumulation (W4A16 instead of the
  previous W4A4), tokens grouped by expert on the GPU, SwiGLU fused into gate/up, each route's output written to its own
  slot and the 8 routes summed in a fixed order (no atomics). Per layer 15.7 -> 4.5 ms at 4K tokens and 28.5 -> 8.1 ms at
  8K. It is closer to an fp32 reference than the path it replaces (kl-ref-2k 0.1130 -> 0.0972, top-1 95.11 -> 95.55%,
  `moe_pf_kl.txt`). On 30 prompts x 3 servers per arm, paired by prompt (`moe_pf_e2e_summary.txt`): TTFT 1.254 -> 0.810 s
  at 4K and 4.876 -> 3.254 s at 16K; decode 265.0 -> 262.0 and 264.2 -> 258.6 tok/s (not significant, t -0.55 / -1.24);
  end-to-end request time (TTFT + 256 tokens) 2.214 -> 1.779 s and 5.837 -> 4.247 s. Guard 3 x 60, mixed soak 2 x 60
  and the 180 requests of the timing runs clean; full GSM8K 1260 / 1261 / 1264 vs the base x 6 (sign test p 0.34); 8-shot
  GSM8K over all 1319 problems (every prefill through the new kernel) 1231 -> 1241 (McNemar p 0.30).

### Benchmark composition

The original benchmark sends two different frozen prompts per length (seeds 0 and 1; neither is served from the prefix
cache). Every flag set of this branch answers the 4K seed-1 prompt with "I cannot fulfill the request ...", while the
upstream path and the no-speculation baseline answer it; at 16K both prompts are answered like upstream. The refusal
drafts much better (about 3.0 against 2.5 tokens per step), so each two-seed 4K number is half a refusal, and the
refusal's wording moves with small numerical changes (QSA_AS against QSA_AS2: seed 0 decodes at 240.1 against 239.4
tok/s, seed 1 at 289.9 against 275.3).

Probes with the best flags minus one switch (`bench_round4.txt`): only TSW7_TOPK_TRITON off answers the seed-1 prompt
like upstream. That switch routes prefill MoE through `triton_softmax_topk`, which is exact on gfx1100 (0 wrong expert
sets in 4096 rows, weights within 1.2e-7 of a torch reference, deterministic); the default path is a torch top-k with
the same math. With TOPK_TRITON on, other small numerical changes also flip the prompt back to an answer (the round-2
leave-one-out arms without the quantized GEMVs, without the MoE kernels and without speculative decoding). The refusal
is a first-token near-tie on one borderline prompt, not a state or cache bug. Switching TOPK_TRITON off costs about
7% decode on the wide set (`answers_wide.md`). The headline therefore moves to the wide prompt set (section 2), with a
refusal gate against the upstream path.

### Dropped in round 4

- **QSA BN16/NW2 tile** (52.3 -> 39.3 us at 8 rows) and **TSW7_RMSG_BR=1** (gated RMSNorm one row per program,
  3.13 -> 2.43 us): both are a few last bits off the default on some calls, and both lowered multi-prompt acceptance
  (4.690 and 4.663 vs 4.721 tokens per step on 3 servers each), which costs more than their 0.01-0.05 ms per step.
- **Union attention over the 8 verify rows**: the rows share many slots (union 1.58x one row), but the kernel is not
  bound by its gathers (every row given the same selection: 51-52 us either way).
- **QSA software prefetch** (slower: 36.4 -> 50.2 us at 3 kept rows), **QSA last-arriver merge** (54.7 -> 56.5 us),
  **bit-level FP8 KV decode** (178 us vs 54 us with bf16 KV), **hc3 with 2 warps** (over the register budget).
- **Graph node probe**: 60 empty kernels per step add 0.17 ms (~2.9 us each), which bounds what removing a launch is worth.

### Remaining headroom after round 4

- hc3 (78 calls, ~21 us each) and out_proj (30 calls, ~17 us) stay latency-chain bound; the cold 4.3 MB read floor of
  hc3 is ~10 us and the ideas left need in-kernel hand-offs, which cost at least a graph node on gfx1100.
- MoE (gate_up + down ~64 us per layer in the round-2 profile) is flat across configurations; dedup and MALL prefetch
  did not help earlier.
- The remaining fusion candidates (indexer compress + attention prologue, score + select) and a greedy fast path in
  the target sampler are estimated at about 0.02-0.04 ms per step each, close to what an A/B can resolve.

## 12. Correctness: inline-asm TRANS ops and the gfx11 TRANS-use hazard

Symptom. Rarely, an hc3 launch wrote a nonfinite value into one row of its `mixed` output although every input was
finite (in-model guard records: `hc3v1061_guard_trip.txt`, `hc3_v0_gate_fail.txt`). The NaN reached the logits, the
greedy sampler returned an out-of-range id and the request emitted invalid tokens. Synthetic stress (600k flushed
launches) and bitwise kernel tests never showed it; only long in-model runs did.

Cause. hc3's fast sigmoid uses inline-asm `v_exp_f32` and `v_rcp_f32`. On gfx11 a VALU instruction that reads the
result of a TRANS instruction within about five VALU instructions needs `s_waitcnt_depctr depctr_va_vdst(0)` first.
LLVM inserts that wait after the TRANS instructions it emits, but it cannot see instructions inside inline asm, so the
compiled hc3 kernels had 59-66 unprotected uses each. Whether a row goes bad depends only on code placement: the
kernel file before hc3 V=1061 has the same unprotected sites and was clean in the model, while an 11-line reordering
of its phase-A loads made it fail within about 20 requests. With the wait inside the asm that reordered kernel is clean
(two server runs, 37 and 34 answered requests); with `s_nop 0` in the same slots it fails at the first guarded step.

Fix and gate. The wait is now part of the asm string of `_rcp` and `_exp2` (output bitwise unchanged).
`tools/w7900d/bench/scan_asm_trans_hazard.py` scans every compiled kernel of a build's Triton cache for inline-asm
TRANS results read without the wait; every build must report 0 before its in-model gates count (only `hc3_kernel` ever
had any). The in-model gates themselves were tightened on the way: a host-side tripwire (`TSW7_TRIPWIRE`, invalid ids,
NaN flags and runs of one-token steps) and full GSM8K runs with the per-stage guard on (`hc3_fix_gates.txt`).

## 13. Appendix to the technical report

This section holds the detail that the [technical report](./w7900d-technical-report.md) summarizes: old-set results,
the adopted decode changes, the TRANS-hazard case study, the probe tables and the data index. Tables marked generated
are copied from files that `tools/w7900d/report/regen.sh` rebuilds.

### 13.1 Old-set results

Generated (`headline.md`, old set; decode and end-to-end are means over requests, TTFT the median):

| build | requests per length | 4K decode tok/s | 16K decode tok/s | 4K TTFT s | 16K TTFT s | 4K end-to-end s | 16K end-to-end s | refusals | source |
|---|---|---|---|---|---|---|---|---|---|
| upstream tokenspeed (platform fix only) | 90 | 27.9 | 28.0 | 1.72 | 6.44 | 10.93 | 15.64 | 0/180 | `competitors/old_set_req.tsv` (same runs as `answers_upstream_base.md`) |
| decode build | 90 | 264.0 | 259.9 | 1.61 | 6.29 | 2.61 | 7.26 | 6/180 | `runs/prefill/decode_build_gate.tsv` (the 180-request gate of `answers_hard30.md` row y) |
| MoE-prefill build | 90 | 262.0 | 258.6 | 0.80 | 3.25 | 1.78 | 4.25 | 0/180 | `runs/prefill/moe_pf.tsv` arm b |
| final candidate | 90 | 267.3 | 252.7 | 0.60 | 2.47 | 1.61 | 3.48 | 0/180 | `runs/prefill/final_gate.tsv`, `runs/answers/final.tsv` |
| w57 (previous build) | 90 | 264.5 | 254.2 | 0.60 | 2.47 | 1.64 | 3.47 | 0/180 | `runs/prefill/final_gate_w57.tsv`, `runs/answers/final_w57.tsv` |
| w56: w57 + the dropped alignment | 90 | 263.5 | 262.1 | 0.60 | 2.49 | 1.58 | 3.46 | 0/180 | `runs/prefill/final_gate_w56.tsv`, `runs/answers/final_w56.tsv` |
Same-card engines on the old set (generated, `competitors.md`; the tokenspeed rows are the decode build, measured on
the competitor card; 1 start for vLLM and SGLang; the "same-bytes check" row is a 3-request smoke):

| engine | weights | drafter | starts | decode tok/s 4K / 16K | decode median 4K / 16K | tokens/step 4K / 16K | TTFT s 4K / 16K | GSM8K-300 |
|---|---|---|---|---|---|---|---|---|
| tokenspeed, decode build (this branch) | Quark MXFP4 experts, int4/int8 dense (load-time) | DFlash2, 8 draft tokens | 3 | 261.6 / 259.3 | 261.7 / 259.0 | 2.43 / 2.47 | 1.61 / 6.26 | 288/300 |
| tokenspeed, earlier decode build (this branch) | Quark MXFP4 + int4/int8 dense | DFlash2, 8 | 3 | 247.9 / 248.9 | 247.0 / 250.3 | 2.41 / 2.48 | 1.61 / 6.23 | 289/300 |
| tokenspeed upstream (platform fix only) | Quark MXFP4 | DFlash2, 8 | 3 | 27.9 / 28.0 | 27.8 / 28.1 | 2.53 / 2.59 | 1.72 / 6.44 | 283/300 |
| Strata-rdna3 (community fork) | UD-IQ4_XS | DFlash2 Q8 (RadixArk), spec 8, conf 0.35 | 3 | 219.7 / 214.9 | 222.4 / 214.7 | 2.41 / 2.34 | 0.71 / 2.62 | 291/300 |
| Strata-rdna3 (community fork) | UD-Q4_K_M | DFlash2 Q8, spec 8, conf 0.35 | 3 | 201.0 / 201.2 | 203.8 / 205.3 | 2.33 / 2.35 | 0.71 / 2.62 | 289/300 |
| Strata-rdna3 (same-bytes check) | UD-IQ3_XXS | DFlash2 Q8, spec 8, conf 0.35 | 1 | 216.2 / 227.3 | 226.8 / 224.1 | - / - | 0.77 / 2.74 | 290/300 |
| Carnelian | UD-IQ4_XS | DFlash2 Q8, spec 6, draft-cap 6, conf 0.40, lookup-chain 3 | 3 | 147.2 / 149.2 | 148.1 / 149.1 | 2.2 / 2.25 | 0.81 / 2.88 | 287/300 |
| Strata upstream | UD-Q4_K_XL | MTP (in-file blk.40, native), spec 4, min-p 0.5 | 3 | 131.6 / 126.5 | 131.3 / 126.4 | 2.24 / 2.17 | 0.88 / 3.14 | 293/300 |
| llama.cpp | UD-Q4_K_XL | DFlash2 (RadixArk -> GGUF bf16), n-max 3 | 3 | 98.9 / 101.9 | 102.2 / 103.1 | 2.36 / 2.41 | 1.68 / 6.38 | 291/300 |
| vLLM | Quark MXFP4 (same checkpoint as ours; MXFP4 via Quark emulation on gfx1100) | MTP, 1 token | 1 | 67.1 / 67.5 | 67.4 / 67.8 | 1.78 / 1.78 | 1.56 / 6.71 | 286/300 |
| SGLang (AMD RDNA contest image) | UD-Q4_K_M (contest-pinned revision) | none (no MTP / graphs per its README) | 1 | 15.8 / 15.8 | 15.8 / 15.7 | 1.0 / 1.0 | 2.22 / 9.75 | 291/300 |

![Decode tok/s of every engine on the old set](./w7900d-data/fig_competitors_oldset.svg)

GSM8K-300 on the same harness (generated, `gsm300.md`):

| engine | weights | GSM8K-300 |
|---|---|---|
| tokenspeed, final candidate (this branch) | Quark MXFP4 experts, int4/int8 dense (load-time) | 286/300 |
| tokenspeed, decode build (this branch) | Quark MXFP4 experts, int4/int8 dense (load-time) | 288/300 |
| tokenspeed upstream (platform fix only) | Quark MXFP4 | 283/300 |
| Strata-rdna3 (community fork) | UD-IQ4_XS | 291/300 |
| Strata-rdna3 (community fork) | UD-Q4_K_M | 289/300 |
| Carnelian | UD-IQ4_XS | 287/300 |
| Strata upstream | UD-Q4_K_XL | 293/300 |
| llama.cpp | UD-Q4_K_XL | 291/300 |
| vLLM | Quark MXFP4 (same checkpoint as ours; MXFP4 via Quark emulation on gfx1100) | 286/300 |
| SGLang (AMD RDNA contest image) | UD-Q4_K_M (contest-pinned revision) | 291/300 |

Answers of the final candidate on the old set (generated, `answers_final.md`):

| configuration | prompt | requests | decode tok/s | tokens/step | refusals | retrieval pass | first 64 tokens = reference |
|---|---|---|---|---|---|---|---|
| final candidate | 4K | 90 | 267.3 | 2.458 | 0 | 90 | 90/90 |
| final candidate | 16K | 90 | 252.7 | 2.360 | 0 | 90 | 90/90 |

### 13.2 Adopted decode changes after the leave-one-out

Generated (`decode_steps.md`):

| order | change | experiment | step period ms off -> on |
|---|---|---|---|
| 1 | fewer drafter launches, KV-slot select, sparse-attention splits | rfive | 9.893 -> 9.702 |
| 2 | sparse-attention split count from the kept rows | asii | 9.690 -> 9.637 |
| 3 | SwiGLU inside the drafter GEMV | swig | 9.642 -> 9.618 |
| 4 | gated norm inside the GDN out-projection | gdnchain | 9.625 -> 9.536 |
| 5 | MoE router inside hc3 (CU-mode build) | hcroute_cu | 9.537 -> 9.387 |
| 6 | drafter norm inside its GEMV | dnorm_cu | 9.390 -> 9.344 |
| 7 | W4 GEMV layout and single-pass epilogue | w4v_epi | 9.320 -> 9.044 |
| 8 | hc3 rewrite: native atomics, lean phase B | hc3v1061 | 9.046 -> 8.635 |
| 9 | GDN conv epilogue in one LDS window | gdn_conv_epi | 8.638 -> 8.528 |
| 10 | sparse attention with fewer dependent loads | qsa_lat | 8.570 -> 8.511 |

The complete per-lever list, including the dropped levers, is in `levers.md` and in sections 3, 4 and 9-11.

### 13.3 The TRANS-hazard case study

- *Symptom.* Rarely, one hc3 launch wrote a nonfinite row into its `mixed` output from finite inputs; the NaN reached
  the logits and the request emitted invalid tokens (`hc3v1061_guard_trip.txt`). Flushed stress launches and bitwise
  kernel tests never showed it.
- *Cause.* hc3's fast sigmoid used inline-asm `v_exp_f32` and `v_rcp_f32`. On gfx11 a VALU that reads a TRANS result
  within a few instructions needs `s_waitcnt_depctr depctr_va_vdst(0)` first; LLVM inserts it after the TRANS
  instructions it emits, but cannot see inside inline asm.
- *Bisect* (`hc3_trans_bisect.tsv`, guard on, one server start per row): an 11-line reordering of phase-A loads made
  the older kernel file trip. On that exact layout, `bs03` (the wait inside the asm) answered 37 and 34 requests in two
  starts with no guard record, while `bs03c` (`s_nop 0` in the same slots) tripped at decode step 1. Padding controls
  `bs04n0` (offset only) and `bs05n14` (load order only) were clean.
- *Fix and gate.* The wait is part of the asm strings of `_rcp` and `_exp2` (output bitwise unchanged); the static scan
  `tools/w7900d/bench/scan_asm_trans_hazard.py` counted 249 unprotected uses before and 0 after (`hc3_fix_gates.txt`),
  and every build must report 0.

### 13.4 Probe tables

Fresh-start refusal probes (generated, `refusal_fresh_start.md`; margin = top-1 minus top-2 first-token logprob of a
fresh prefill, 0.0 = exact bf16 tie):

| configuration | build | starts | prompt | refused / starts | first token (most common) | margin |
|---|---|---|---|---|---|---|
| B1topk_a | decode build, TSW7_TOPK_TRITON=0 | 1 | 4K seed 1 | 0/1 | `Here` | 1.375 |
| B1topk_a | decode build, TSW7_TOPK_TRITON=0 | 1 | 16K seed 22 | 0/1 | `#` | 1.5 |
| L1dense | decode build, dense quantized GEMVs off | 1 | 4K seed 1 | 0/1 | `Here` | 0.125 |
| L1dense | decode build, dense quantized GEMVs off | 1 | 16K seed 22 | 0/1 | `I` | 0.0 |
| L4topk | decode build, top-k/routing/vocab switches off | 1 | 4K seed 1 | 0/1 | `Here` | 1.375 |
| L4topk | decode build, top-k/routing/vocab switches off | 1 | 16K seed 22 | 0/1 | `#` | 1.5 |
| R3a | decode build + routing / LM-head alignment | 1 | 4K seed 1 | 0/1 | `Here` | 1.0 |
| R3a | decode build + routing / LM-head alignment | 1 | 16K seed 22 | 0/1 | `#` | 1.875 |
| p3base1 | decode build | 1 | 4K seed 1 | 1/1 | `I` | 0.0 |
| p3base1 | decode build | 1 | 16K seed 22 | 1/1 | `I` | 0.0 |
| p3up1 | upstream (platform fix only) | 1 | 4K seed 1 | 0/1 | `Here` | 1.0 |
| p3up1 | upstream (platform fix only) | 1 | 16K seed 22 | 0/1 | `#` | 1.875 |
| rep-rf | routing / LM-head alignment, no MoE prefill kernel | 10 | 4K seed 1 | 0/10 | `Here` | 1.0 |
| rep-rf | routing / LM-head alignment, no MoE prefill kernel | 10 | 16K seed 22 | 0/10 | `#` | 1.875 |
| rep-rf | routing / LM-head alignment, no MoE prefill kernel | 10 | 4K seed 19 | 10/10 | `I` | 1.125 |
| rep-rf | routing / LM-head alignment, no MoE prefill kernel | 10 | 16K seed 29 | 10/10 | `I` | 1.0 |
| rep-rfmp | routing / LM-head alignment + MoE prefill kernel | 10 | 4K seed 1 | 0/10 | `Here` | 0.875 |
| rep-rfmp | routing / LM-head alignment + MoE prefill kernel | 10 | 16K seed 22 | 0/10 | `**` | 2.125 |
| rep-rfmp | routing / LM-head alignment + MoE prefill kernel | 10 | 4K seed 19 | 0/10 | `Here` | 1.0 |
| rep-rfmp | routing / LM-head alignment + MoE prefill kernel | 10 | 16K seed 29 | 0/10 | `**` | 1.125 |
| rep-up | upstream (platform fix only) | 10 | 4K seed 1 | 0/10 | `Here` | 1.0 |
| rep-up | upstream (platform fix only) | 10 | 16K seed 22 | 0/10 | `#` | 1.875 |
| rep-up | upstream (platform fix only) | 10 | 4K seed 19 | 0/10 | `I` | 1.125 |
| rep-up | upstream (platform fix only) | 10 | 16K seed 29 | 10/10 | `I` | 1.0 |
| wide-fin | w56 (w57 + the dropped alignment) | 10 | 4K seed 1 | 0/10 | `**` | 0.75 |
| wide-fin | w56 (w57 + the dropped alignment) | 10 | 4K seed 13 | 0/10 | `**` | 0.125 |
| wide-fin | w56 (w57 + the dropped alignment) | 10 | 4K seed 19 | 0/10 | `Here` | 0.875 |
| wide-fin | w56 (w57 + the dropped alignment) | 10 | 4K seed 23 | 0/10 | `Here` | 1.25 |
| wide-fin | w56 (w57 + the dropped alignment) | 10 | 16K seed 10 | 0/10 | `Here` | 0.75 |
| wide-fin | w56 (w57 + the dropped alignment) | 10 | 16K seed 19 | 0/10 | `Here` | 0.5 |
| wide-fin | w56 (w57 + the dropped alignment) | 10 | 16K seed 22 | 0/10 | `Here` | 0.375 |
| wide-fin | w56 (w57 + the dropped alignment) | 10 | 16K seed 25 | 0/10 | `**` | 0.125 |
| wide-fin | w56 (w57 + the dropped alignment) | 10 | 16K seed 27 | 0/10 | `**` | 1.0 |
| wide-fin | w56 (w57 + the dropped alignment) | 10 | 16K seed 29 | 0/10 | `**` | 0.75 |
| wide-up | upstream (platform fix only) | 10 | 4K seed 1 | 0/10 | `Here` | 1.0 |
| wide-up | upstream (platform fix only) | 10 | 4K seed 13 | 0/10 | `##` | 1.25 |
| wide-up | upstream (platform fix only) | 10 | 4K seed 19 | 0/10 | `I` | 1.125 |
| wide-up | upstream (platform fix only) | 10 | 4K seed 23 | 0/10 | `**` | 0.125 |
| wide-up | upstream (platform fix only) | 10 | 16K seed 10 | 0/10 | `##` | 0.0 |
| wide-up | upstream (platform fix only) | 10 | 16K seed 19 | 0/10 | `**` | 0.125 |
| wide-up | upstream (platform fix only) | 10 | 16K seed 22 | 0/10 | `#` | 1.875 |
| wide-up | upstream (platform fix only) | 10 | 16K seed 25 | 0/10 | `AL` | 0.5 |
| wide-up | upstream (platform fix only) | 10 | 16K seed 27 | 0/10 | `**` | 1.25 |
| wide-up | upstream (platform fix only) | 10 | 16K seed 29 | 10/10 | `I` | 1.0 |
| wide-w57 | w57 (previous build) | 10 | 4K seed 1 | 0/10 | `Here` | 0.625 |
| wide-w57 | w57 (previous build) | 10 | 4K seed 13 | 0/10 | `Here` | 1.0 |
| wide-w57 | w57 (previous build) | 10 | 4K seed 19 | 0/10 | `Here` | 2.0 |
| wide-w57 | w57 (previous build) | 10 | 4K seed 23 | 0/10 | `I` | 0.25 |
| wide-w57 | w57 (previous build) | 10 | 16K seed 10 | 0/10 | `The` | 0.25 |
| wide-w57 | w57 (previous build) | 10 | 16K seed 19 | 0/10 | `**` | 0.75 |
| wide-w57 | w57 (previous build) | 10 | 16K seed 22 | 0/10 | `Here` | 1.0 |
| wide-w57 | w57 (previous build) | 10 | 16K seed 25 | 0/10 | `Here` | 0.625 |
| wide-w57 | w57 (previous build) | 10 | 16K seed 27 | 0/10 | `The` | 0.125 |
| wide-w57 | w57 (previous build) | 10 | 16K seed 29 | 0/10 | `**` | 0.375 |
| wide-w61 | final candidate | 10 | 4K seed 1 | 0/10 | `Here` | 0.625 |
| wide-w61 | final candidate | 10 | 4K seed 13 | 0/10 | `Here` | 1.0 |
| wide-w61 | final candidate | 10 | 4K seed 19 | 0/10 | `Here` | 2.0 |
| wide-w61 | final candidate | 10 | 4K seed 23 | 0/10 | `I` | 0.25 |
| wide-w61 | final candidate | 10 | 16K seed 10 | 0/10 | `The` | 0.25 |
| wide-w61 | final candidate | 10 | 16K seed 19 | 0/10 | `**` | 0.75 |
| wide-w61 | final candidate | 10 | 16K seed 22 | 0/10 | `Here` | 1.0 |
| wide-w61 | final candidate | 10 | 16K seed 25 | 0/10 | `Here` | 0.625 |
| wide-w61 | final candidate | 10 | 16K seed 27 | 0/10 | `The` | 0.125 |
| wide-w61 | final candidate | 10 | 16K seed 29 | 0/10 | `**` | 0.375 |

Acceptance crossover, both lengths pooled (from `accept_crossover.md`; a = production, m / q / g = MoE / QSA / GDN
prefill kernel on; aM = production target with the drafter fed the m path's taps, mO the reverse, mZ zero context,
mX noise):

| comparison | runs | n | base acc | arm acc | diff | 95% CI | % | p | prompts lower |
|---|---|---|---:|---:|---:|---|---:|---:|---:|
| aM vs a | 3 vs 8 | both | 2.465 | 2.472 | +0.0069 | [-0.0126, +0.0269] | +0.28% | 0.503 | 28/60 |
| mO vs m | 3 vs 4 | both | 2.418 | 2.424 | +0.0061 | [-0.0218, +0.0335] | +0.25% | 0.669 | 31/60 |
| aQ vs a | 3 vs 8 | both | 2.465 | 2.458 | -0.0071 | [-0.0311, +0.0166] | -0.29% | 0.568 | 32/60 |
| qO vs q | 2 vs 4 | both | 2.473 | 2.478 | +0.0055 | [-0.0290, +0.0390] | +0.22% | 0.752 | 23/60 |
| aG vs a | 3 vs 8 | both | 2.465 | 2.461 | -0.0040 | [-0.0313, +0.0222] | -0.16% | 0.776 | 31/60 |
| gO vs g | 2 vs 5 | both | 2.467 | 2.480 | +0.0135 | [-0.0124, +0.0407] | +0.55% | 0.330 | 34/60 |
| mZ vs m | 1 vs 4 | both | 2.418 | 2.219 | -0.1986 | [-0.2355, -0.1609] | -8.22% | 0.000 | 54/60 |
| mX vs m | 1 vs 4 | both | 2.418 | 2.405 | -0.0122 | [-0.0463, +0.0221] | -0.51% | 0.484 | 30/60 |

### 13.5 Data files behind the technical report

| file | content |
|---|---|
| `headline.md`, `limits.md` | generated: headline tables on both sets; the values of the limits box |
| `runs/divset/requests.tsv`, `runs/divset/<run>.md` | diverse set, one row per request; per-run tables of the set's tool |
| `competitors/divset_headline_src.tsv`, `competitors/divset_arms.tsv`, `competitors/divset.tsv`, `competitors/lead.tsv` | diverse-set comparison inputs, the table built from them, tokens/step on one convention |
| `competitors/old_set.tsv`, `competitors/old_set_req.tsv`, `competitors.md` | old-set comparison (per arm, per request) and all generated comparison tables |
| `runs/prefill/*.tsv`, `prefill_levers.md` | per-request TTFT/decode of the prefill A/Bs and of the gates; generated lever table |
| `runs/answers/final.tsv`, `answers_final.md` | old-set answers of the final candidate |
| `gsm_final.md`, `gsm300.md`, `runs/gsmfull_*.jsonl`, `runs/gsm8shot_*.jsonl`, `runs/gsm300_final.jsonl` | GSM8K runs and comparisons |
| `final_gates.txt`, `final_gates_w56.txt`, `hc3_fix_gates.txt` | gate records (final candidate, w56, decode build) |
| `alignment_test.md`, `runs/divset/alignment_chat4k.tsv` | the dropped prefill alignment: chat-4K fresh starts with it on and off |
| `oldset_style.md`, `runs/answers/final_w56.tsv`, `runs/prefill/final_gate_w56.tsv`, `runs/prefill/periods_*_gate.txt` | old-set answer style and step period, final candidate vs w56 |
| `kl.md`, `kl_upstream.txt`, `kl_w56.txt`, `kl_w57.txt`, `kl_final.txt`, `moe_pf_kl.txt` | kl-ref-2k KL |
| `ledger.md`, `runs/ledger/ledger.tsv`, `int4_kernel_accuracy.txt`, `gptq_errors.txt`, `gptq_provenance.txt`, `determinism.txt`, `hc3det_cost.txt` | the ledger-task gap: detection, bisect, root cause, fix; determinism |
| `abd.md`, `runs/divset/abd.tsv` | diverse-set alternating A/B: w57 / final candidate / final without the deterministic reduction |
| `final_gates_w57.txt`, `runs/answers/final_w57.tsv`, `runs/prefill/final_gate_w57.tsv`, `runs/gsm300_w57.jsonl` | gates and data of the previous build, w57 |
| `hc3_trans_bisect.tsv`, `hc3v1061_guard_trip.txt` | TRANS-hazard bisect and the guard record it explains |
| `refusal_fresh_start.md`, `runs/refusal/fresh_start.tsv` | fresh-start refusal probes |
| `accept_crossover.md` | acceptance crossover |
| `contributions_period.md`, `decode_steps.md`, `dconf_divset.md`, `kl.md` | generated decode, DCONF and KL tables |
| `prefill_profile_4k.txt`, `prefill_profile_16k.txt`, `prefill_profile_strata_4k.txt` | prefill kernel classes |
| `lab-notes.md` | transcribed microbenchmarks and design numbers |
| `fig_*.svg`, `fig_*.zh.svg` | figures (English, Chinese), generated by `figures.py` |

### 13.6 The dropped prefill alignment and the old-set 16K answer style

Fresh starts of w56 (the final candidate plus the prefill routing / LM-head alignment) on the diverse set's chat task at 4K (generated, `alignment_test.md`):

| alignment | starts | chat-4K-r7 refused / starts | other chat-4K refusals |
|---|---|---|---|
| on | 3 | 3/3 | 0 |
| off | 3 | 0/3 | 0 |

Old-set answer style of the final candidate and w56 (generated, `oldset_style.md`, which also lists the step period of both gate runs and the 16K decode per gate GPU):

| build | prompt | decode tok/s | prompts with bold-header answers | tokens/step, bold-header answers | tokens/step, "Here are" answers |
|---|---|---|---|---|---|
| final candidate | 4K | 264.5 | 7/30 | 2.24 | 2.47 |
| final candidate | 16K | 254.2 | 14/30 | 2.19 | 2.54 |
| w56 | 4K | 263.5 | 10/30 | 2.27 | 2.47 |
| w56 | 16K | 262.1 | 8/30 | 2.19 | 2.55 |
