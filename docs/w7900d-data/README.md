# Measurement data for `docs/w7900d-optimization-report.md`

Every end-to-end number in the report is computed from these files. `tools/w7900d/report/regen.sh` rebuilds the
derived tables: `summary.md` (per-arm means, pooled final set, retrieval check), `levers.md` (per-lever A/B deltas),
`kernel_breakdown.md` (per-step kernel time before/after), `other_engines.md` and `multi_prompt.md` (per-arm
acceptance over many prompts, from `runs/multi_prompt/*.tsv`, collected with `tools/w7900d/report/collect_mp.py`). Collect a new experiment with
`tools/w7900d/report/collect.py <dir> runs/<name>.tsv`.

## Method

- One server per run. Each run serves the English prompts at 4096 and 16384 tokens twice
  (`tools/w7900d/bench/client_sweep.py --reps 2`, greedy, 256 output tokens). It records the client-side decode
  tok/s per request (`dec4k`, `dec16k`) and the per-run median (`med4k`, `med16k`).
- `replay_first_ms` is the first `TSW7_STEP` line of the server log. It is the mean GPU time of one decode-graph
  replay over the first 100 decode steps of the run. Those steps fall on the client's warm-up requests
  (short prompts) and the start of the first prompt, so `replay_first_ms` is the step time of the configuration at
  short context, and it is the same window in every run.
- A/B ("ABBA"): each of 3 GPUs runs off, on, on, off (or a rotated order of 3-4 arms), so every arm runs on every GPU.
  The table means are over those runs.
- These experiments ran with `TSW7_DCONF_STATS=1` (acceptance statistics), which adds a few small torch kernels per
  step, so their absolute numbers are slightly lower than those of the later files: w4v, w4v_allm, w4v_10k, moe_qi,
  tapcopy, dconf_sweep1-3, hc_tm_vs_dvocab, hc_tm+dvocab+tapcopy, dvocab_remap40k. Compare arms within a file.

## Experiments (`runs/*.tsv`)

| file | arms | what changes |
|---|---|---|
| w4v | off / on | TSW7_W4V (VOPD W4 GEMV for M=8 verify shapes) |
| w4v_allm | off / on | on = also route M<8 (draft) shapes to W4V |
| w4v_10k | off / on | on = also route 10240x2048 / 2048x10240 |
| moe_qi | off / on | **on = TSW7_MOE_QI=0** (non-QI gate_up + separate quant); off = production QI=1 |
| tapcopy | off / on | TSW7_TAPCOPY |
| dconf_sweep1 | 0.2 / 0.3 / 0.4 | TSW7_DCONF threshold, before the HC/draft-vocab changes |
| hc_tm_vs_dvocab | base / dv / hc | TSW7_DVOCAB=131072 (first version: unsorted candidates) vs TSW7_HC3_TM, separately |
| hc_tm+dvocab+tapcopy | off / on | on = HC3_TM + DVOCAB=131072 (sorted merge) + TAPCOPY |
| dvocab_remap40k | off / on | on = 40192-id frequency-ranked draft vocabulary (rejected) |
| dconf_sweep2 / 3 / 4_partial | thresholds | DCONF re-tunes after the HC/draft-vocab changes (sweep 4 stopped at 10/12 runs) |
| production_nostats | a / b | best flag set without DCONF_STATS (2 runs per GPU) |
| dconf_fused | off / on | TSW7_DCONF_FUSED (on is the default) |
| qsa_gate | off / on | TSW7_QSA_GATE |
| final1 | a / b / c | best set incl. QSA_GATE, 3 runs per GPU |
| moe_cfg | off / on | TSW7_QI_CFG=16:8:8 + TSW7_DN_CFG=8:8:4 |
| conv_fuse | off / on | TSW7_CONV_FUSE |
| final2 | a / b / c | final best set incl. CONV_FUSE, 3 runs per GPU |
| hc3_gs2 | off / on | TSW7_HC3_GS=2 (rejected; its off arm is the final best set) |
| fresh_vs_measured | fresh / meas | final set from a fresh checkout of this branch vs the tree the other experiments ran on |
| hc3_gs4 | off / on | round 2: TSW7_HC3_GS=4 (arrive-only barrier) |
| hc3_ckrb_dnswap | a / b / c | a = GS=4, b = + TSW7_HC3_CKRB=512:16, c = b + TSW7_MOE_DN_SWAP=0 (rejected) |
| eager_trim | a / b | b = + TSW7_PLE_FILL + TSW7_GDN_COMMIT_SPLIT1 (between-replay gap recorded from here on) |
| drafter_fuse | a / b | b = + TSW7_SCORE2 + TSW7_WALK_FUSE |
| moe_livefirst | a / b | b = + TSW7_MOE_LIVEFIRST (rejected) |
| glue_fuse | a / b | b = + TSW7_PUBLISH_FUSE + TSW7_REPEAT_FUSE |
| final_round2 | f | round-2 final flag set, 8 runs per GPU |
| dconv_fuse | a / b | round 3: b = + TSW7_DCONV_FUSE (no change) |
| draft_overlap | a / b / c | b = + TSW7_DCONV_FUSE + TSW7_GLUE2, c = b + TSW7_HIP_OVERLAP + TSW7_DFLASH_OVERLAP (step period recorded from here on) |
| ablation | base / no* | leave-one-out at the round-2 final set: each arm switches one technique group off (see `contributions.md`) |
| baselines | stock / nospec | stock = every TSW7 switch off (upstream path plus the gfx1100 platform fix); nospec = final kernels without speculative decoding |
| nop_nodes | a / b | round 4: b = + TSW7_NOP_NODES=60 (60 empty kernels per step, node-cost probe); tokens/step (`tpc4k`, `tpc16k`) recorded from here on |
| tap_hc3 | a / b | b = + TSW7_TAP_HC3 |
| smallfuse | a / b | b = + TSW7_DCONV_FUSE + TSW7_GLUE2 + TSW7_TAP_HC3 |
| qsacfg | a / b | base a = round-2 set + DCONV_FUSE + GLUE2 + TAP_HC3; b = a + TSW7_QSA_BN=16 TSW7_QSA_NW=2 TSW7_QSA_AS=64:4 |
| qsasplit | a / b / c | same a; b = a + QSA_BN=16 QSA_NW=2; c = a + QSA_AS=64:4 |
| rfour | a / b | a = round-2 set; b = + DCONV_FUSE GLUE2 TAP_HC3 QSA_AS=64:4 TSW7_RMSG_BR=1 TSW7_SEL3_SLOTS=1 |
| bisect | a / b / c | a = round-2 set + DCONV_FUSE GLUE2 TAP_HC3 QSA_AS=64:4; b = a + SEL3_SLOTS; c = a + RMSG_BR=1 |
| rfive | a / b | a = round-2 set; b = round-4 set with QSA_AS=64:4 (+ DCONV_FUSE GLUE2 TAP_HC3 QSA_AS=64:4 SEL3_SLOTS) |
| finalfour | f | round-4 set with QSA_AS=64:4, 4 runs per GPU (pooled with rfive b as `round4_as`) |
| asii | a / b | a = round-4 set with QSA_AS=64:4; b = same with TSW7_QSA_AS2=192 instead (round-4 final set) |
| finalfive | f | round-4 final set, 4 runs per GPU (pooled with asii b as `round4_final`) |
| gdnchain | a / b | a = round-4 final set + W4V_SWIGLU; b = + TSW7_GDN_CHAIN=1 (gated RMSNorm inside the out_proj GEMV) |
| dnorm | a / b | a = round-4 final set + W4V_SWIGLU + GDN_CHAIN; b = + TSW7_DRAFT_NORM_GEMV=1 (drafter norm inside the next w8a8f GEMV) |
| hcroute | a / b | a = round-4 set incl. GDN_CHAIN (DRAFT_NORM_GEMV off in both arms); b = + TSW7_HC3_ROUTE=1 (router inside hc3) |
| swig | a / b | a = round-4 final set; b = + TSW7_W4V_SWIGLU=1 (drafter gate_up GEMV with the SwiGLU epilogue) |

## Other files

- `runs/multi_prompt/*.tsv`: `tools/w7900d/bench/multi_prompt.py` runs (100 GSM8K questions one at a time, streaming,
  greedy; one row per server): `mprompt` (a = round-2 set, b = rfour batch), `mpflag` (one round-4 switch per arm),
  `mpfinal` (a = round-2 set, b = round-4 set with QSA_AS=64:4), `mpasii` (a = that set, b = with QSA_AS2=192, the
  round-4 final set; 6 servers per arm). Tokens per chunk = accepted tokens per decode step.
- `bench_round4.txt`: round-4 microbenchmark outputs; `gsm_round4.txt`: round-4 GSM8K runs.
- `runs/answers/wide.tsv`: the wide prompt set (10 frozen prompts per length, each sent once per server, 3 servers per
  configuration: u = upstream path, r = round-2 final set, f = round-4 final set, t = f with TSW7_TOPK_TRITON off);
  one row per request from `tools/w7900d/bench/collect_answers.py` (decode, tokens per step, refusal, retrieval, hash
  of the first 64 tokens, first characters). `answers_wide.md` is its table; `frozen_prompts_wide.txt` lists the
  prompt files and hashes.
- `runs/answers/wide30.tsv`: the same with 30 prompts per length (seeds 0-29; f = round-4 final set on 3 servers,
  u = upstream path on 1); table `answers_wide30.md`.
- `hc3_codewarm_arms.txt`: the independent top-down reduction of the hc3 corruption (arms with their raw stress
  summaries; code warm-up identified as the trigger).
- `kernel_stress.txt`: `tools/w7900d/bench/kernel_flush_stress.py`, 1M flushed launches per custom kernel.
- `runs/cfg3.tsv`: step period of the final-config candidates (a = WGP mode + CODEWARM off, b = CU mode + CODEWARM off,
  c = CU mode + CODEWARM on; 3 servers, a b c c b a).
- `oov_hc3route.txt`: the invalid-token investigation (30-prompt bisect and gate runs, TSW7_GUARD reports,
  `tools/w7900d/bench/hc3_route_stress.py` results per kernel variant, graph-timed hc3 + router); the variants are in
  `hc3_route_variants.patch` (debug knobs on the hc3 kernel, not part of the branch code).
- `runs/answers/wide30b.tsv`: `wide30.tsv` plus g = the round-4 final set with W4V_SWIGLU and GDN_CHAIN (3 servers, 30
  prompts per length, WGP-mode hc3); table `answers_wide30b.md`.
- `runs/answers/hard30.tsv`: `wide30b.tsv` plus h = the round-4 final set on the hardened build (every hc3 launch in CU
  mode, 3 servers, 30 prompts per length), r = the same plus HC3_ROUTE, n = plus HC3_ROUTE and DRAFT_NORM_GEMV; table
  `answers_hard30.md`.
- `runs/hcroute_cu.tsv`: a = hardened build, b = + TSW7_HC3_ROUTE=1 (router CTAs idle during phase B), 8 vs 8.
- `runs/dnorm_cu.tsv`: a = hardened build + HC3_ROUTE, d = + TSW7_DRAFT_NORM_GEMV=1, 20 vs 20 on 4 GPUs.
- `runs/w4v_epi.tsv`: a = previous build, b = + w4v layout 1 for N=2048 and the single-pass epilogue (8 vs 8);
  `runs/hc3v1061.tsv`: a = that build, b = + hc3 V=1061 (8 vs 8). `runs/gsmfull_w33.jsonl` / `gsmfull_w38.jsonl`:
  per-problem full GSM8K results (`tools/w7900d/bench/gsm_full.py`, one request at a time) of the base and the final
  build. In `runs/answers/hard30.tsv`, k = the withdrawn V=1061 build, x = the pre-V=1061 hc3 + TRANS-use wait build (`runs/gsmfull_w48f*.jsonl`), y = the current headline build (hc3 V=1061 + wait; `runs/gsmfull_w50f*.jsonl`); `moe_pf_e2e.tsv` / `moe_pf_e2e_summary.txt` / `moe_pf_kl.txt`: TSW7_MOE_PF per-request timing, paired summary (tools/w7900d/bench/e2e_stats.py) and KL; `runs/gsmfull_w54*.jsonl`, `runs/gsm8shot_*.jsonl`: its GSM8K runs; `runs/moe_grid.tsv` (+ per-request TTFT in `moe_grid_ttft.tsv`): MoE prefill grid A/B; `runs/gsmfull_w53f*.jsonl`: its GSM8K runs; `runs/qsa_lat.tsv`, `runs/qsa_lat_b.tsv`: QSA_LAT A/B (GPU 2; GPUs 0/1); `runs/gsmfull_w51*.jsonl`, `gsmfull_w50f4.jsonl`: its GSM8K runs and the base's 4th; `runs/answers/upstream_base.tsv`: upstream code with only the platform fix (table `answers_upstream_base.md`).
- `runs/gdn_conv_epi.tsv`: a = that build, b = + the GDN in_proj conv epilogue in one LDS window (8 vs 8);
  `gdn_conv_epi_check.txt`: its isolated bitwise check and timing. `runs/gsmfull_w40r0..2.jsonl`: three full GSM8K runs
  of that build (3 GPUs); `gsm_w40f1_event.txt`: the degenerate request of the first (aborted) run;
  `runs/r547/{w40,w38}_gpu{0,1,2}.jsonl`: GSM8K problem 547 replayed 20 times per GPU with the guard on
  (`tools/w7900d/bench/gsm_rep.py`), new and previous build.
- `runs/tripwire.tsv`: a = that build, b = + TSW7_TRIPWIRE=1 (8 vs 8, overhead check); `tripwire_check.txt`: the
  trigger smoke with lowered thresholds.
- `runs/hc3_rt_nocw.tsv`: a = that build, b = hc3 router form without the code warm-up prologue (rejected).
  `runs/w4v_pipe.tsv`: a = that build, b = w4v pipelined K loop (rejected; `w4v_pipe_trip.txt`).
  `hc3v1061_guard_trip.txt`: the guard and tripwire records of the hc3 V=1061 soak failure.
- `runs/answers/agentdf.tsv`: 30-prompt set, a = round-4 final set (official DFlash2 drafter), g = the same with the
  community agent drafter (dari-ai Qwen4-35B-A3B-DFlash2-Agent, revision 57c0159f, model.safetensors sha256
  252dd8e6...), 3 servers each; u = the upstream rows of `wide30.tsv`. No gain on this set; not adopted.
- `runs/answers/dconf_wide.tsv`: acceptance check of the confidence cut on the 10-prompt set (arms: o = DCONF off,
  k/p/q/s/v/w = 0.10/0.15/0.20/0.30/0.35/0.40, b = 0.25 from `wide.tsv`/`wide30.tsv`, u = upstream). Recorded for the
  acceptance-gap analysis only; the threshold stays at 0.25.
- `gsm_<config>.txt`: GSM8K (first 300 test problems, greedy, thinking off) of one configuration: `w4v`, `w4v_10k`,
  `hc_tm+dvocab+tapcopy` (the on arm of that experiment), `final1`, `final2` (the final set), `round2_drafterfuse`
  (round 2 before the publish/repeat fusions), `round2_final` (the round-2 final set).
- Retrieval: every benchmark request checks that the answer lists all three reference numbers planted
  in the prompt (`ret=` in
  `client_sweep.py`); the per-run results are the `retrieval` column of `runs/*.tsv`.
- `kernel_profile_before.txt` / `kernel_profile_after.txt`: torch-profiler kernel totals over the decode window
  (about 30 steps, 4K prompt) before the step-time work described in the report (W4V already on) and with the final set. The profiler adds
  per-kernel overhead, so busy time per step reads ~8% above the replay time.
- `stage_profile_ts.txt`: in-graph timestamp profile (TSW7_TS; each interval includes ~2.85 us of marker overhead).
- `other_engines_same_card.tsv`: Strata (commit b972053c4) and Crimson on the same W7900D with the same frozen
  prompts (server-side `predicted_per_second`).
- `carnelian_same_card.txt`: Carnelian (a Strata fork for gfx1100) built and run on the same card and prompts.
- `kernel_profile_round4.txt`: decode-window kernel totals of the current build (CU-mode hc3, HC3_ROUTE, DRAFT_NORM_GEMV;
  torch profiler, 6 steps). `w4v_roofline_round4.txt`: per-shape w4v time vs byte floor (Q + scale bytes at 860 GB/s),
  made by `tools/w7900d/report/w4v_roofline.py` from that trace and a capture log of the w4v shapes.
- `kernel_profile_upstream.txt` / `kernel_profile_round2.txt`: decode-window kernel totals (torch profiler, 20 steps)
  of the upstream path and of the round-2 final set, made by `tools/w7900d/report/trace_profile.py`.
- `contributions.md`, `comparison.md`, `profiles.md`, `fig_step_breakdown.png`, `fig_decode_step.png`: generated by
  `regen.sh` (`tech_tables.py`, `figures.py`) for the technical report.
- `fresh_clone_check.txt`: a run of the final set from a fresh checkout of this branch (unmodified wheel files patched
  by `tools/w7900d/patches`, `aqlpatch/build.sh`, fresh Triton cache), plus a same-day GSM of the measured tree.
- `lab-notes.md`: transcribed microbenchmark results behind the "dropped" levers and the ceiling estimates.
