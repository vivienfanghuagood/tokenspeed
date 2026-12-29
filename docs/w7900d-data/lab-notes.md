# Lab notes, transcribed from benchmark stdout at the time of each run

Microbenchmark-only numbers in the report come from these entries; scripts named wq8/*.py are the bench scripts that produced them (not part of this branch). End-to-end numbers come from runs/*.tsv instead.

## W4 at M=8 is dot4-bound; token-count path; VOPD prototype
- Throughput microbench (wq8/valu_rate.py, gfx1100, relative): fma/add/dot2_f16 1x, v_dot4_i32_iu8 ~1.85x the cost
  (half rate: int8 dot4 = fp16 dot2 = ~2 MAC/lane/clk), v_dot8_iu4 quarter rate, WMMA f16/bf16/iu8 16x16x16 ~30x
  (=128 MAC/clk/SIMD, so 2x dot4 only at M=16; equal at M=8), WMMA iu4 2x that. VOPD v_dual_dot2acc_f32_bf16/f16:
  ~1.6x dot2 rate with VGPR srcs, ~2x when both halves read the SAME SGPR src0 (two different SGPRs: no gain).
  => fp16-dequant + WMMA rewrite is dead at M=8.
- Dense W4A8 at M=8 is VALU-bound on the dot4s (hot-cache 26.1 us ~= cold 28.0 for 12352x2048; loads-only 22.0;
  no-dot 14; halving LDS reads / chained dot4 / no scale epilogue each <=1 us).
- TSW7_W4_TM=1 (w4a8_decode.py): with the TSW7_DCONF token mask, an M=8 request
  block whose kept-token count is <= 4 runs a 4-row path (rows 4-7 written as zeros). Kept rows bitwise identical.
  Bench t<=4 vs t=8: 12352x2048 28.0 -> 25.2, 2048x4096 16.7 -> 13.7, LM head 462 -> 449; t>4 +0.1-0.3 us.
  E2E ABBA x3 GPUs 4K: off 11.12-11.19 -> on 10.90-10.99 ms/step; GSM 289/300. Adopted (flags_best).

## w4v: VOPD bf16-activation W4 GEMV
- Q4_1 weights x bf16 activations: lane = row, 2 rows/lane (A/B) so both VOPD halves share one SGPR activation
  (v_dual_dot2acc_f32_bf16, full dual rate only with a shared SGPR src0); activations s_load'ed into SGPRs in the asm;
  dequant bf16(128+q) with one v_and_or per pair; m-term via per-lane activation partial sums + DPP/permlanex16.
- Repacked at load (prepare(): repack + step-major relayout for split<=4); extra copy only for routed shapes.
- Token-count path: top-level branch on sum(tokmask) <= 4 runs a 4-token asm (in-loop branch cost +1.5 us at t=8).
- Same-process bench vs w4a8f (M=8, prodT8/prodT4 -> w4vT8/w4vT4): 12352x2048 28.7/25.3 -> 24.8/24.6; 9216 22.5/20.8
  -> 18.6/18.7; 2048x4096 16.7/13.8 -> 13.6/12.9; 2048x6144 20.1/18.5 -> 18.0/15.8; head 478.6/444.6 -> 436.7/434.1.
  Loses on N<=4096 at K=2048 (only N/64 CTAs; 2048x2048 9.1 vs 8.3T4) -> those stay on w4a8f.
  M=7 (draft): head 505 -> 431, 12288x2048 30.2 -> 23.4. Rel err 2-3e-3 (w4a8 5-6e-3: no int8 activation quant).
- E2E ABBA x3 GPUs (M=8 only): 4K 10.94-11.04 -> 10.82-10.92 ms/step (-0.11). TSW7_W4V_ALLM=1 (M<8) ABBA pending.
- TSW7_W4V_ALLM=1 (route M<8 too) ABBA x3: 4K off 10.84-10.91 vs on 10.82-10.92 -> no gain (draft head/drafter GEMMs
  apparently do not reach this dispatch at M=7); M=8 only. TSW7_W4V=1 added to flags_best.
- GSM with TSW7_W4V=1: 289/300 (= before). 10240x2048 (s4 L1, 24.1 -> 20.9) and 2048x10240 (s16, was W8 path 42.7 -> 24.5),
  1 call/step each: ABBA 4K mean 10.87 -> 10.85 (noise-level, as expected ~20 us); GSM 288/300. Kept (TSW7_W4V_10K default 1).
- GEMM census per verify step (M=8): 2048x4096 x40, 12352x2048 x30, 9216/640/512x2048 x10, 2048x2048/2048x6144/2560x2048/
  12288x2048 x5 (drafter gate_up/down = 12288x2048 / 2048x6144), 10240x2048, 2048x10240, head x1 each; head also M=7 (draft).
- TS profile after w4v (16K, us/call minus 2.85 mark): MoE experts 70 x40 (2.8 ms), HC ~27 x80 (2.1 ms), GDN core 30.7 x30,
  GDN in_proj 26.3 x30 (was 31-34), out_proj 17.7 x30, QSA attn 60 x10, indexer 41 x10, router+pre-experts 11.2 x40,
  layer< -> D.begin (head+sampling) 605, drafter ~140/layer x5.

## MoE vs read floor
- POOL=48 (24.5 distinct, 41 MB unique): quant 6.5 + gu2s(QI) 50.3 + down2s 29.8 (prod 82) vs plain read of the
  unique bytes 54 us. KEEP=8 (36 distinct): 127 vs 77. Config sweeps (rows/wr/warps both kernels) flat; expert-stride
  padding (channel camping) no effect; VALU ablation only -2 us at 24.5 distinct (-12 at 8 distinct).
- gu2s at 8 distinct (13 MB unique) still 40 us; per-CTA timeline: ~200 CTAs resident, 10 us/CTA for 64 KB, requested
  bytes ~820 GB/s incl. duplicate routes and the shared expert per token -> request-throughput bound.
- Dedup (wq8/moe_gud.py: leader route per expert loops its tokens, bitwise identical): QI version 79 (spills when all
  4 tiles are hoisted: 160-185), non-QI 66-67 vs gu2s 55-65 -> serial token work loses even at 8 distinct. Dropped.
- MOE_QI=0 (non-QI + separate quant, faster in moe_roof at POOL=48) ABBA x3: 4K 10.78-10.91 (QI=1) vs 11.00-11.09 (QI=0) -> keep QI=1.
- Bench trap (gdn_bench.timeit): the FIRST variant timed in a process runs slow (head 491 vs 435 for identical code,
  w4v_d.py MOD=w4v_decode_d2). Put a throwaway variant first or alternate twice. w4v depth-4 prefetch: no gain (reverted).
- Dedup follow-up: double-buffered tiles 82-85; same kernel structure WITHOUT dedup 80.6 vs gu2s 65.6 -> dedup buys
  nothing (duplicate expert reads are already L2 hits); the earlier "duplicate-request bound" reading was wrong and
  the ~1 ms MoE estimate does not hold. MoE line paused.
- TSW7_TAPCOPY=1 (tap written straight into the DFlash tap block, no clone): ABBA x3 4K 10.822 -> 10.817 (noise, expected ~35 us), greedy same. Left off; batch with other small bitwise changes.
- In-situ (prof-qi0 vs prof-w4v): QI=0 gu2s 49.3 + quantize_a8 3.5 + down2s 32.1 vs QI=1 gu2s 51.0 + down2s 31.4 ->
  QI=0 +2.5 us/layer, matches the ABBA. Cold bench (moe_roof) mis-ranks MoE variants vs in-situ; gather-read floor of
  the routed experts (w13+w2, 16 KB/256-thread CTAs) = 50 us at KEEP=4 POOL=48 (contiguous 54), CTA chunk 64 KB = 68.
  Next MoE step needs a bench driven by recorded real routing.

## HC rewrite: data for the rewrite decision
- In situ 25.5 us/call x 78 = 2.0 ms/step (prof-w4v). Bench 23.3 = phase A (combine + split-K 264x8192 W8A8 proj,
  incl. launch) ~12.8 + grid sync/tail 4.9 + phase B (256->8192 up W8A8 + mix) ~10.5. Strata ~22.5 us/call.
- Floors: weights 2.1 + 2.0 MB = 5.7 us at 760 GB/s; P (256/token) must be complete before any up-GEMM column ->
  one global dependency is inherent (kernel boundary 3.4 us or grid barrier ~2-5 us); each phase has >= 1 exposed
  DRAM round trip (~2-3 us). Realistic floor ~12-14 us/call -> theoretical 0.8-0.9 ms/step, realistic 0.3-0.5.
- Already tried: up-weight prefetch before the barrier (in), GS=2 barrier (-0.5 us bench, E2E worse), PRE LDS preload,
  hc_fused/hc_mix split-K, device row count (deadlocked: zero occupancy slack), every load ablation 1.4-2.3 us.
- A rewrite must remove serial latency, not bytes: e.g. phase A as 96 persistent CTAs with all PQ loads in flight +
  wave-level reduce, phase B CTAs spinning on a per-token ready counter instead of a full grid barrier.
- DCONF re-sweep after W4_TM/W4V (3 GPUs x 4 runs, mean decode tok/s 4K/16K): P=0.2 214/210, 0.3 233/219, 0.4 223/206 -> keep 0.3.

## Toward 250 tok/s
- Per-node dispatch: profiled step 672 kernels, 2.56 ms of <30 us gaps (3.8 us/boundary under the profiler; CP packet
  floor 2.3 us). Fusion / fewer nodes is a lever across every category. gfx950 monokernel (7.9K lines, wave64 MFMA/FP4)
  is not portable as-is.
- TSW7_DVOCAB=N (dflash2 draft candidates from the first N vocab rows of the shared head; lossless): the head runs
  through candidate_topk (VocabParallelTopK) and the processor's logit_scale is 1.0 -> first two versions never ran.
  English prompts 0% ids >= 96K, Chinese 47% >= 96K / 3% >= 128K / 0 >= 160K -> N=131072. Active now (rows=7, W4).
- TSW7_HC3_TM=1: hc3 reads the kept count with scalar loads (238 VGPRs; vector load = 245 -> guard falls back),
  T := kept for both phases. Bench 23.1 -> 22.7 (8 kept) / 20.3 (3 kept), kept rows bitwise. Uninitialised masked
  rows broke decode (NaN x 0 in GDN WMMA tiles -> token 248319): now persistent zero-initialised per-mixer outputs.
- TSW7_SCORE (fused DFlash2 selector _score_edges, 23 -> 8 us bench, 1e-3 diff) collapses acceptance in situ (raw acc
  1.02) -> reverted, not debugged.
- --kv-cache-dtype fp8_e4m3 runs on gfx1100 but QSA attention 53.5 -> 108.7 us (software fp8 convert). Needs an
  in-kernel bit-twiddle e4m3->bf16 to pay off.
- TSW7_GDN_NORM (gated RMSNorm fused into the Gluon GDN verify via SS atomics + last-arriver per head): correct (1 ulp from SS order) but 17.3 vs 16.1 us for verify + separate norm kernel -> dropped.
- ABBA x3 base vs TSW7_HC3_TM=1 + TSW7_DVOCAB=131072 (sorted merge) + TSW7_TAPCOPY=1: 4K 10.867 -> 10.360 ms/step,
  tok/step 2.509 -> 2.485 (noise), 16K decode 209.7 -> 218.2. Adopted into flags_best. (Unsorted candidates had cost
  4.5% tok/step: the walk/DCONF depend on sorted lanes.)
- Draft vocab remap(40192 ids = first 32768 + top-16384 by frequency over english/code
  prompts, gsm8k, repo python, Chinese md): held-out coverage code 99.1%, zh 99.1% (prefix-131072: zh 95.7%).
- GSM with HC3_TM + DVOCAB=131072 + TAPCOPY: 290/300.
- MALL prefetch re-check (wq8/mallpf.py: flush, rd_kernel over the next GEMM's packed weights, then w4v): 12352x2048
  29.2 -> 29.4, 2048x4096 19.1 -> 19.0, 9216 23.2 -> 23.2 (with or without dlc on w4v) -> no effect; dropped for good.
- TS (4K, current flags): experts 59.1 x40, HC ~1.9 ms, GDN core 30 x30, in_proj 26.4 x30, out_proj 17.5 x30,
  router 11.4 x40, QSA attn 51 x10, indexer 32 x10, T:layer< -> D.begin 597 (head + verify glue).
- Draft-vocab remap (40192 ids): ms 10.358 -> 10.195 but tok/step 2.479 -> 2.332 (-6%) -> rejected; keep prefix 131072.
- DCONF retune after HC3_TM/DVOCAB (4 runs each, 4K/16K decode): 0.25 241.7/220.9, 0.3 237.1/215.7, 0.35 237.5/212.5 -> 0.25 adopted.
- DCONF 0.15/0.2/0.25 (4 runs each): 4K 236.0/241.0/247.1, 16K 215.6/218.3/217.2 -> keep 0.25.
- w4v out_proj K-split partial sums (no atomics): 2048x4096 s16k1 13.9 -> s8k4 12.8 us only -> not pursued (latency-bound, not CU-bound).
- Production flags (no DCONF_STATS), 3 GPUs x 2: 4K decode mean 249.5 (246.9 250.0 246.1 239.9 268.4 245.9), 16K 218.9, replay 10.28 ms.
- TSW7_DCONF_FUSED (default 1; write_conf/prepare/clamp as 3 Triton kernels): ABBA x3 4K 10.298 -> 10.172 ms, 16K 218.8 -> 226.2 tok/s (4K decode noise 228-264). Adopted.
- TSW7_QSA_GATE=1 (output gate in the QSA merge, bitwise): ABBA x3 ms 10.145 -> 10.137; 4K 247.0 -> 250.5, 16K 220.6 -> 225.5 (noise). Adopted.
- FINAL flags (HC3_TM, DVOCAB 131072, TAPCOPY, QSA_GATE, DCONF 0.25 fused), 3 GPUs x 3 runs: 4K mean 247.0 (225-277), 16K 225.6, replay 10.13 ms; GSM 290/300.
- hc3 phase-B chunk split onto idle CTAs: 243 VGPRs -> guard off; kept 5-8 vs 3 costs only ~2 us -> dropped.
- Draft head M=7 131072 rows: w4a8f 230-232 = w4v 232 us -> no change.
- MoE config re-sweep with recorded real routing (moe_roof REAL): gu2s QI 16:8:8 34.5-35.5 vs 8:4:4 36.1; down2s
  8:8:4 (TG 8) 21.9 vs 8:16:4 23.2 -> TSW7_DN_CFG knob added (mxfp4_decode_sh launcher); E2E ABBA pending.
- Draft sampler already treats top_k=1 as greedy (draft.py) -> no acceptance lever there.
- MoE cfg ABBA x3: ms 10.137 -> 10.113, 16K 221.9 -> 234.1, 4K 251.5 -> 246.1 (4K noise). Adopted (QI_CFG 16:8:8, DN_CFG 8:8:4).
- TSW7_CONV_FUSE=1: GDN verify retained conv (width 4 + SiLU, ring/seed semantics of retained_conv1d_update) in the
  in_proj w4v epilogue (reduced sums re-read from LDS; raw rows -> slot ring; q/k/v channels overwritten in place);
  backend tsw7_conv_ctx() hands the ring/state tensors to the layer before in_proj; _verify_conv_from_ring returns
  the in-place rows. Unit test vs retained_conv1d_update: bitwise (outputs + ring) for seed/ring heads and partial
  windows. Bench in_proj 22.4 -> 23.3 fused vs 26.7 GEMM + conv kernel. E2E ABBA pending.
- TSW7_CONV_FUSE ABBA x3: 4K 10.097 -> 10.012 ms; decode 4K 245.7 -> 247.0, 16K 227.1 -> 227.7 (noise). Adopted.
- FINAL2 (+CONV_FUSE), 3x3 runs: replay 10.00 ms, 4K mean 247.6 (208-278), 16K 225.9; GSM 289/300. 4K per-run spread is chaotic (fp-atomic nondeterminism -> different draft trajectories).
- HC3_GS=2 re-test: ms 9.987 -> 10.085 (worse); not adopted. Baseline arm 4K 255.4 / 16K 230.0 (n=6).
- DCONF 0.22/0.25/0.28 (3 runs each, interrupted at 9/12): 4K 249.8/247.4/249.2, 16K 227.9/231.0/226.4 -> keep 0.25. Pooled final-config 4K mean 249.6 (n=24).

## Ceiling study
- Step memory roofline: ~3.2 GB of weights/state per step / ~850 GB/s = ~3.7-4.0 ms vs 10.0 ms measured.
  Per item (achieved vs roofline): MoE layer ~75 vs ~37 us (49%, real routing 17.6 distinct experts, 31 MB),
  in_proj 25 vs 18.6 (74%), out_proj 16 vs 6.2 (39%), LM head 428 vs 374 (87%), hc3 24 vs 5 (21%).
- In-kernel handoff microbench (wq8/handoff.py, 96 CTAs, 32 stages): graph node 2.17-2.28 us/stage; persistent
  kernel 1:1 cross-CTA mailbox with acquire-atomic polling 23.3 us/stage; volatile-load polling and a full grid
  barrier did not finish (hang). hc3's tuned grid barrier ~4.9 us incl. tail.
  => On gfx1100 the monokernel's launch removal does not transfer: a handoff costs >= a graph node.
  CORRECTED in round 4 (bench_round4.txt, handoff2.py): that harness timed eager launches. Inside a graph a 1:1
  hand-off costs 0.58-0.71 us/stage and an all-to-all counter barrier 0.68-0.87 us (48-192 CTAs, data visibility
  checked, 0 errors) against 2.26 us per graph node, so launch removal does transfer.

## Round 2: ceiling study and follow-up levers
- MoE with recorded real routing, cold (wq8/moe_roof.py REAL, 3.2 kept tokens, 21 distinct experts, 35.2 MB): quant 10.3 +
  gate_up 43.6 + down 27.1 us (staged); per-route gather read of the same bytes 41.9 us, w13 only 27.9, w2 only 18.1.
- fp32 atomic add throughput (wq8/atom_bench.py, each CTA adds 2048 values into one of T rows): 144 CTAs x 3 rows 21.1 us
  (14 G atomics/s), 460 x 3 rows 101.8 us, 460 x 8 rows 31.9 us; plain stores 3.4-9.7 us. A down projection fused into
  the gate_up kernel with atomic accumulation would cost more than the whole MoE -> not pursued.
- Eager work between decode replays (torch profiler with Python stacks): about 33 launches per step outside the graph,
  about 0.2 ms of GPU time and gaps (TSW7_STEP median gap 0.20-0.21 ms). gdn_retained_round runs twice per step: 6.5-9 us
  without a fold (1050 mostly-empty programs), about 110 us when it folds (every 2-5 calls).
- hc3 bench T=8 (wq8/hc3b_xabl.py): full 23.3-23.6 us; PACC atomics replaced by plain stores (wrong result, timing only)
  21.6-21.9; no grid sync 19.4-19.6; no phase B 13.0-13.3. Arrive-only barrier (TSW7_HC3_GS=4) 21.8-22.0, with
  CK=512/RB=16 20.97-21.12 (CK=1024/RB=8 and CK=512/RB=8 do not compile in the VGPR budget; CK=256/RB=16 25.6).
  Production kernel with the token mask (wq8/hc3ck_ab.py): keep 8 23.05 -> 21.57 (GS=4) -> 20.45 (GS=4 + 512:16);
  keep 5 22.5 -> 21.0 -> 19.9; keep 3 20.6 -> 18.9 -> 18.0; outputs equal to GS=0.
- GPU power settings on the hc3 bench (GPU2): perf level high 26.5-27.0 vs auto 23.3-23.5 (slower); power profile COMPUTE
  23.4 = boot default 23.4; 3D_FULL_SCREEN 36.9; explicitly re-selecting BOOTUP_DEFAULT left the card at 31.4 until
  COMPUTE was set again. No lever; GPU2 runs with the COMPUTE profile from here on (same speed as the boot state).
- MoE masked-token CTAs (wq8/dn_masked.py, down2s, hot): 8 tokens with 3 kept 19.9-20.0 us vs a 3-token grid 17.1-17.4;
  token-slow order puts the masked CTAs last: 18.1. moe_shared_decode with live-first mapping (wq8/moe_swap_test.py,
  rotating weights): keep 1 29.5 -> 28.1, keep 3 50.3 -> 48.6, keep 6 79.0 -> 78.5, keep 8 97.0 -> 99.3; outputs equal.
- DFlash2 _score_edges fused (TSW7_SCORE2, wq8/score2_test.py): bitwise equal to the torch spelling for B=1/2/4, L=7,
  int32/int64 ids; 23.2-23.8 -> 7.1 us. Walk tail and publish fusions: equal to the torch ops (wq8/walk_tail_test.py,
  wq8/glue_test.py). First-layer repeat (8 x 2048 bf16, x4): torch 4.7 us hot (11.4 us in the eager profile) -> 3.3 us.
- Same-card Carnelian (Strata fork) reproduction: see carnelian_same_card.txt.

## Round 3
- TSW7_DCONV_FUSE (drafter finish conv folded into the next residual + RMSNorm, wq8/dconv_test.py): bitwise equal to
  dflash2_grouped_conv + rmsnorm; 6.6 -> 3.8 us hot. In the model (torch profile, 20 steps) grouped conv 20.7 -> 10.5
  launches per step, rmsnorm 12.5 -> 2.35, fused kernel 10.5: the fusion is active.
- TSW7_GLUE2 (anchor cast + clamp, accepted-length clone + clamp as one launch each): equal to the torch ops
  (wq8/glue2_test.py).
- TSW7_DFLASH_OVERLAP (with TSW7_HIP_OVERLAP): the decode graph releases the forward stream after the draft forward;
  server log "Draft graph overlap on"; GSM 290/300 with it on. In the A/B the replay up to the release point is
  9.49 ms vs 9.74 ms for the whole graph, so the draft tail is about 0.25 ms: at most min(0.25, eager 0.18) ms could be
  hidden, and the step period grew by 0.27 ms instead (cross-stream hand-off and settle cost on this stack).

## Round 4 (bench outputs: bench_round4.txt; A/B runs: runs/nop_nodes, tap_hc3, smallfuse, qsacfg, qsasplit, rfour, bisect, rfive;
multi-prompt: runs/multi_prompt/)
- Graph node cost in the model (TSW7_NOP_NODES, 60 empty kernels per step): step period 9.887 -> 10.060 ms, ~2.9 us
  per node. A fusion that removes a launch is worth about that much plus the removed kernel's own tail.
- Small fusions as one arm (TSW7_DCONV_FUSE + TSW7_GLUE2 + TSW7_TAP_HC3), 12 vs 12 runs: period 9.892 -> 9.847 ms
  (per-run sd ~0.033 ms), tokens/step unchanged. TAP_HC3 alone (6 vs 6) 9.879 -> 9.865 (noise level).
- QSA union attention: the 8 verify rows' selections overlap (union = 1.58x one row's 2050 slots), but the kernel is not
  bound by its gathers: giving every row the same selection leaves it at 51-52 us. Not pursued.
- QSA launch shape: BN16/NW2 52.3 -> 39.3 us (8 kept rows) and 40.4 -> 36.4 (3 kept). With few kept rows (DCONF mask)
  only kept rows x 2 KV heads x 16 splits programs run, so more splits help (MS64: 32.0 at 3 kept) and hurt at 8 kept
  (54.0). TSW7_QSA_AS=HI:THR picks the split count on the device from the kept-row count (with BN16: never slower than
  either). On the default BN32 tile (adopted) AS=64:4 is 38.7 -> 29.2 us at 2 kept rows, 40.3 -> 38.6 at 3, but
  42.9 -> 49.2 at exactly 4 and +0.5-1.2 us above 4: a threshold of 3 is the next thing to try.
  Software prefetch (TSW7_QSA_PF) is slower (36.4 -> 50.2 at 3 kept). Error vs fp64 per row is the same for all
  variants (2-4e-3, bf16 probabilities).
- In the model: BN16/NW2 + AS (qsacfg, 12 vs 12) period 9.853 -> 9.725 but 4K tokens/step 2.610 -> 2.447 and decode
  255.0 -> 235.2 tok/s. Split (qsasplit, 6 per arm): BN16/NW2 alone 9.831 -> 9.738, AS alone -> 9.715.
- TSW7_SEL3_SLOTS (select3 writes the physical KV slots; bitwise equal in the bench, 0 mismatches over 3380 eager calls in
  the model): 12.3 -> 10.7 us per select + expand. TSW7_RMSG_BR=1 (gated RMSNorm one row per program): bitwise in the
  T=8 bench (3.13 -> 2.43 us) but 1-40 differing elements on some model calls (mostly prefill sizes).
- Batch rfour (smallfuse + AS + SEL3_SLOTS + RMSG_BR, 12 vs 12): period 9.896 -> 9.589, 4K tokens/step 2.607 -> 2.245.
  Bisect (6 per arm): RMSG_BR 2.258, SEL3_SLOTS 2.797, base 2.720 (4K); 16K unchanged.
- The 4K "drop" is a different generated text: base answers start "## Audit Reference Numbers", RMSG_BR answers
  "**Audit Reference Numbers (in order):**" (both correct, retrieval passes). The 4K benchmark is one prompt, so a
  numerical change that flips the first greedy token moves every run of that arm onto another continuation with a
  different draftability. Single-prompt tok/s cannot rank configurations that are not bitwise identical.
- Multi-prompt acceptance (tools/w7900d/bench/multi_prompt.py: 100 GSM questions one at a time, streaming; 3 servers per
  arm; runs/multi_prompt/): batch b 4.652 vs base 4.743 tokens/step. Per switch (mpflag): base 4.721, AS 4.765,
  SEL3_SLOTS 4.743, TAP_HC3 4.742, DCONV+GLUE2 4.734, BN16/NW2 4.690, RMSG_BR 4.663 -> RMSG_BR and BN16/NW2 dropped.
- GSM (300, greedy; gsm_round4.txt): base 289/289/288/289 (+ 288 in round 2); rfour batch 286/292/290/290/287;
  final set 288/289/289/288/288; smallfuse + BN16/NW2 + AS 285/287/289.
- TSW7_QSA_AS2=P (bench_round4.txt): splits per (row, KV head) from the kept-row count so that about P programs run,
  at least 2 key blocks per split. Default tile, P=192: 25.6 / 29.1 / 34.7 / 37.2 / 42.7 us at 1-5 kept rows vs
  AS=64:4 25.6 / 29.3 / 38.4 / 49.6 / 45.2 (the fixed 64-slot splits overfill the GPU at 3-4 kept rows).
  In the model (asii, 12 vs 12 on the round-4 set): period 9.690 -> 9.637 (t 3.6); multi-prompt 6 vs 6 servers
  4.748 -> 4.741 tokens/step, decode 411.7 -> 412.1 tok/s; GSM 289/288/289/290/288 -> replaces AS (round-4 final set).
- Benchmark composition (4K): client_sweep sends two different frozen prompts per length (seeds 0 and 1, the `rep`
  field), neither from the prefix cache (cached_tokens 0, same TTFT). On the seed-1 4K prompt every flag set of this
  branch since round 1 answers "I cannot fulfill the request ..." (retrieval still passes), while the upstream path
  and the no-speculation baseline answer it; at 16K both prompts answer like upstream. Probes (best flags minus one
  switch, probe.sh): DSA_SELECT+SEL3, VTOPK, DATTN+QSA_GATE off still refuse; TOPK_TRITON off answers both 4K prompts
  like upstream. TOPK_TRITON routes prefill MoE through triton_softmax_topk, which is exact on gfx1100 (smtopk_test:
  0 wrong expert sets in 4096 rows, weights within 1.2e-7 of a torch reference, deterministic): the refusal is a
  first-token near-tie on one borderline prompt, not a state or cache bug. The refusal drafts much better (about 3.0
  vs 2.5 tokens/step), so the 4K numbers average one answer and one refusal; seed-0-only 4K decode: AS 240.1, AS2
  239.4 tok/s. The wording of the refusal moves with numerics (AS vs AS2 seed 1: 289.9 vs 275.3 tok/s).
- Acceptance gap to upstream (wide set, 10 prompts per length, `runs/answers/dconf_wide.tsv`): with TSW7_DCONF off
  the round-4 set accepts 2.602 / 2.638 tokens per step at 4K / 16K, upstream 2.546 / 2.583, so the quantized kernels
  cost no acceptance; the gap of the final set (2.439 / 2.463) is the confidence cut, by design. DCONF off decodes at
  209.3 / 210.1 tok/s (every step verifies all rows). The threshold stays at 0.25: tuning it to these prompts would be
  fitting the benchmark (owner decision), so the other sweep points are not used.
- TSW7_W4V_SWIGLU: the drafter's gate/up rows are interleaved per 64-row block at load, so each w4v lane holds the
  gate and up row of one column and the epilogue writes silu(gate) * up; the silu_and_mul launch (5 per step) goes.
  Bitwise equal; bench 21.2 -> 19.3 us per gate_up + activation; in the model (swig, 12 vs 12) period 9.642 -> 9.618
  ms (t 2.6), tokens/step unchanged. Kept.
- Step-time distribution inside requests (TSW7_STEP2, chunk timestamps): median ~10.0 ms, mean 10.4-10.7, 13-19 of
  99 steps at 12-13 ms; the long steps are long replays (gap mean 0.23 ms), most likely the steps with more than 4
  kept rows (8-token paths). Engine-side 2.428 tok/step / ~10.45 ms mean ~ 232 tok/s matches the client.
- hc3 go/no-go bench (hc3_bound): no grid sync saves 2.5-2.6 us/call; the cost sits inside the phases (phase A
  13 us for ~2 MB, 238-245 VGPRs), so a phase-A rewrite, not a barrier change, is the open hc3 lever.
- Replay time by kept rows (TSW7_STEP_T diagnostic, bench_round4.txt): T1 8.8-9.0 ms ... T4 10.0-10.4 ... T8 12.45-12.8,
  about +0.5-0.6 ms per verified row, smooth (no path switch); mean kept rows ~3.9. MoE (recorded routing, cold):
  45.4 us/layer at 1 kept token vs a 21.4 us read floor, 96.6 vs 60.5 at 4, 146.3 vs 100.6 at 8.
- Community agent drafter (dari-ai 57c0159f) on the 30-prompt set: 4K 235.6 -> 232.2, 16K 234.2 -> 235.2 tok/s; not adopted.
- MoE after the review (bench_round4.txt): a persistent fused MoE (gate_up -> grid barrier -> down in one launch,
  bitwise equal) is 8% slower (one 8-warp CTA per CU at 228 VGPRs; production down runs ~5 CTAs per CU at 129).
  Down configs on recorded routing are flat (best 33.8 vs 34.8 us at 4 kept tokens). Expert-major down saves 2.6 us at
  4 kept tokens (6.2 at 8) but forming the MoE output from 9 per-route rows in hc3 adds 4.4-4.6 us per call: no-go.
  The x quantize is already inside the router kernel in the model.
- TSW7_GDN_CHAIN (gdnchain): the gated RMSNorm of each GDN layer runs inside the w4v out_proj: every CTA normalises 8
  of the 256 (token, head) rows, a grid barrier (non-returning arrive atomic, one cache-bypassing poller per CTA, norm
  loads issued before the weight tiles), then the unchanged GEMV. Bitwise equal; 152 VGPRs, no spills. Graph-timed
  verify -> norm -> out_proj 34.37 -> 32.07 us; in the model (12 vs 12) step period 9.625 -> 9.536 ms (t 6.1). Kept.
- TSW7_DRAFT_NORM_GEMV (dnorm): the drafter's residual + RMSNorm (9 per step that feed a w8a8f GEMV) runs inside that
  GEMV: CTA r normalises row r and writes it quantised (int8 + scales), the CTAs without a row arrive at entry, grid
  barrier, then every CTA copies the quantised rows into LDS. Bitwise equal; 173 VGPRs; graph-timed pair 9.29 -> 6.26
  us; in the model (12 vs 12) step period 9.532 -> 9.508 ms (t 2.0). Withdrawn: see below.
- TSW7_HC3_ROUTE (hcroute): the MoE router runs inside the pre-MLP hc3: the 144 CTAs without a phase-B tile prefetch the
  router weights, wait for phase B (counter), run the router GEMV (rows split across warps) and the A8 quantize; the last
  CTA runs top-k (its code pulled into the instruction cache by a masked first pass during phase B). Router outputs
  bitwise equal to route(); 232 VGPRs. Graph-timed hc3 + route 30.1-30.8 -> 27.8-28.6 us (8 kept rows); in the model
  (12 vs 12) step period 9.545 -> 9.325 ms (t 21.5), more than the bench's 2.26 us per node predicts. GSM 290/300. Withdrawn: see below.
- 30-prompt run with W4V_SWIGLU + GDN_CHAIN + DRAFT_NORM_GEMV + HC3_ROUTE (wide30c): all 3 servers stopped after 14-50
  of 60 requests with "unknown token id 248319" (garbage logits). DRAFT_NORM_GEMV and HC3_ROUTE went off.
- Invalid tokens, cause (data: oov_hc3route.txt). Bisect on the 30-prompt set: HC3_ROUTE alone fails (request 24 on one
  of two servers), DRAFT_NORM_GEMV alone passes 60 + 60 + 60. Debug guard (TSW7_GUARD=1: per-stage NaN/Inf checks and
  hc3 state checks inside the graphs, merged router outputs compared with route() every step, sampled ids checked): the
  first bad tensor is the `mixed` output of one merged hc3 launch, with finite inputs, a zeroed accumulator half and
  zero counters at entry; the NaN reaches the logits, the greedy sampler returns INT32_MAX and the engine clamps it to
  248319. Standalone (tools/w7900d/bench/hc3_route_stress.py, 40 launches per graph, 192 MiB copy between launches):
  14-35 bad launches per 600k, none in the non-route hc3 launches or without the copy. Each bad launch has one phase-B
  tile (16 columns) wrong for every kept row of its first 4-row chunk, one row NaN; per-CTA checksums show that CTA
  read chunk-0 activations from LDS that differ from every other CTA's, while chunk 1 (same rows when fewer than 8 are
  kept) matches. Variants per 600k: router CTAs idle 0; no warm pass 0; warm pass without its `mixed` reads, without
  the GEMV or without the top-k 0; router without the wait 1. With the warm pass on: CU mode 0, VOPD off 12,
  amdgpu-waitcnt-forcezero 119, vm_vsrc wait after the activation stores still failing. The mechanism is not explained
  (not VOPD, not lgkmcnt ordering, not a VGPR-source reuse after the stores; needs WGP mode and router CTAs computing
  next to phase B). Mitigation: the router CTAs only prefetch and wait while phase B runs (no warm pass): 0 in 2.4M
  launches; merged launch 1.2-2.0 us/layer faster than the pair (was 1.9-2.6). 30-prompt gate with the fix: 60 + 60 +
  60 requests, no invalid token. Fix under the 10M-launch stress: 0 in 10.2M merged launches; but the interleaved
  plain hc3 launches (the attention-side mix, in every flag set since round 2) had 2 non-finite outputs in 10.2M (about
  2 in 30M over all runs): the fault is in hc3 phase B itself, and the warm pass only made it ~100x more frequent.
  Every hc3 launch now compiles in CU mode: with the warm pass on as amplifier, 0 in 2 x 600k (WGP mode: 18-35 per
  600k). Graph-timed pair +1.2 us per hc3 launch at 8 kept rows. Side-stream GEMM load did not change the rate (23 per
  600k, warm pass on).
- Code warm-up arms (independent top-down reduction, hc3_codewarm_arms.txt, plus my 10.2M run): in the flushed stress
  the code warm-up (TSW7_CODEWARM=1: scalar loads of the kernel's own .text at entry) of the preceding kernel is enough
  to trigger the fault (off: 0 in 10.2M merged + 10.2M plain launches; warm-up only on the preceding plain hc3: 46 per
  600k; data-buffer scalar loads instead: 0; stock acquire fence: still 9 per 200k). But in the model the opposite
  holds: WGP mode with the code warm-up off fails on 1-3 of 3 servers within 0-43 requests (also with the AQL patch
  off; guard: a plain attention-side hc3 `mixed` row NaN from finite inputs at step 610), WGP with it on passed 180 +
  60. CU mode passed in the model both ways (180 with, 240 without). Conclusion: the WGP-mode phase-B fault is the
  problem and the code warm-up only shifts the timing; production = CU mode + code warm-up on (the 238.7 / 234.2
  build). CU mode hangs beside a side-stream GEMM (2/2; WGP 2/2 fine; cooperative launch no help); a smaller hc3 grid
  costs ~7 us per launch (512:32 or 1024:16: 28.6-28.9 us vs 21.45 us; 1024:32 is wrong). An in-kernel watchdog
  (s_trap is a no-op here, a deliberate far store hangs the queue, so: give up after 2^23-2^24 polls, set a flag, the
  host reads it every 512 replays) stopped the side-stream hang, but that build failed in the model on 4 of 5 servers
  while each half alone (2 + 2 servers) and the unmodified build (5 servers) were clean; dropped. Replaced by a host
  watchdog: an event recorded after each decode-graph replay, a daemon thread aborts with a message after
  TSW7_WATCHDOG_S (60 s). Note: the WGP + code-warm-up-off 3/3 failures were on a tree with the in-kernel watchdog;
  only the base tree's 1 of 3 is clean evidence for that cell. Lesson: the synthetic stress (0 in 10.2M) missed what the model hit within 600 steps; hc3 changes need an
  in-model guard run and the 180 gate on the exact artefact.
- On the final build (CU mode, code warm-up on, host watchdog): HC3_ROUTE (no warm pass) 9.537 -> 9.387 ms (8 vs 8,
  t 7.1), GSM 291, gate 180, guard 3 x 60 clean -> kept; DRAFT_NORM_GEMV on top 9.390 -> 9.344 ms (20 vs 20, t 4.1, all
  4 GPUs the same sign), GSM 291, two 180 gates -> kept. Headline 244.2 / 239.5 tok/s (241.9 / 238.2 with HC3_ROUTE
  only, 238.7 / 234.2 without either).
- Not pursued with data from earlier rounds: hc3 (dependency-chain bound: no grid sync 18.45 vs 23.3 us, cold 4.3 MB
  read floor ~10 us), out_proj K-split (13.9 -> 12.8 us), MoE dedup/configs (flat), MALL prefetch (no effect).

## Design notes behind the main kernels (transcribed from the lab log; bench numbers are microbenchmarks)
- Shapes used throughout: 40 target layers (30 GDN linear attention, 10 QSA sparse attention), each with a 256-expert
  MoE block (top-8 + shared expert, expert intermediate 512) and hyper-connections over 4 residual streams of 2048;
  DFlash2 drafter with 5 layers and an 8-token block (checkpoint configs).
- First decode profile of the upstream path (eager, before any of this work): 47.8 ms of GPU time per step; the MoE
  kernels looped over all 256 experts (21.0 ms), BF16 M=1 GEMMs through hipBLASLt took 20.3 ms. Client decode then:
  eager 11.6 tok/s at 4K, with decode graphs 19.8, with weight-only MoE 26.5.
- Memory system (wq8/l2bw.py): L2-resident reads 3.6-4.6 TB/s, MALL-resident ~2.5 TB/s, DRAM with a simple one-load
  loop ~580 GB/s.
- Dispatch floor: a raw AQL kernel packet with the default agent-scope acquire/release costs 3.53 us, without the
  acquire 2.27 us (system scope 4.49). The AQL patch (rocprofiler-sdk tool) drops the acquire only on kernels whose code
  starts with the self-invalidate sequence (TSW7_SELFINV inserts buffer_gl0_inv; buffer_gl1_inv; s_dcache_inv;
  s_waitcnt at entry): graph floor 3.27 -> 2.28 us per node. Dropping the acquire without self-invalidation gives
  stale reads (8e7 in a stress test); with it, 0 stale reads over 16 syncs x 200 replays.
- Cold code: weights evict kernel code from L2 and MALL, so each kernel waits for its own code from DRAM (out_proj W4A8
  18.3 us warm vs 29.2 us after flush + instruction-cache invalidate, = in-model). TSW7_CODEWARM prefetches the
  kernel's .text with one s_load per 128 B behind the self-invalidate: 29.2 -> 21.6 us cold. TSW7_DLC=2 marks weight
  loads MALL no-alloc (dlc) so code and state stay resident: load bits none 30.8, dlc 23.4 us. E2E replay
  13.29-13.39 -> 11.52-11.54 ms with DLC=2 + CODEWARM (one GPU, 4K).
- Dense weights: W8 GEMV (int8 + fp16 scale per 32) LM head at 813 GB/s; W8A8 and W4A8 (Q4_1-style uint4 + fp16 d/m
  per 32, v_dot4 with int8 activations, min term from per-group activation sums): per-step GEMM time at M=8
  5.34 -> ~4.3 ms going W8A8 -> W4A8 on the big shapes. KL vs the BF16 reference (kl-ref-2k): W8A8 + top-k + BF16M +
  MOE2 0.1123 / top-1 95.21% vs W8 baseline 0.1124 / 94.92%.
- MoE: A8 activations (int8 per 32 with an exponent byte) instead of A4: rel L2 error vs fp32 0.201 -> 0.018; KL
  0.1169 -> 0.1074, top-1 94.97 -> 95.26%. Shared expert folded into the routed launches (TSW7_MOE_SH): T=8
  143.8 -> 113.2 us per layer (E=64 bench). Route-fast grid (TSW7_MOE_SWAP): 78.7 -> 68.3 us gate_up, 46.0 -> 43.7 down
  (cold, 40.5 distinct experts), bitwise equal. Exact E2M1 unpack by v_perm difference (TSW7_MOE_PN): gate_up
  71.3 -> 62.9 us, bitwise equal.
- Hyper-connections: hc_mix (projection epilogue + W8A8 up GEMM + mix in one kernel) M=8 14-16 -> 10-11 us vs three
  kernels; hc3 (one launch: combine + split-K W8A8 projection with fp32 atomics, grid barrier, hc_mix tile) chain
  26.5 -> 23.3 us at T=8, removing ~160 graph nodes per step; KL 0.1124 / top-1 95.21%.
- GDN verify in Gluon (TSW7_GDN_GLUON): one wave per (head, 16 value columns), [k; q] on WMMA for the Gram matrix and
  S h^T, 8x8 gate/decay math in registers, forward substitution with LDS broadcasts; retained history keys on WMMA with
  fp32 split into bf16 hi + lo. Bench tree path 43.7 -> 8.6 us, retained path 61-74 -> 12.3-12.6 us; output within
  1.6e-4 relative of the Triton kernel.
- Drafter attention (TSW7_DATTN): one launch over (request, KV head, 16-row block, 16 key splits), next K/V block
  prefetched, last-arriving program merges: 4K 31.8 -> 17.3 us. DSA top-k select in 3 histogram passes (TSW7_DSA_SEL3):
  4K 21.1 -> 17.2, 16K 43.3 -> 29.3 us, bitwise equal.
- Round-4 profile + roofline (kernel_profile_round4.txt, w4v_roofline_round4.txt): w4v 2547 vs 1460 us/step floor
  (N=2048 GEMVs 2.7-3.2x, 32 CTAs), MoE ~1.15x, hc3 1.96 ms/step. w4v: layout 1 + single-pass epilogue, bitwise
  (kernel and in-model cross-check), K-split variants all slower; ABBA 9.320 -> 9.044 ms (t 25.8). hc3 V=1061: CAS-loop
  fp32 atomics -> native no-return atomics, one-atomic barrier, lean phase B, 185 VGPRs; 21.56 -> 14.70 us graph-timed;
  ABBA 9.046 -> 8.635 ms (t 36). The "only ~150 CTAs resident" observation was a probe artefact (serialized clock
  reads); a sleep-based probe measures 768 resident 4-wave CTAs, matching the occupancy rules; hc3 now asserts the
  waiting-CTA count against guaranteed residency. GSM on 300 problems moved within noise (w36 286-288 vs base 288-291);
  the paired full GSM8K at one request at a time decided it (12 vs 8 discordant in favour of the new build).
  Headline 260.4 / 259.2 tok/s.
- GDN in_proj conv epilogue (gdn_conv_epi_check.txt): reduced rows + 3 history rows in one LDS window, one output per
  thread, taps/history prefetched behind the first weight tiles; bitwise 48/48; 30.97 -> 27.51 us/layer at keep 8;
  ABBA 8.638 -> 8.528 ms (t 12.7); gate 180 and guard 3 x 60 clean. First full GSM8K run: one degenerate request
  (problem 547, acceptance 1.00 to max_tokens, HTTP 500 from the response stage; gsm_w40f1_event.txt) on the GPU an
  unrelated probe page-faulted 18 min earlier. Not reproduced: full GSM8K x3 on 3 GPUs 1272 / 1280 / 1268 of 1319, 0
  errors, 0 truncated; problem 547 x 20 per GPU with the guard, 3 GPUs, new and previous build: 120 of 120 stop, 0 bad
  slots. Greedy outputs differ run to run on both builds (19-20 distinct of 20), so the trajectory cannot be replayed.
  Adopted; the event is recorded as unexplained, not attributed to the fault.
- TSW7_TRIPWIRE (tokenspeed/runtime/tsw7_tripwire.py, hooked in the host completion path): checks each decode step's
  CPU results for an invalid id / NaN flag or 64 consecutive steps keeping one token and logs the request, its last
  tokens and kept lengths and the TSW7_* flags. No GPU work; ABBA 8 vs 8 shows no cost (runs/tripwire.tsv). Trigger
  smoke with lowered thresholds fired both triggers (tripwire_check.txt). Default on in flags_best.env. A guard
  snapshot is not taken: guard slots exist only when TSW7_GUARD=1 at graph capture; a trip means rerun that request
  under the guard.
- hc3 router form without the code warm-up prologue (V bit 65536, router launch only): ABBA 8.505 -> 8.593 ms
  (runs/hc3_rt_nocw.tsv); rejected. hc3 phase-B work closed.
- w4v pipelined K loop + activation prefetch + LM-head peel + CU mode on two shapes: bitwise on all 9 shapes in
  isolation, ABBA 8.516 -> 8.473 ms (runs/w4v_pipe.tsv), gate 180 and guard 3 x 60 clean, but in full GSM8K one of
  three servers went to invalid tokens at problem 75 and stayed there for the following requests (tripwire records,
  w4v_pipe_trip.txt); the guarded rerun showed a nonfinite logits row with every hidden-state slot finite (LM head).
  Rejected.
- hc3 V=1061 soak (w41 build, guard + tripwire, 3 servers, full GSM8K): one request on one server got a nonfinite
  hc3 router-form output for row 5 of a 6-row step with finite inputs (hc3v1061_guard_trip.txt); NaN then spreads to
  the logits and the request emits invalid tokens until the length limit. The GDN conv epilogue's unexplained first-run
  event has the same signature. V=1061 is off in flags_best.env (TSW7_HC3A_V=0) until the short-step last-row case is
  found and fixed; the 260.4 / 259.2 headline is withdrawn pending a re-measure on that configuration.
- TSW7_HC3A_V=0 of the current hc3 file is not the earlier kernel in effect: its first 180-request gate emitted an
  invalid token within its first requests on one of 3 servers (stopped; hc3_v0_gate_fail.txt). The candidate is the previous hc3 file itself.
  Only one commit touched hc3_decode.py after that file (5773cbb57): ada28fb6c (V=1061 and the code paths it shares
  with V=0), so the corruption under both V values is traced to changes in ada28fb6c.
- Root cause of the nonfinite hc3 rows: hc3's inline-asm v_exp_f32 / v_rcp_f32 (in the fast sigmoid) are read by the
  next few VALUs without s_waitcnt_depctr va_vdst(0), which gfx11 requires after a TRANS op (LLVM adds it only for the
  TRANS ops it emits). Whether a row goes bad depends only on code placement: the pre-V=1061 file is clean in the model
  with the same unprotected sites, and an 11-line phase-A load reordering of it trips within about 20 requests. With
  the wait in the asm the reordered kernel is clean (two server runs, 37 and 34 answered requests); with s_nop 0 in the same slots it trips at the first
  guarded step. Fix: the wait inside the asm (output unchanged). tools/w7900d/bench/scan_asm_trans_hazard.py counts
  unprotected inline-asm TRANS uses in a Triton cache (only hc3_kernel had any) and is part of every build's gates.
- State when work stopped (hc3_fix_gates.txt): the build without the wait passed every in-model gate (about 8.7k
  requests, 0 guard/tripwire lines) but fails the static scan; the build with the wait (this branch) passes the scan and
  was 77 of 180 requests into its first gate, clean. Its remaining gates, the headline re-measure and the hc3 V=1061
  return (with the wait, soak of at least 3 x 1319 GSM8K plus mixed lengths) are open.
- After the freeze the same build (pre-V=1061 hc3 + wait) ran its full chain: scan 0, 180 gate, guard 3 x 60, full
  GSM8K 1270 / 1268 / 1273 (McNemar vs the earlier builds p >= 0.29) and 1271 / 1268 / 1271 guarded, mixed soak 6 x 60,
  no guard or tripwire record (hc3_fix_gates.txt). Headline from its 180-gate runs: 247.9 / 248.9 tok/s.
- hc3 V=1061 with the wait (w4v and GDN conv epilogues, tripwire): scan 0, 180 gate, guard 3 x 60, full GSM8K 1273 /
  1265 / 1273 (McNemar vs the w33 / w38 / pre-V=1061-with-wait builds p >= 0.11) and 1268 / 1271 / 1269 guarded, mixed
  soak 6 x 60, no guard or tripwire record (hc3_fix_gates.txt). Headline from its 180-gate runs: 264.0 / 259.9 tok/s.
  The rare V=1061 corruption is not seen in about 8.6k in-model requests with the wait.
- Upstream code at the fork base with only the platform commit, every TSW7 switch off, 3 servers x 30 x 2:
  27.9 / 28.0 tok/s, 0 refusals, retrieval 90/90 (answers/upstream_base.tsv). The 61.2 / 62.3 "upstream path" row is
  this branch's runtime with every switch off, not upstream code.
- QSA_LAT on the headline build: ABBA GPU 2 8.570 -> 8.511 ms (t 3.6), GPUs 0/1 8.512 -> 8.451 ms (t 5.0); scan 0,
  gate 180, guard 3 x 60, soak 4 x 60, full GSM8K 1269 / 1266 / 1262 / 1272 vs the base 1273 / 1265 / 1273 / 1267
  (sign test p 0.62; one single pair at p 0.05 is within the base's own run-to-run pairs, down to p 0.15). Adopted;
  no new headline (about 0.7% of the step).
- Prefill profile (4K TTFT 1.61 s, GPU busy 99%): routed MoE 959 ms (W4A4 via emulated dot_scaled, 48-program
  persistent grid), QSA attention 170, GDN 116, hc 114, dense bf16 GEMMs 152. Strata-rdna3 on the same prompt: MoE 145,
  QSA 58, GDN 50. Int8 WMMA runs at the bf16 rate on gfx1100, so int8 dense GEMMs are not a prefill lever.
- TSW7_MOE_GRID_MULT=8 (grid 384): TTFT 4K 1.605 -> 1.240 s, 16K 6.25 -> 5.15 s, decode unchanged, outputs bitwise
  equal; gate 180, GSM8K 1262 / 1273 (sign test vs base x 4 p 0.35). Adopted. Grid sweep: no other device-sized grid
  costs time; the w4v gated-norm support check counts 48 blocks as the limit (2x strict, latent).
- w4v pipelined K loop on the headline build: pooled ABBA 16 vs 16 -0.043 ms, t 2.98, not adopted; correctness clean
  (gate 180, guard, two guarded GSM8K), so its 12-27 GSM failure was the hc3 TRANS hazard.
- TSW7_MOE_PF (W4A16 MoE prefill): TTFT 4K 1.254 -> 0.810 s, 16K 4.876 -> 3.254 s; e2e 2.214 -> 1.779 / 5.837 ->
  4.247 s; decode n.s.; KL better (0.1130 -> 0.0972); GSM8K n.s., 8-shot +10. Adopted. Open: DFlash2 tokens/step about
  1-2% lower with it (decode n.s.); diagnosis running (accept drop vs prefill numerics, shared with QSA_PF / GDN_PF).
- Refusal repeat test, 10 fresh starts per config, prefix cache flushed: upstream refuses 16K seed 29 in 10/10 (0/10
  on 4K seeds 1/19 and 16K seed 22); the TOPK_TRITON prefill fix alone refuses 4K seed 19 and 16K seed 29 10/10; with
  MOE_PF 0/10 on all four. Widened test on the final stacked build running.

## Prefill kernels, MoE decode limits and open items (transcribed from the kernel work logs; bench numbers are microbenchmarks)
- Peaks used for prefill floors: WMMA 96 CU x 2 SIMD x 256 FLOP/clk x 1.76 GHz = 86.5 TFLOPS for bf16/fp16 and also
  int8 (`v_wmma_i32_16x16x16_iu8` runs at the bf16 rate on gfx1100); DRAM 860 GB/s. Prefill is GPU-bound: 4K forward
  1613.6 ms span, 1598.8 ms busy, 14.9 ms idle (`prefill_profile_4k.txt`). The routed-MoE prefill kernels ran at 8-9
  TFLOPS on a persistent grid of `multi_processor_count` = 48 programs (gfx1100 reports WGPs, not its 96 CUs).
- MoE prefill kernel (TSW7_MOE_PF, W4A16): per layer, real routing, 4K chunk 15.7-16.3 ms (W4A4, grid 384) -> 4.50-4.63
  ms; 8K chunk 28.4-28.7 -> 8.05-8.13 ms. gate/up alone ~50 TF/s at 4K and ~58 TF/s at 8K. Tile = 64 routed tokens x
  (64 gate + 64 up) weight rows; the MXFP4 tile is decoded to BF16 once per CTA and reused by all 64 tokens through LDS.
  Decode: E2M1 x 2^(s-127) is exact in BF16 for 2 <= s <= 252 (checked per layer once; all 40 layers pass); one
  inline-asm block turns a word of 8 codes into 4 words of BF16 pairs with 18 VALU ops (4 v_perm_b32 table lookups, the
  sign to bit 15, 8 v_perm_b32 byte interleaves). The first, integer decoder cost ~25% of gate/up time (no-decode probe
  2.50 vs 3.43 ms) because WMMA and VALU share the issue port. Exhaustive decoder test: 128,512 / 128,512 code x scale
  pairs bit-equal to an FP64 reference; no TRANS ops in the asm. Numerics on recorded inputs vs an FP32 reference:
  rel-RMS 2.3-3.1e-3 (new) vs 0.11-0.22 (old W4A4). Each route's output row goes to its own slot and the 8 routes are
  summed in a fixed order (no atomics), so outputs are bitwise identical run to run. gate/up 252 VGPRs, down 185, no
  spills. Token tile 128 (as in Strata) spilled or lost 10-30% in Triton.
- QSA prefill (TSW7_QSA_PF): the stock kernel ran one program per (query row, KV head), each gathering its own 2051
  slots, with 8 of 16 WMMA rows used and 120 VGPRs spilled. The new path builds, per tile of 4 consecutive queries, the
  ascending union of their selected blocks with a membership word per block, then runs 32 WMMA rows (4 queries x 8
  heads) over the union, so each K/V row is gathered once per tile; 238 VGPRs, no spills. Per layer: 4K 15.2-15.6 ->
  4.6-5.1 ms; 16K chunk 1 34.3-34.8 -> 12.7-14.1 ms; chunk 2 37.6-39.8 -> 19.2-22.3 ms. Selection check: 0 of 61,440
  recorded rows differ; output vs the stock kernel rel_fro 6.4e-4 to 8.7e-4, and never further from fp32 than the stock
  kernel. About 60% of the new kernel is still the K/V gather.
- GDN prefill (TSW7_GDN_PF): three Triton kernels per layer instead of FLA's chain (l2norm; a prep kernel per (64-token
  chunk, key head) that computes kk^T, qk^T, the in-chunk gate cumsum and T = (I + A)^-1 by block doubling on WMMA; a
  scan kernel per (sequence, value head, 32 value columns) that keeps the FP32 state in registers across all chunks and
  never writes per-chunk state). Per layer 3.65 -> 1.15 ms at 4K and 9.29 -> 2.38 ms per 8K chunk. Output and final
  state are as close to a sequential FP32 reference as the old kernels or closer. prep 247 VGPRs, scan 216, no spills.
- Device-sized grids (all launches reached in production): apart from the MoE prefill grid, only
  `_zero_page_groups_kernel` gains from a larger grid (-0.19 ms of 4K TTFT at 8x); decode has no device-sized grid that
  costs time.
- MoE decode limits (40 recorded decode windows, cold): production kernels 65.9 us/layer in the production compiler
  environment against a 44.4 us read floor (745 GB/s for 33 MB). About 9 us per kernel is exposed FP4 decode on the VALU:
  `v_perm_b32` ~1.28 ns and `v_dot4_i32_iu8` ~1.1 ns per wave instruction against 0.45 ns for a plain VALU op. Best
  variant (TSW7_MOE_DF, persistent gate_up, bitwise equal): step period -0.018 +- 0.017 ms (8 vs 8), parked. A one-launch
  gate_up -> down (per-token counters, no fp32 atomics, bitwise equal) is 4.3 us/layer faster without the compiler
  patches but 11.6 us/layer slower with them: TSW7_CODEWARM puts a prologue in every CTA (one s_load per 128 B of the
  kernel's 27.6 KB text, 2,176 CTAs), +0.5-0.6 ms/step in the model. A warm per CU instead of per CTA would recover the
  fused kernel's gain (estimate -4.3 us/layer, ~0.17 ms/step).
- Drafter taps (side finding of the acceptance crossover): 16 of the 30 16K prompts prefill as 1792 + 8192 + 6400; for
  those 1792-row first chunks the tap block handed to the drafter differs between two runs of the same code in 9/16
  prompts (rel-RMS 0.81-0.83), while the target's KV and state are bitwise reproducible. Those rows are outside the
  drafter's 2048-token window for 16K prompts; giving the drafter no context at all costs 8.2% acceptance
  (`accept_crossover.md`, mZ vs m).
- Startup guard record on the eager path: guarded servers occasionally log one record during the startup capture
  ladder (eager DECODE at bs 3, one logits row flagged nonfinite, 0 bad slots). It reproduces on the build before the
  prefill work. A reproducer that repeats the capture ladder hit it once in 10,080 eager multi-row steps; the logits
  re-read after a device synchronize were finite and equal to the other rows. All user decode steps at bs 1-4 replay a
  graph. A fix is being prepared.
- Inline-asm TRANS sites outside hc3 (from the hc3 bisect): `v_rcp_f32` in inline asm in `ops/gfx1250/mhc.py` and in three
  gfx950 files (`ops/gfx950/mhc.py`, `ops/gfx950/attention/kda/prefill.py`, `ops/gfx950/monokernel/deepseek_v41/seam.py`);
  not patched here.
