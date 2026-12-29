# Single-user decode of Qwen4-35B-A3B on one Radeon PRO W7900D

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

This report explains how tokenspeed reached the withdrawn 260 tok/s figure of single-user decode for Qwen4-35B-A3B (MXFP4) on one
Radeon PRO W7900D (gfx1100, RDNA3): 260.4 tok/s at 4K and 259.2 tok/s at 16K, averaged over 30 different prompts per
length and 3 servers (round-4 final set with HC3_ROUTE, DRAFT_NORM_GEMV, the w4v single-pass epilogue and hc3 V=1061 on
the hardened build, every hc3 launch in CU mode; this branch
with every TSW7 switch off decodes at 61.2 and 62.3; upstream code with only the platform fix at 27.9 and 28.0). The WGP-mode build measured 237.0 / 236.5 but rarely corrupts an hc3 output tile
(optimization report, section 11). Earlier versions of this report quoted
250+ tok/s from a two-prompt benchmark in which this branch answers one 4K prompt with a refusal that drafts much
faster; those 4K figures are superseded (section 4). It covers the core techniques and what each one contributes. The
per-technique numbers in section 3 were measured on the round-2 set with the two-prompt benchmark; section 3.7 adds
the round-4 changes.

Every number comes from a file in [`w7900d-data/`](./w7900d-data/README.md). The tables marked "generated" are copied
from the output of `tools/w7900d/report/regen.sh`, which rebuilds them, and the figures, from the raw files.
Microbenchmark and design numbers are in [`w7900d-data/lab-notes.md`](./w7900d-data/lab-notes.md). The step-by-step
A/B history, including the levers that did not help, is in the
[optimization report](./w7900d-optimization-report.md).

Chinese version: [w7900d-technical-report.zh.md](./w7900d-technical-report.zh.md).

## 1. Problem and setting

**Model.** Qwen4-35B-A3B is a hybrid model with 40 layers:
- 30 layers use GDN linear attention and 10 use QSA sparse attention;
- every layer has a 256-expert MoE block (top-8 plus a shared expert);
- every block is wrapped in hyper-connections, with four residual streams mixed by learned dynamic weights.

The checkpoint is `amd/Qwen4-35B-A3B-Quark-MXFP4` (MXFP4 experts, BF16 dense weights). Speculative decoding uses the
DFlash2 drafter: 5 layers and an 8-token block, so each step verifies one anchor token plus 7 drafts.

**Hardware.** One W7900D: gfx1100 (RDNA3), wave32, 48 GB. Microbenchmarks on this card (`lab-notes.md`):
- **Memory.** About 850 GB/s at best from DRAM (a simple one-load loop reaches about 580 GB/s), about 2.5 TB/s from
  the 96 MB Infinity Cache (MALL) and 3.6-4.6 TB/s from L2.
- **Compute at M=8.**
  - The int8 `v_dot4` runs at about half the rate of an FP16 dot2.
  - WMMA 16x16x16 only matches dot4 at M=8; it pays off from M=16.
  - The dual-issue `v_dual_dot2acc_f32_bf16` reaches full rate only when both halves read the same scalar register.
- **Dispatch.** A kernel in a HIP graph costs about 3.3 µs of command-processor time with the default memory acquire,
  and about 2.3 µs without it.
- **Atomics.** fp32 atomic adds sustain only about 10-50 G operations per second.
- **No persistent-kernel shortcut.** A cross-CTA hand-off inside a persistent kernel costs 23.3 µs per stage, against
  about 2.2 µs for a graph node. The single-launch "decode monokernel" approach used on gfx950 does not pay here.

**Why single-user decode is hard here.** At batch 1 with an 8-row verify window, almost every operation is a skinny
matrix-vector product with M=8. There is too little work per weight byte to hide latency, and too many small
operations per step for the dispatch floor to stay negligible.

**Baseline.** Upstream tokenspeed does not start on gfx1100: the platform layer's occupancy query fails on the QSA
block-score kernel. With that platform fix, and every optimization switch of this branch off (the "upstream path"),
the same card decodes at 60.7 tok/s at 4K. It spends 39.08 ms of GPU kernel time per step in 1518 kernels; more than half
of that time goes to BF16 hipBLASLt GEMMs (`kernel_profile_upstream.txt`). On the same card and prompts, Strata decodes at 204.1 tok/s (table in section 4).

## 2. Architecture of the solution

![One decode step](./w7900d-data/fig_decode_step.png)

One decode step, as one HIP graph replay:
1. **Verify forward.** The target runs the 8 rows through 40 layers. In each layer, hc3 combines the four residual
   streams, the in_proj W4V GEMV feeds the mixer (Gluon GDN verify or QSA sparse attention), and out_proj follows.
   A second hc3 mixes the result back. Then a fused router picks the experts, and two MoE kernels run gate_up (with the
   shared expert folded in) and down.
2. **Verify.** The LM head scores all rows, and a greedy check accepts the longest matching draft prefix.
3. **Draft.** The DFlash2 drafter reads hidden-state taps from 5 target layers and proposes the next 8-token block.
   Its candidate selector and walk run on the GPU, and a confidence cut marks which of the next rows are worth
   verifying.
4. **Refresh.** Outside the graph, a small eager phase refreshes metadata between replays.

Where the time goes, upstream path vs this branch (generated from the two kernel profiles, `profiles.md`):

![GPU time per decode step](./w7900d-data/fig_step_breakdown.png)

| profile | decode steps | kernels per step | GPU kernel time per step (ms) |
|---|---|---|---|
| upstream path (every TSW7 switch off) | 20 | 1518 | 39.08 |
| this branch (round-2 final set) | 20 | 603 | 9.78 |

In the upstream path, the hyper-connection projections also run as hipBLASLt GEMMs, so the figure counts them under
"dense". Kernel time per step dropped 4x and the kernel count 2.5x. Speculative decoding then turns a 9.8 ms step into
about 2.5 tokens.

## 3. Key contributions

The contribution of each technique is measured by switching it off in the final configuration (leave-one-out, same
A/B protocol as section 4). Generated (`contributions.md`):

| switched off | runs | step period ms | added ms | 4K tok/s | 16K tok/s |
|---|---|---|---|---|---|
| nothing (final set) | 6 | 9.892 | | 258.1 | 231.1 |
| quantized dense GEMVs (W8/W8A8/W4A8/W4V, BF16 multi-row) | 3 | 33.636 | +23.743 | 73.9 | 69.6 |
| MoE decode kernels (MXFP4 x A8, shared expert folded, fused router) | 3 | 15.368 | +5.476 | 166.8 | 168.1 |
| hyper-connection kernels (hc_mix, hc3) | 3 | 14.416 | +4.524 | 190.5 | 153.3 |
| draft-confidence cut and its token-mask paths | 3 | 12.247 | +2.354 | 226.3 | 209.9 |
| dispatch and code residency (AQL acquire drop, self-invalidate, code warm, MALL no-alloc) | 3 | 12.040 | +2.148 | 223.7 | 195.3 |
| attention-side kernels (DSA top-k select, vocab top-k, drafter attention, QSA gate) | 3 | 11.132 | +1.240 | 217.3 | 207.8 |
| Gluon GDN verify (+ conv in the in_proj epilogue) | 3 | 10.989 | +1.097 | 232.0 | 215.8 |
| draft-side fusions (draft vocab prefix, selector/walk/publish fusions, tap copy) | 3 | 10.383 | +0.491 | 227.3 | 220.5 |

Speculative decoding itself: with the same kernels and no drafter, the step is 7.224 ms per token and decode is 137.9
tok/s at 4K. DFlash2 with the confidence cut raises that to 258.1.

The "added ms" values are marginal costs at the final configuration; they do not add up to the total. "Step period"
is the time from one replay start to the next, eager work included.

### 3.1 Quantized dense GEMVs for M=8 (+23.7 ms without)

The dense weights (attention and GDN projections, hyper-connection GEMVs, drafter layers, the LM head) are BF16 in the
checkpoint. At M=8, hipBLASLt runs them as tiled GEMMs at a fraction of the memory bandwidth. The branch replaces them
with weight-quantized GEMV kernels written for gfx1100:

- **W8 and W8A8.** int8 weights with an fp16 scale per 32 values. In the W8A8 variant the 8 activation rows are
  quantized once per call into LDS and dotted with `v_dot4_i32_iu8`. The LM head in W8 streams at 813 GB/s.
- **W4A8.** Q4_1-style unsigned 4-bit weights with an fp16 scale and minimum per 32. Each nibble pair is dotted with
  int8 activations by `v_dot4`; the minimum term comes from per-group activation sums. Going W8A8 -> W4A8 on the big
  shapes cut the per-step GEMM time at M=8 from 5.34 to about 4.3 ms.
- **W4V** (the largest projections, the 10K shapes and the LM head). The A8 kernels are bound by `v_dot4` throughput
  at M=8, so W4V keeps the activations in BF16 and loads them into scalar registers. Each lane owns two weight rows,
  so both halves of a dual-issue `v_dual_dot2acc_f32_bf16` read the same scalar register: that is the only form that
  runs at full dual rate. A Q4 nibble becomes BF16 with one `v_and_or` per pair. A token-count path runs only 4 rows
  when the confidence cut keeps 4 or fewer. Against W4A8: 12352x2048 28.7 -> 24.8 µs, LM head 478.6 -> 436.7 µs, step
  -0.120 ms (`levers.md`).
- **BF16 multi-row GEMV** for the remaining small BF16 shapes.

**Accuracy.** Relative error 2-3e-3 for W4V vs 5-6e-3 for W4A8. KL against the BF16 reference: W8A8 with the other
kernels 0.1123 (top-1 95.21%), the same as the W8 weight-only baseline (0.1124 / 94.92%).

### 3.2 MoE decode kernels (+5.5 ms without)

In the upstream path the MoE blocks take 8.3 ms of kernel time per step (figure in section 2). The branch's MoE
path takes three launches per layer:
1. **Fused router.** One kernel runs the gate GEMV and the int8 quantization of x. The last CTA to finish computes
   the softmax top-8 (an ordered key, lowest id on ties).
2. **gate_up.** One CTA per (route, block of 32 intermediate rows); the routes are the fast grid axis.
   - Routes that share an expert run back to back and hit in L2: 78.7 -> 68.3 µs, bitwise equal.
   - The shared expert runs as one extra route per token in the same launch: 143.8 -> 113.2 µs per layer in the
     bench.
   - The SwiGLU output is written already quantized to int8, so the down kernel reads it without a separate
     quantization launch.
3. **down.** One CTA per (token, 8 output rows). It sums the 8 routes and the gated shared expert in registers, with no
   atomics.

The MXFP4 weights are multiplied with int8 activations. Each E2M1 code pair is unpacked exactly with two `v_perm_b32`
lookups and a difference (`2·e2m1(c) = perm(T, c) − perm(T, c ^ 8)`), which replaces about 25 VALU operations per weight
word: 71.3 -> 62.9 µs, bitwise equal. Launch shapes were tuned on routing recorded from real requests.

**Accuracy.** A8 instead of A4 activations reduce the relative error from 0.201 to 0.018 and improve KL from 0.1169 to
0.1074 (top-1 94.97 -> 95.26%).

### 3.3 Hyper-connection kernel hc3 (+4.5 ms without)

Every block boundary mixes four 2048-wide residual streams:
- a 264 x 8192 projection produces the dynamic weights and a 256-wide low-rank vector;
- a 256 -> 8192 up projection and an element-wise mix update the streams.

Upstream this is two GEMMs and several element-wise kernels, about 78 times per step.

**Design.** hc3 does it in one launch with two phases and a grid barrier.
- **Phase A** combines the streams with the block output and quantizes each 32-group to int8. Each CTA then
  computes the split-K projection partial for its 512-wide K chunk and 16 output rows, and adds it with fp32 atomics
  into a double-buffered accumulator. The buffer parity comes from the barrier generation on the device, so any graph
  order is safe.
- **Grid barrier.** CTAs without a phase-B tile count themselves in and exit. Only the 128 tile CTAs wait for the
  generation flip.
- **Phase B.** Each tile rebuilds P from the accumulator and the RMS factors, applies the scaled SiLU and quantizes it
  in LDS. It then runs the W8A8 up GEMV, whose weights it loaded before phase A so their DRAM latency overlaps, and
  writes the mixed streams.

The grid fits exactly in the resident wave slots (238 VGPRs or fewer), which the barrier requires. With the confidence
cut, both phases skip rows past the kept prefix.

**Measured.** The kernel chain went 26.5 -> 23.3 µs at T=8 when the separate launches were merged, removing about 160
graph nodes per step. The arrive-and-exit barrier and the 512:16 chunking brought it to 20.5 µs (step -0.108 and
-0.061 ms, `levers.md`).

**Accuracy.** KL 0.1124 (top-1 95.21%). The only nondeterminism is the order of the fp32 atomic additions.

### 3.4 Speculative decoding: DFlash2 with a confidence cut (137.9 -> 258.1 tok/s)

DFlash2 drafts a whole 8-token block in one forward of a 5-layer drafter, conditioned on target taps. The branch runs
the drafter inside the same graph as the verify forward:

- **Candidates.** Scored against the first 131072 rows of the target's LM head (`TSW7_DVOCAB`). This is lossless for
  the output, since the verify uses the full vocabulary: 0% of English token ids and 3% of Chinese ids lie above it.
  Fused into one kernel each are:
  - the low-rank transition scorer (23.7 -> 7.1 µs, bitwise equal);
  - the walk tail;
  - the window publish.
- **Draft-confidence cut** (`TSW7_DCONF=0.25`). The drafter writes the running product of its pick probabilities, and
  the rows after it falls below 0.25 are marked as not worth verifying. Every row-parallel kernel of the verify
  forward reads that mask and skips the masked rows:
  - the MoE kernels skip their routes (MoE cost is linear in kept tokens);
  - hc3 runs both phases on the kept prefix only;
  - the W4 GEMVs take a 4-row path when 4 or fewer rows are kept;
  - QSA attention skips the masked rows.

  The cut threshold was swept from 0.15 to 0.4; 0.22-0.28 is flat.
- **Graph-resident bookkeeping.** Confidence write, mask build and accept clamp are three small Triton kernels
  (-0.126 ms), and the target taps are written straight into the drafter's input (`levers.md`).

**Measured.** Without the confidence cut the step grows by 2.354 ms; without the draft-side fusions by 0.491 ms.

**Accuracy.** Speculative decoding with greedy verify cannot change the output for a draft-side change; only
acceptance moves.

### 3.5 Dispatch cost and code residency (+2.1 ms without)

About 600 kernels per step make the command processor and cold code first-order costs:

- **Acquire drop.** The ROCm runtime puts an agent-scope memory acquire on every kernel packet, about 1 µs per
  dispatch. The branch compiles every Triton/Gluon kernel with a self-invalidate prologue (`buffer_gl0_inv;
  buffer_gl1_inv; s_dcache_inv`). A small rocprofiler-sdk tool library then drops the packet acquire only for kernels
  whose code starts with that prologue: graph floor 3.27 -> 2.28 µs per node. Kernels without the prologue (torch,
  hipBLASLt, blits) keep their acquire. A stress test shows 0 stale reads with the prologue, against 8e7 when the
  acquire is dropped without it.
- **Code warm.** The weights stream through L2 and MALL and evict kernel code, so each kernel waited for its own code
  from DRAM (out_proj 18.3 µs warm vs 29.2 µs in the model). Two fixes:
  - `TSW7_CODEWARM` prefetches the kernel's text with one scalar load per 128 B behind the invalidate: 29.2 -> 21.6 µs
    cold.
  - `TSW7_DLC=2` marks weight loads MALL no-allocate, so code and state stay resident.

### 3.6 Attention and linear-attention kernels (+1.2 and +1.1 ms without)

- **Gluon GDN verify.** One wave per (head, 16 value columns). The Gram matrix and the S·hᵀ products run on WMMA; the
  8x8 gate and decay math stays in registers; a forward substitution uses LDS broadcasts. The retained history keys
  run on WMMA with fp32 split into BF16 high and low parts.
  - Bench: 61-74 -> 12.3-12.6 µs; outputs within 1.6e-4 relative.
  - The causal conv of the verify window runs in the in_proj W4V epilogue, bitwise equal to the separate kernel.
- **QSA side.**
  - The DSA top-k selection runs in 3 histogram passes over L2 atomics: 16K 43.3 -> 29.3 µs, bitwise equal.
  - The drafter attention is one launch with K/V prefetch and a last-arriver merge: 31.8 -> 17.3 µs.
  - The attention output gate runs inside the QSA merge kernel.

### 3.7 Round-4 additions (-0.24 ms per step)

- **Fewer launches, bitwise equal.** The drafter's finishing conv joins the next residual + RMSNorm and two two-op
  drafter tails become one launch each (`TSW7_DCONV_FUSE`, `TSW7_GLUE2`); hc3 writes the DFlash tap row as a second
  output (`TSW7_TAP_HC3`); the select3 top-k writes the physical KV slots itself (`TSW7_SEL3_SLOTS`).
- **Sparse attention split count from the kept rows** (`TSW7_QSA_AS2=192`). After the confidence cut only 2-4 of the
  8 verify rows usually stay, which leaves 52-78 programs with long serial loops. The kernel now reads the kept-row
  count and picks the split count so that about 192 programs run: 38.8 -> 29.1 µs at 2 kept rows, 40.5 -> 34.7 at 3,
  42.8 -> 37.2 at 4.
- A/B (`runs/rfive.tsv`, `runs/asii.tsv`, 12 vs 12 each): step period 9.893 -> 9.702 ms for the launch removals plus a
  first two-level split switch, then 9.690 -> 9.637 ms for the kept-row rule above. Acceptance over 100 GSM8K
  questions per server is unchanged (4.710 vs 4.720 and 4.748 vs 4.741 tokens per step, `multi_prompt.md`).


### 3.8 Reusable techniques and a correctness lesson

Techniques in this branch that carry over to other decode kernels on RDNA3 (details in the sections above and the
optimization report):
- M=8 weight-streaming GEMVs (int4 with group scales, int8, MXFP4 x int8 activations) with a step-major weight layout,
  K split across waves and a single-pass LDS reduction in the epilogue; small epilogues (gated norm, depthwise conv +
  SiLU, SwiGLU) fused into the GEMV.
- MoE decode: routed and shared experts in one launch per projection, exact E2M1 unpacking with `v_perm`, a grid that
  follows the routed experts.
- Fused multi-phase kernels with a software grid barrier: CU mode, a residency check computed from the compiled kernel
  (VGPRs, LDS, wave slots) before launch, native no-return fp32 atomics, and a host watchdog instead of in-kernel ones.
- Dispatch cost: dropping the per-dispatch acquire fence when kernels invalidate their own caches, prefetching each
  kernel's own code, and MALL no-allocate loads for weight streams.
- Correctness tooling: a per-stage in-graph guard for debug runs, a host-side tripwire for production runs, and a
  static scan of compiled kernels.

The lesson (optimization report section 12): inline-asm TRANS instructions (`v_exp_f32`, `v_rcp_f32`, ...) on gfx11
must carry their own `s_waitcnt_depctr depctr_va_vdst(0)`, because LLVM cannot insert it for instructions it cannot
see. Without it a result can be read early, and whether that happens depends only on code placement, so a kernel can
pass every test and still fail rarely in the model after an unrelated edit.

## 4. Results

Headline, generated (`answers_wide.md`, `runs/answers/wide.tsv`): 10 frozen prompts per length, each sent once per
server, 3 servers per configuration; "refusals" counts answers that open with a refusal; the last column is the share
of answers whose first 64 tokens equal the upstream path's answer to the same prompt.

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

The refusals of the branch's flag sets are all one 4K prompt (seed 1), on every server. On 30 prompts per length
(`answers_wide30.md`, `answers_wide30b.md`, `answers_hard30.md`) the round-4 final set decodes at 260.4 tok/s (4K) and
259.2 tok/s (16K) on the final build (244.2 / 239.5 before the w4v epilogue and hc3 V=1061, 241.9 / 238.2 with HC3_ROUTE
only, 238.7 / 234.2 without HC3_ROUTE and DRAFT_NORM_GEMV, 237.0 / 236.5 on the WGP-mode build, 234.2 / 233.9 before W4V_SWIGLU and
GDN_CHAIN); refusals: branch 2/60
prompts (4K seed 1, 16K seed 22) vs upstream 1/60 (4K seed 19), different prompts, so they go both ways and are
first-token near-ties (below); the refusal gate against the upstream path passes.
The GDN in_proj conv epilogue, adopted after this measurement, shortens the step period 8.638 -> 8.528 ms
(`levers.md`, `gdn_conv_epi`); the 30-prompt numbers are re-measured with the next adopted step.

Two-prompt benchmark (seeds 0 and 1 per length), generated (`summary.md`, `comparison.md`); the 4K column is
superseded, the 16K column is valid:

| engine | 4K decode tok/s | 16K decode tok/s | measurement |
|---|---|---|---|
| tokenspeed upstream path (every TSW7 switch off) | 60.7 | 65.0 | 2 runs, client-side |
| tokenspeed, this branch, no speculative decoding | 137.9 | 136.9 | 2 runs, client-side |
| tokenspeed, this branch (round-2 final set) | 257.1 | 230.4 | 24 runs, client-side |
| tokenspeed, this branch (round-4 final set) | 266.6 | 236.8 | 24 runs, client-side |
| Strata b972053c4 | 204.1 | 206.9 | 3 requests, server-side |
| Crimson | 211.0 | 218.5 | 3 requests, server-side |
| Carnelian v2026.12.8 (best mode: iq4xs-mtp) | 163.4 | 156.4 | 3 requests, server-side |

- **Step time.** The round-4 final set averages 9.549 ms per replay over 24 runs (9.49-9.63); the round-2 set
  9.767 ms (9.67-9.83).
- **Accuracy gates.**
  - GSM8K (first 300 test problems, greedy): 288-290/300 in 5 runs of the round-4 final set and 288-289 in 5 runs of
    the round-2 set (`gsm_round4.txt`, `gsm_round2_final.txt`). The earlier configurations range 287-290 (`gsm_*.txt`).
  - Long-context retrieval: every benchmark request must quote three reference numbers planted in its prompt. All
    810 requests at 4K and all 810 at 16K pass (`summary.md`).
- **Method.**
  - Each run is one server process. The frozen English prompts at 4096 and 16384 tokens are sent twice each, with
    greedy decoding and 256 output tokens; decode speed is timed on the client.
  - A/B comparisons alternate arms on 3 GPUs (off, on, on, off). Decisions use the step time, because the 4K tok/s
    of a single run varies by about ±15%. Greedy decoding with fp32 atomics occasionally flips a near-tied token and
    changes the draft acceptance of the rest of the request.
  - The 24-run spread of the round-4 final set is 241.7-274.8 tok/s at 4K, while its replay time stays within
    9.49-9.63 ms.
  - The two-prompt benchmark sends two different frozen prompts per length (seeds 0 and 1). Every flag set of this
    branch answers the 4K seed-1 prompt with a refusal (the upstream path answers it), and the refusal drafts much
    better (about 3.0 against 2.5 tokens per step), so half of each two-prompt 4K number comes from that text and its
    wording moves with small numerical changes (the two round-4 pools, 266.6 and 257.4 tok/s at 4K, differ mainly in
    that prompt). The switch that flips it is TSW7_TOPK_TRITON (prefill MoE routing through an exact Triton top-k);
    with it on, other small numerical changes flip it as well, so it is a first-token near-tie, not a cache or state
    bug (`lab-notes.md`, `bench_round4.txt`).
  - The draft-confidence threshold of section 3.4 is fixed at 0.25 and is not tuned to the benchmark prompts.
  - The 4K and 16K numbers come from one prompt each. A change that is not bitwise identical can flip the first
    greedy token and move every run onto another, equally correct continuation with a different acceptance (round 4
    saw 4K tokens per step move by 6-14% this way). Such changes are also checked over 100 GSM8K questions on 3
    servers per arm (`tools/w7900d/bench/multi_prompt.py`).

## 5. Remaining headroom

- **Roofline gap.** A step reads about 3.2 GB of weights and state; at about 850 GB/s that is 3.7-4.0 ms, against
  9.6-9.7 ms measured.
- **MoE.** The MoE kernels are the largest gap: about 75 µs per layer against a roofline of about 37 µs (49%). In a
  cold benchmark, gate_up + down take 70.7 µs against a 41.9 µs gather-read floor.
- **hc3 and out_proj.** hc3 reaches about 21% of its byte roofline and the GDN out_proj 39%. Both are bound by serial
  latency, not bytes.
- **Dispatch.** About 600 kernels at a 2.3 µs floor and about 0.18 ms of eager work between replays remain.
- **Acceptance.** About 2.7 tokens per verify step; each extra 0.1 accepted drafts is worth about 4%.
