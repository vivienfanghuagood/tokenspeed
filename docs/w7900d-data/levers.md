| lever | experiment | runs/arm | ms/step off -> on | delta ms | 4K tok/s off -> on | 16K tok/s off -> on | between-replay ms off -> on | step period ms off -> on | tokens/step 4K off -> on | verdict |
|---|---|---|---|---|---|---|---|---|---|---|
| W4V: VOPD W4 GEMV for M=8 verify GEMMs | w4v | 6/6 | 10.980 -> 10.860 | -0.120 | 231.0 -> 223.0 | 207.4 -> 209.4 |  |  |  | kept |
| W4V_10K: also the 10240x2048 / 2048x10240 GEMMs | w4v_10k | 6/6 | 10.868 -> 10.850 | -0.018 | 228.6 -> 240.6 | 206.6 -> 210.1 |  |  |  | kept |
| W4V_ALLM: also M<8 (draft) GEMMs | w4v_allm | 6/6 | 10.862 -> 11.100 | +0.238 | 231.1 -> 229.5 | 208.8 -> 212.2 |  |  |  | dropped |
| MOE_QI=0: non-fused gate_up + separate activation quant | moe_qi | 6/6 | 10.840 -> 11.040 | +0.200 | 222.5 -> 223.0 | 213.9 -> 208.2 |  |  |  | dropped |
| TAPCOPY alone | tapcopy | 6/6 | 10.822 -> 10.817 | -0.005 | 222.4 -> 237.4 | 206.8 -> 206.5 |  |  |  | kept (bitwise, batched) |
| DVOCAB alone (first version, unsorted candidates) | hc_tm_vs_dvocab | 4/4 | 10.898 -> 10.607 | -0.291 | 220.2 -> 234.0 | 215.3 -> 211.0 |  |  |  | superseded |
| HC3_TM alone | hc_tm_vs_dvocab | 4/4 | 10.898 -> 10.633 | -0.265 | 220.2 -> 237.0 | 215.3 -> 213.9 |  |  |  | superseded |
| HC3_TM + DVOCAB (sorted merge) + TAPCOPY | hc_tm+dvocab+tapcopy | 6/6 | 10.867 -> 10.360 | -0.507 | 241.4 -> 224.8 | 209.7 -> 218.2 |  |  |  | kept |
| Draft-vocab remap to 40192 ids | dvocab_remap40k | 6/6 | 10.358 -> 10.195 | -0.163 | 224.8 -> 224.9 | 212.8 -> 207.8 |  |  |  | dropped |
| DCONF_FUSED: confidence bookkeeping in 3 Triton kernels | dconf_fused | 6/6 | 10.298 -> 10.172 | -0.126 | 249.5 -> 244.5 | 218.8 -> 226.2 |  |  |  | kept |
| QSA_GATE: output gate in the QSA merge kernel | qsa_gate | 6/6 | 10.145 -> 10.137 | -0.008 | 246.9 -> 250.5 | 220.6 -> 225.5 |  |  |  | kept |
| QI_CFG / DN_CFG: MoE launch shapes from real routing | moe_cfg | 6/6 | 10.137 -> 10.113 | -0.024 | 251.5 -> 246.1 | 221.9 -> 234.1 |  |  |  | kept |
| CONV_FUSE: GDN conv in the in_proj epilogue | conv_fuse | 6/6 | 10.097 -> 10.012 | -0.085 | 245.7 -> 247.0 | 227.2 -> 227.7 |  |  |  | kept |
| HC3_GS=2: grouped grid barrier in hc3 | hc3_gs2 | 6/6 | 9.987 -> 10.085 | +0.098 | 255.4 -> 257.2 | 230.0 -> 232.1 |  |  |  | dropped |
| HC3_GS=4: hc3 CTAs without a phase-B tile arrive and exit | hc3_gs4 | 6/6 | 9.993 -> 9.885 | -0.108 | 248.8 -> 244.8 | 217.1 -> 224.8 |  |  |  | kept |
| HC3_CKRB=512:16: half the hc3 phase-A atomics | hc3_ckrb_dnswap | 6/6 | 9.928 -> 9.867 | -0.061 | 241.8 -> 259.7 | 228.1 -> 228.9 |  |  |  | kept |
| MOE_DN_SWAP=0: token-slow down2s grid | hc3_ckrb_dnswap | 6/6 | 9.867 -> 10.057 | +0.190 | 259.7 -> 246.9 | 228.9 -> 225.2 |  |  |  | dropped |
| PLE_FILL + GDN_COMMIT_SPLIT1: eager work between replays | eager_trim | 6/6 | 9.852 -> 9.843 | -0.009 | 253.1 -> 252.5 | 223.4 -> 234.8 | 0.198 -> 0.183 |  |  | kept |
| SCORE2 + WALK_FUSE: DFlash2 selector and walk tail | drafter_fuse | 6/6 | 9.832 -> 9.790 | -0.042 | 247.3 -> 259.9 | 229.8 -> 237.2 | 0.187 -> 0.188 |  |  | kept |
| MOE_LIVEFIRST: live tokens' MoE CTAs first | moe_livefirst | 6/6 | 9.793 -> 10.328 | +0.535 | 251.2 -> 243.9 | 225.1 -> 217.7 | 0.190 -> 0.187 |  |  | dropped |
| PUBLISH_FUSE + REPEAT_FUSE: draft publish, first-layer repeat | glue_fuse | 6/6 | 9.808 -> 9.738 | -0.070 | 254.8 -> 257.2 | 233.5 -> 232.7 | 0.190 -> 0.188 |  |  | kept |
| DCONV_FUSE: drafter finish conv in the next residual + RMSNorm | dconv_fuse | 6/6 | 9.757 -> 9.757 | +0.000 | 249.3 -> 264.6 | 227.8 -> 234.4 | 0.190 -> 0.188 |  |  | dropped (no change) |
| DCONV_FUSE + GLUE2: plus two-op drafter tails | draft_overlap | 6/6 | 9.743 -> 9.803 | +0.060 | 253.9 -> 250.6 | 236.0 -> 232.5 | 0.183 -> 0.187 | 9.880 -> 9.873 |  | dropped (no change) |
| DFLASH_OVERLAP: draft tail on a second stream | draft_overlap | 6/6 | 9.803 -> 9.492 | -0.311 | 250.6 -> 238.3 | 232.5 -> 228.9 | 0.187 -> 0.720 | 9.873 -> 10.142 |  | dropped |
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
| W4V_SWIGLU: SwiGLU epilogue in the drafter gate_up GEMV (on the round-4 final set) | swig | 12/12 | 9.545 -> 9.519 | -0.026 | 260.7 -> 256.1 | 238.9 -> 242.1 | 0.190 -> 0.187 | 9.642 -> 9.618 | 2.661 -> 2.659 | kept (bitwise equal) |
| GDN_CHAIN: gated RMSNorm inside the w4v out_proj (norm phase, grid barrier, GEMV) | gdnchain | 12/12 | 9.550 -> 9.440 | -0.110 | 257.5 -> 259.7 | 240.2 -> 240.3 | 0.188 -> 0.187 | 9.625 -> 9.536 | 2.634 -> 2.646 | kept (bitwise equal) |
| DRAFT_NORM_GEMV: drafter residual + RMSNorm inside the next w8a8f GEMV | dnorm | 12/12 | 9.434 -> 9.402 | -0.032 | 260.8 -> 264.6 | 244.9 -> 238.8 | 0.188 -> 0.187 | 9.532 -> 9.508 | 2.636 -> 2.656 | cleared by the bisect (180 requests, no invalid token); off until re-measured |
| HC3_ROUTE: MoE router (GEMV, A8 quantize, top-k) as extra phases of the pre-MLP hc3 | hcroute | 12/12 | 9.449 -> 9.234 | -0.215 | 250.2 -> 267.1 | 238.0 -> 243.8 | 0.188 -> 0.189 | 9.545 -> 9.325 | 2.570 -> 2.644 | WGP-mode build; exposed the invalid tokens (warm pass), reworked |
| HC3_ROUTE (router CTAs idle during phase B) on the CU-mode build | hcroute_cu | 8/8 | 9.429 -> 9.268 | -0.161 | 259.6 -> 264.2 | 241.4 -> 248.2 | 0.190 -> 0.190 | 9.537 -> 9.387 | 2.635 -> 2.671 | kept (gate 180, guard 3x60, GSM 291) |
| DRAFT_NORM_GEMV on the CU-mode build with HC3_ROUTE | dnorm_cu | 20/20 | 9.283 -> 9.247 | -0.036 | 260.6 -> 261.2 | 243.6 -> 246.3 | 0.190 -> 0.190 | 9.390 -> 9.344 | 2.623 -> 2.609 | kept (2 gates of 180, GSM 291; 20 vs 20, t 4.1) |
| w4v: layout 1 for N=2048 and a single-pass epilogue (bitwise equal) | w4v_epi | 8/8 | 9.215 -> 8.936 | -0.279 | 268.9 -> 272.6 | 246.0 -> 252.7 | 0.190 -> 0.190 | 9.320 -> 9.044 | 2.697 -> 2.647 | kept (gate 180, guard 3x60, in-model bitwise check) |
| hc3 V=1061: native fp32 atomics, one-atomic barrier, lean phase B (<= 1 bf16 ulp) | hc3v1061 | 8/8 | 8.941 -> 8.512 | -0.429 | 273.1 -> 277.8 | 255.5 -> 264.6 | 0.190 -> 0.190 | 9.046 -> 8.635 | 2.632 -> 2.606 | kept (gate 180, guard 3x60, full GSM8K paired: 12 vs 8) |
| GDN in_proj: the conv epilogue in one LDS window (bitwise equal) | gdn_conv_epi | 8/8 | 8.527 -> 8.414 | -0.113 | 290.9 -> 288.0 | 261.9 -> 266.0 | 0.190 -> 0.190 | 8.638 -> 8.528 | 2.674 -> 2.659 | kept (gate 180, guard 3x60, full GSM8K x3, problem-547 replay; see lab notes) |
| TSW7_TRIPWIRE host-side degenerate-decode tripwire (no GPU work) | tripwire | 8/8 | 8.379 -> 8.379 | +0.000 | 292.2 -> 294.4 | 260.5 -> 265.3 | 0.190 -> 0.190 | 8.519 -> 8.513 | 2.684 -> 2.680 | kept (no cost; logging only) |
| hc3 router form without the code warm-up prologue (V bit 65536) | hc3_rt_nocw | 8/8 | 8.380 -> 8.470 | +0.090 | 291.1 -> 287.2 | 261.4 -> 261.6 | 0.190 -> 0.190 | 8.505 -> 8.593 | 2.652 -> 2.646 | rejected (slower) |
| w4v pipelined K loop, activation prefetch, LM-head peel (bitwise in isolation) | w4v_pipe | 8/8 | 8.389 -> 8.339 | -0.050 | 289.1 -> 291.1 | 272.7 -> 267.3 | 0.190 -> 0.190 | 8.516 -> 8.473 | 2.654 -> 2.665 | rejected (on the build with the hc3 wait: correct, but pooled 16 vs 16 A/B t 2.98; the 12-27 GSM8K failure was the hc3 TRANS hazard) |
| w4v pipelined K loop on the build with the hc3 wait (16 vs 16, GPU 2) | w4v_pipe_b | 16/16 | 8.439 -> 8.384 | -0.055 | 290.0 -> 289.7 | 265.6 -> 265.1 | 0.190 -> 0.190 | 8.564 -> 8.522 | 2.688 -> 2.655 | rejected (t 2.98) |
| QSA_LAT: QSA split attention with fewer dependent loads, merge vectorized (P=384; <= 2 bf16 ulp), GPU 2 | qsa_lat | 8/8 | 8.480 -> 8.380 | -0.100 | 281.4 -> 303.2 | 263.7 -> 269.1 | 0.190 -> 0.190 | 8.570 -> 8.511 | 2.618 -> 2.719 | kept (with qsa_lat_b; gate 180, guard 3x60, full GSM8K x4 vs x4 sign test p 0.62) |
| QSA_LAT, second A/B on GPUs 0/1 | qsa_lat_b | 8/8 | 8.376 -> 8.326 | -0.050 | 285.9 -> 305.1 | 266.1 -> 267.5 | 0.190 -> 0.190 | 8.512 -> 8.451 | 2.655 -> 2.709 | kept (see qsa_lat) |
| MoE prefill persistent grid x8 (TSW7_MOE_GRID_MULT=8; prefill only, outputs unchanged) | moe_grid | 8/8 | 8.352 -> 8.341 | -0.011 | 296.7 -> 300.3 | 266.7 -> 269.3 | 0.190 -> 0.190 | 8.480 -> 8.468 | 2.662 -> 2.687 | kept (TTFT 4K 1.605 -> 1.240 s, 16K 6.25 -> 5.15 s: moe_grid_ttft.tsv; gate 180, GSM8K) |
