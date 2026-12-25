| lever | experiment | runs/arm | ms/step off -> on | delta ms | 4K tok/s off -> on | 16K tok/s off -> on | between-replay ms off -> on | step period ms off -> on | verdict |
|---|---|---|---|---|---|---|---|---|---|
| W4V: VOPD W4 GEMV for M=8 verify GEMMs | w4v | 6/6 | 10.980 -> 10.860 | -0.120 | 231.0 -> 223.0 | 207.4 -> 209.4 |  |  | kept |
| W4V_10K: also the 10240x2048 / 2048x10240 GEMMs | w4v_10k | 6/6 | 10.868 -> 10.850 | -0.018 | 228.6 -> 240.6 | 206.6 -> 210.1 |  |  | kept |
| W4V_ALLM: also M<8 (draft) GEMMs | w4v_allm | 6/6 | 10.862 -> 11.100 | +0.238 | 231.1 -> 229.5 | 208.8 -> 212.2 |  |  | dropped |
| MOE_QI=0: non-fused gate_up + separate activation quant | moe_qi | 6/6 | 10.840 -> 11.040 | +0.200 | 222.5 -> 223.0 | 213.9 -> 208.2 |  |  | dropped |
| TAPCOPY alone | tapcopy | 6/6 | 10.822 -> 10.817 | -0.005 | 222.4 -> 237.4 | 206.8 -> 206.5 |  |  | kept (bitwise, batched) |
| DVOCAB alone (first version, unsorted candidates) | hc_tm_vs_dvocab | 4/4 | 10.898 -> 10.607 | -0.291 | 220.2 -> 234.0 | 215.3 -> 211.0 |  |  | superseded |
| HC3_TM alone | hc_tm_vs_dvocab | 4/4 | 10.898 -> 10.633 | -0.265 | 220.2 -> 237.0 | 215.3 -> 213.9 |  |  | superseded |
| HC3_TM + DVOCAB (sorted merge) + TAPCOPY | hc_tm+dvocab+tapcopy | 6/6 | 10.867 -> 10.360 | -0.507 | 241.4 -> 224.8 | 209.7 -> 218.2 |  |  | kept |
| Draft-vocab remap to 40192 ids | dvocab_remap40k | 6/6 | 10.358 -> 10.195 | -0.163 | 224.8 -> 224.9 | 212.8 -> 207.8 |  |  | dropped |
| DCONF_FUSED: confidence bookkeeping in 3 Triton kernels | dconf_fused | 6/6 | 10.298 -> 10.172 | -0.126 | 249.5 -> 244.5 | 218.8 -> 226.2 |  |  | kept |
| QSA_GATE: output gate in the QSA merge kernel | qsa_gate | 6/6 | 10.145 -> 10.137 | -0.008 | 246.9 -> 250.5 | 220.6 -> 225.5 |  |  | kept |
| QI_CFG / DN_CFG: MoE launch shapes from real routing | moe_cfg | 6/6 | 10.137 -> 10.113 | -0.024 | 251.5 -> 246.1 | 221.9 -> 234.1 |  |  | kept |
| CONV_FUSE: GDN conv in the in_proj epilogue | conv_fuse | 6/6 | 10.097 -> 10.012 | -0.085 | 245.7 -> 247.0 | 227.2 -> 227.7 |  |  | kept |
| HC3_GS=2: grouped grid barrier in hc3 | hc3_gs2 | 6/6 | 9.987 -> 10.085 | +0.098 | 255.4 -> 257.2 | 230.0 -> 232.1 |  |  | dropped |
| HC3_GS=4: hc3 CTAs without a phase-B tile arrive and exit | hc3_gs4 | 6/6 | 9.993 -> 9.885 | -0.108 | 248.8 -> 244.8 | 217.1 -> 224.8 |  |  | kept |
| HC3_CKRB=512:16: half the hc3 phase-A atomics | hc3_ckrb_dnswap | 6/6 | 9.928 -> 9.867 | -0.061 | 241.8 -> 259.7 | 228.1 -> 228.9 |  |  | kept |
| MOE_DN_SWAP=0: token-slow down2s grid | hc3_ckrb_dnswap | 6/6 | 9.867 -> 10.057 | +0.190 | 259.7 -> 246.9 | 228.9 -> 225.2 |  |  | dropped |
| PLE_FILL + GDN_COMMIT_SPLIT1: eager work between replays | eager_trim | 6/6 | 9.852 -> 9.843 | -0.009 | 253.1 -> 252.5 | 223.4 -> 234.8 | 0.198 -> 0.183 |  | kept |
| SCORE2 + WALK_FUSE: DFlash2 selector and walk tail | drafter_fuse | 6/6 | 9.832 -> 9.790 | -0.042 | 247.3 -> 259.9 | 229.8 -> 237.2 | 0.187 -> 0.188 |  | kept |
| MOE_LIVEFIRST: live tokens' MoE CTAs first | moe_livefirst | 6/6 | 9.793 -> 10.328 | +0.535 | 251.2 -> 243.9 | 225.1 -> 217.7 | 0.190 -> 0.187 |  | dropped |
| PUBLISH_FUSE + REPEAT_FUSE: draft publish, first-layer repeat | glue_fuse | 6/6 | 9.808 -> 9.738 | -0.070 | 254.8 -> 257.2 | 233.5 -> 232.7 | 0.190 -> 0.188 |  | kept |
| DCONV_FUSE: drafter finish conv in the next residual + RMSNorm | dconv_fuse | 6/6 | 9.757 -> 9.757 | +0.000 | 249.3 -> 264.6 | 227.8 -> 234.4 | 0.190 -> 0.188 |  | dropped (no change) |
| DCONV_FUSE + GLUE2: plus two-op drafter tails | draft_overlap | 6/6 | 9.743 -> 9.803 | +0.060 | 253.9 -> 250.6 | 236.0 -> 232.5 | 0.183 -> 0.187 | 9.880 -> 9.873 | dropped (no change) |
| DFLASH_OVERLAP: draft tail on a second stream | draft_overlap | 6/6 | 9.803 -> 9.492 | -0.311 | 250.6 -> 238.3 | 232.5 -> 228.9 | 0.187 -> 0.720 | 9.873 -> 10.142 | dropped |
