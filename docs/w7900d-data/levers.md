| lever | experiment | runs/arm | ms/step off -> on | delta ms | 4K tok/s off -> on | 16K tok/s off -> on | verdict |
|---|---|---|---|---|---|---|---|
| W4V: VOPD W4 GEMV for M=8 verify GEMMs | w4v | 6/6 | 10.980 -> 10.860 | -0.120 | 231.0 -> 223.0 | 207.4 -> 209.4 | kept |
| W4V_10K: also the 10240x2048 / 2048x10240 GEMMs | w4v_10k | 6/6 | 10.868 -> 10.850 | -0.018 | 228.6 -> 240.6 | 206.6 -> 210.1 | kept |
| W4V_ALLM: also M<8 (draft) GEMMs | w4v_allm | 6/6 | 10.862 -> 11.100 | +0.238 | 231.1 -> 229.5 | 208.8 -> 212.2 | dropped |
| MOE_QI=0: non-fused gate_up + separate activation quant | moe_qi | 6/6 | 10.840 -> 11.040 | +0.200 | 222.5 -> 223.0 | 213.9 -> 208.2 | dropped |
| TAPCOPY alone | tapcopy | 6/6 | 10.822 -> 10.817 | -0.005 | 222.4 -> 237.4 | 206.8 -> 206.5 | kept (bitwise, batched) |
| DVOCAB alone (first version, unsorted candidates) | hc_tm_vs_dvocab | 4/4 | 10.898 -> 10.607 | -0.291 | 220.2 -> 234.0 | 215.3 -> 211.0 | superseded |
| HC3_TM alone | hc_tm_vs_dvocab | 4/4 | 10.898 -> 10.633 | -0.265 | 220.2 -> 237.0 | 215.3 -> 213.9 | superseded |
| HC3_TM + DVOCAB (sorted merge) + TAPCOPY | hc_tm+dvocab+tapcopy | 6/6 | 10.867 -> 10.360 | -0.507 | 241.4 -> 224.8 | 209.7 -> 218.2 | kept |
| Draft-vocab remap to 40192 ids | dvocab_remap40k | 6/6 | 10.358 -> 10.195 | -0.163 | 224.8 -> 224.9 | 212.8 -> 207.8 | dropped |
| DCONF_FUSED: confidence bookkeeping in 3 Triton kernels | dconf_fused | 6/6 | 10.298 -> 10.172 | -0.126 | 249.5 -> 244.5 | 218.8 -> 226.2 | kept |
| QSA_GATE: output gate in the QSA merge kernel | qsa_gate | 6/6 | 10.145 -> 10.137 | -0.008 | 246.9 -> 250.5 | 220.6 -> 225.5 | kept |
| QI_CFG / DN_CFG: MoE launch shapes from real routing | moe_cfg | 6/6 | 10.137 -> 10.113 | -0.024 | 251.5 -> 246.1 | 221.9 -> 234.1 | kept |
| CONV_FUSE: GDN conv in the in_proj epilogue | conv_fuse | 6/6 | 10.097 -> 10.012 | -0.085 | 245.7 -> 247.0 | 227.2 -> 227.7 | kept |
| HC3_GS=2: grouped grid barrier in hc3 | hc3_gs2 | 6/6 | 9.987 -> 10.085 | +0.098 | 255.4 -> 257.2 | 230.0 -> 232.1 | dropped |
