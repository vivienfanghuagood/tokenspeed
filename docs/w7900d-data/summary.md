| experiment | arm | runs | replay ms | decode 4K tok/s | decode 16K tok/s | accepted drafts/step (raw_acc) | between-replay ms |
|---|---|---|---|---|---|---|---|
| conv_fuse | off | 6 | 10.097 | 245.7 | 227.2 |  |  |
| conv_fuse | on | 6 | 10.012 | 247.0 | 227.7 |  |  |
| dconf_fused | off | 6 | 10.298 | 249.5 | 218.8 |  |  |
| dconf_fused | on | 6 | 10.172 | 244.5 | 226.2 |  |  |
| dconf_sweep1 | 0.2 | 4 |  | 214.4 | 209.9 | 1.76 |  |
| dconf_sweep1 | 0.3 | 4 |  | 233.2 | 219.3 | 1.79 |  |
| dconf_sweep1 | 0.4 | 4 |  | 223.2 | 206.0 | 1.75 |  |
| dconf_sweep2 | 0.25 | 4 | 10.422 | 241.7 | 220.9 | 1.74 |  |
| dconf_sweep2 | 0.3 | 4 | 10.348 | 237.1 | 215.7 | 1.75 |  |
| dconf_sweep2 | 0.35 | 4 | 10.242 | 237.5 | 212.5 | 1.74 |  |
| dconf_sweep3 | 0.15 | 4 | 10.820 | 236.0 | 215.6 | 1.76 |  |
| dconf_sweep3 | 0.2 | 4 | 10.645 | 240.9 | 218.3 | 1.80 |  |
| dconf_sweep3 | 0.25 | 4 | 10.607 | 247.1 | 217.2 | 1.76 |  |
| dconf_sweep4_partial | 0.22 | 4 |  | 249.8 | 227.9 |  |  |
| dconf_sweep4_partial | 0.25 | 3 |  | 247.4 | 231.0 |  |  |
| dconf_sweep4_partial | 0.28 | 3 |  | 249.2 | 226.4 |  |  |
| drafter_fuse | a | 6 | 9.832 | 247.3 | 229.8 |  | 0.187 |
| drafter_fuse | b | 6 | 9.790 | 259.9 | 237.2 |  | 0.188 |
| dvocab_remap40k | off | 6 | 10.358 | 224.8 | 212.8 | 1.74 |  |
| dvocab_remap40k | on | 6 | 10.195 | 224.9 | 207.8 | 1.70 |  |
| eager_trim | a | 6 | 9.852 | 253.1 | 223.4 |  | 0.198 |
| eager_trim | b | 6 | 9.843 | 252.5 | 234.8 |  | 0.183 |
| final1 | a | 3 | 10.153 | 266.0 | 226.6 |  |  |
| final1 | b | 3 | 10.113 | 238.8 | 226.3 |  |  |
| final1 | c | 3 | 10.120 | 236.4 | 223.8 |  |  |
| final2 | a | 3 | 9.990 | 232.4 | 228.5 |  |  |
| final2 | b | 3 | 9.997 | 257.3 | 223.7 |  |  |
| final2 | c | 3 | 10.027 | 253.1 | 225.6 |  |  |
| final_round2 | f | 24 | 9.767 | 257.1 | 230.4 |  | 0.189 |
| fresh_vs_measured | fresh | 9 | 10.438 | 249.3 | 227.0 |  |  |
| fresh_vs_measured | meas | 6 | 9.975 | 251.7 | 224.5 |  |  |
| glue_fuse | a | 6 | 9.808 | 254.8 | 233.5 |  | 0.190 |
| glue_fuse | b | 6 | 9.738 | 257.2 | 232.7 |  | 0.188 |
| hc3_ckrb_dnswap | a | 6 | 9.928 | 241.8 | 228.1 |  |  |
| hc3_ckrb_dnswap | b | 6 | 9.867 | 259.7 | 228.9 |  |  |
| hc3_ckrb_dnswap | c | 6 | 10.057 | 246.9 | 225.2 |  |  |
| hc3_gs2 | off | 6 | 9.987 | 255.4 | 230.0 |  |  |
| hc3_gs2 | on | 6 | 10.085 | 257.2 | 232.1 |  |  |
| hc3_gs4 | off | 6 | 9.993 | 248.8 | 217.1 |  |  |
| hc3_gs4 | on | 6 | 9.885 | 244.8 | 224.8 |  |  |
| hc_tm+dvocab+tapcopy | off | 6 | 10.867 | 241.4 | 209.7 | 1.74 |  |
| hc_tm+dvocab+tapcopy | on | 6 | 10.360 | 224.8 | 218.2 | 1.75 |  |
| hc_tm_vs_dvocab | base | 4 | 10.898 | 220.2 | 215.3 | 1.79 |  |
| hc_tm_vs_dvocab | dv | 4 | 10.607 | 234.0 | 211.0 | 1.74 |  |
| hc_tm_vs_dvocab | hc | 4 | 10.633 | 237.0 | 213.9 | 1.77 |  |
| moe_cfg | off | 6 | 10.137 | 251.5 | 221.9 |  |  |
| moe_cfg | on | 6 | 10.113 | 246.1 | 234.1 |  |  |
| moe_livefirst | a | 6 | 9.793 | 251.2 | 225.1 |  | 0.190 |
| moe_livefirst | b | 6 | 10.328 | 243.9 | 217.7 |  | 0.187 |
| moe_qi | off | 6 | 10.840 | 222.5 | 213.9 | 1.77 |  |
| moe_qi | on | 6 | 11.040 | 223.0 | 208.2 | 1.77 |  |
| production_nostats | a | 3 | 10.263 | 247.7 | 219.1 |  |  |
| production_nostats | b | 3 | 10.287 | 251.4 | 218.7 |  |  |
| qsa_gate | off | 6 | 10.145 | 246.9 | 220.6 |  |  |
| qsa_gate | on | 6 | 10.137 | 250.5 | 225.5 |  |  |
| tapcopy | off | 6 | 10.822 | 222.4 | 206.8 | 1.75 |  |
| tapcopy | on | 6 | 10.817 | 237.4 | 206.5 | 1.78 |  |
| w4v | off | 6 | 10.980 | 231.0 | 207.4 | 1.78 |  |
| w4v | on | 6 | 10.860 | 223.0 | 209.4 | 1.78 |  |
| w4v_10k | off | 6 | 10.868 | 228.6 | 206.6 | 1.76 |  |
| w4v_10k | on | 6 | 10.850 | 240.6 | 210.1 | 1.75 |  |
| w4v_allm | off | 6 | 10.862 | 231.1 | 208.8 | 1.77 |  |
| w4v_allm | on | 6 | 11.100 | 229.5 | 212.2 | 1.76 |  |

| pooled set | runs | replay ms (min-max of runs) | decode 4K tok/s (min-max of runs) | decode 16K tok/s |
|---|---|---|---|---|
| final_config | 24 | 10.001 (9.93-10.05) | 249.4 (207.7-279.7) | 228.0 |
| start_of_day(W4V off) | 6 | 10.980 (10.95-11.04) | 231.0 (220.3-246.3) | 207.4 |
| round2_final | 24 | 9.767 (9.67-9.83) | 257.1 (234.3-277.3) | 230.4 |

| retrieval check | requests | pass |
|---|---|---|
| 4K prompts, all experiments | 682 | 682 |
| 16K prompts, all experiments | 682 | 682 |
