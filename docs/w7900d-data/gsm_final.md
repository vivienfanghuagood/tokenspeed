Full GSM8K test set (1319 problems, greedy, thinking off, one request at a time; `runs/gsmfull_*.jsonl`) and 8-shot GSM8K over all 1319 problems (prompts above 1600 tokens, so every prefill runs the prefill kernels; `runs/gsm8shot_*.jsonl`).

| build | runs | correct per run |
|---|---|---|
| upstream tokenspeed (platform fix only) | 1 | 1250 |
| decode build | 4 | 1273, 1265, 1273, 1267 |
| decode build + sparse-attention load change (and + MoE grid x8, bitwise equal), one base | 6 | 1266, 1262, 1269, 1272, 1262, 1273 |
| MoE-prefill build | 3 | 1260, 1261, 1264 |
| w56: w57 + the dropped alignment | 3 | 1269, 1259, 1260 |
| w57 (previous build) | 3 | 1272, 1267, 1267 |
| final candidate | 3 | 1261, 1261, 1261 |

Per-problem comparison of the final candidate (share of its runs correct per problem) against each earlier build; two-sided sign test over the problems where the shares differ:

| final candidate vs | final higher | final lower | sign test p |
|---|---|---|---|
| upstream tokenspeed (platform fix only) | 30 | 19 | 0.15 |
| decode build | 32 | 31 | 1.00 |
| decode build + sparse-attention load change (and + MoE grid x8, bitwise equal), one base | 47 | 32 | 0.11 |
| MoE-prefill build | 43 | 26 | 0.05 |
| w56: w57 + the dropped alignment | 45 | 29 | 0.08 |
| w57 (previous build) | 28 | 29 | 1.00 |

| 8-shot run | build | correct |
|---|---|---|
| gsm8shot_fsw53 | grid-fix build (before the MoE prefill kernel) | 1231/1319 |
| gsm8shot_fsw54 | MoE-prefill build | 1241/1319 |
| gsm8shot_fsw56 | w56: w57 + the dropped alignment | 1243/1319 |
| gsm8shot_fsw57 | w57 (previous build) | 1236/1319 |
| gsm8shot_fsw61 | final candidate | 1239/1319 |

8-shot, final vs grid-fix build: 35 problems only the final solves, 27 only the base; exact McNemar p = 0.37.

| final candidate run vs w57 run | only final correct | only w57 correct | exact McNemar p |
|---|---|---|---|
| gsmfull_w61f0 vs gsmfull_w57f0 | 12 | 23 | 0.090 |
| gsmfull_w61f1 vs gsmfull_w57f1 | 15 | 21 | 0.405 |
| gsmfull_w61f3 vs gsmfull_w57f3 | 14 | 20 | 0.392 |

Final candidate (gsmfull_w61f0) vs upstream tokenspeed (gsmfull_up156, every TSW7 switch off, DFlash2, same script): 1261 vs 1250/1319; only the final correct 30, only upstream correct 19; exact McNemar p = 0.152.

The final candidate's three full runs are identical problem by problem.
