Full GSM8K test set (1319 problems, greedy, thinking off, one request at a time; `runs/gsmfull_*.jsonl`) and 8-shot GSM8K over all 1319 problems (prompts above 1600 tokens, so every prefill runs the prefill kernels; `runs/gsm8shot_*.jsonl`).

| build | runs | correct per run |
|---|---|---|
| 上游 tokenspeed（仅平台修复） | 1 | 1250 |
| 解码构建 | 4 | 1273, 1265, 1273, 1267 |
| 解码构建 + 稀疏注意力 load 改动（以及逐位相同的 MoE 网格 x8），合为一个基线 | 6 | 1266, 1262, 1269, 1272, 1262, 1273 |
| MoE prefill 构建 | 3 | 1260, 1261, 1264 |
| w56：w57 + 已放弃的对齐 | 3 | 1269, 1259, 1260 |
| w57（上一个构建） | 3 | 1272, 1267, 1267 |
| 最终候选 | 3 | 1261, 1261, 1261 |

Per-problem comparison of the final candidate (share of its runs correct per problem) against each earlier build; two-sided sign test over the problems where the shares differ:

| 最终候选对比 | 最终候选更好 | 最终候选更差 | 符号检验 p |
|---|---|---|---|
| 上游 tokenspeed（仅平台修复） | 30 | 19 | 0.15 |
| 解码构建 | 32 | 31 | 1.00 |
| 解码构建 + 稀疏注意力 load 改动（以及逐位相同的 MoE 网格 x8），合为一个基线 | 47 | 32 | 0.11 |
| MoE prefill 构建 | 43 | 26 | 0.05 |
| w56：w57 + 已放弃的对齐 | 45 | 29 | 0.08 |
| w57（上一个构建） | 28 | 29 | 1.00 |

| 8-shot run | build | correct |
|---|---|---|
| gsm8shot_fsw53 | grid-fix build (before the MoE prefill kernel) | 1231/1319 |
| gsm8shot_fsw54 | MoE prefill 构建 | 1241/1319 |
| gsm8shot_fsw56 | w56：w57 + 已放弃的对齐 | 1243/1319 |
| gsm8shot_fsw57 | w57（上一个构建） | 1236/1319 |
| gsm8shot_fsw61 | 最终候选 | 1239/1319 |

8-shot, final vs grid-fix build: 35 problems only the final solves, 27 only the base; exact McNemar p = 0.37.

| 最终候选的运行对 w57 的运行 | 只有最终候选答对 | 只有 w57 答对 | 精确 McNemar p |
|---|---|---|---|
| gsmfull_w61f0 vs gsmfull_w57f0 | 12 | 23 | 0.090 |
| gsmfull_w61f1 vs gsmfull_w57f1 | 15 | 21 | 0.405 |
| gsmfull_w61f3 vs gsmfull_w57f3 | 14 | 20 | 0.392 |

Final candidate (gsmfull_w61f0) vs upstream tokenspeed (gsmfull_up156, every TSW7 switch off, DFlash2, same script): 1261 vs 1250/1319; only the final correct 30, only upstream correct 19; exact McNemar p = 0.152.

The final candidate's three full runs are identical problem by problem.
