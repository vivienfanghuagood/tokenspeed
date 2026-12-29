Diverse-set A/B on the gate cards (`runs/divset/abd.tsv`): arms in ABCCBA order on each of 3 GPUs, so 6 server runs per arm. Headline per run = mean of the 5 per-task median decodes; the table gives the mean over runs, the range, and the mean of the per-request tokens/step.

| 臂 | 构建 | 运行次数 | 4K 解码 tok/s（最小-最大） | 16K 解码 tok/s（最小-最大） | 各次运行的波动 4K / 16K | 相对 w57 4K / 16K | 每步 token 4K / 16K |
|---|---|---|---|---|---|---|---|
| w57 | w57（上一个构建） | 6 | 354.7 (349.7-358.2) | 352.8 (343.7-360.2) | 2.4% / 4.8% | +0.0% / +0.0% | 3.68 / 3.67 |
| w61 | 最终候选 | 6 | 359.0 (358.4-359.3) | 346.5 (346.4-346.6) | 0.3% / 0.1% | +1.2% / -1.8% | 3.71 / 3.65 |
| w61nd | 最终候选，不开确定性 hc3 归约 | 6 | 364.1 (357.5-371.6) | 349.2 (341.6-354.5) | 3.9% / 3.8% | +2.7% / -1.0% | 3.70 / 3.63 |
