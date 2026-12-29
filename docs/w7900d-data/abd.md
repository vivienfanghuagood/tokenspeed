Diverse-set A/B on the gate cards (`runs/divset/abd.tsv`): arms in ABCCBA order on each of 3 GPUs, so 6 server runs per arm. Headline per run = mean of the 5 per-task median decodes; the table gives the mean over runs, the range, and the mean of the per-request tokens/step.

| arm | build | runs | 4K decode tok/s (min-max) | 16K decode tok/s (min-max) | spread of runs 4K / 16K | vs w57 4K / 16K | tokens/step 4K / 16K |
|---|---|---|---|---|---|---|---|
| w57 | w57 (previous build) | 6 | 354.7 (349.7-358.2) | 352.8 (343.7-360.2) | 2.4% / 4.8% | +0.0% / +0.0% | 3.68 / 3.67 |
| w61 | final candidate | 6 | 359.0 (358.4-359.3) | 346.5 (346.4-346.6) | 0.3% / 0.1% | +1.2% / -1.8% | 3.71 / 3.65 |
| w61nd | final candidate without the deterministic hc3 reduction | 6 | 364.1 (357.5-371.6) | 349.2 (341.6-354.5) | 3.9% / 3.8% | +2.7% / -1.0% | 3.70 / 3.63 |
