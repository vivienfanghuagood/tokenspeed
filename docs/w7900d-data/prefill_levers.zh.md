Prefill A/B experiments (`runs/prefill/moe_grid.tsv`, `moe_pf.tsv`, `qsa_pf.tsv`, `gdn_pf.tsv` in table order; arms a = off, b = on, alternating server starts). TTFT a -> b is the median over requests; the paired columns average each prompt over its runs first, then take the mean over prompts of b - a with a paired t.

| 改动 | 服务数 a/b | 每个长度的提示词数 | 4K TTFT s a -> b | 16K TTFT s a -> b | 4K 端到端 s a -> b (t) | 16K 端到端 s a -> b (t) | 4K 解码 tok/s a -> b (t) | 16K 解码 tok/s a -> b (t) |
|---|---|---|---|---|---|---|---|---|
| MoE prefill 网格 x8 | 8/8 | 2 | 1.606 -> 1.240 | 6.247 -> 4.876 | 2.356 -> 2.093 (-1.7) | 7.209 -> 6.100 (-4.5) | 296.7 -> 300.3 (+0.6) | 266.7 -> 269.3 (+0.3) |
| MoE prefill kernel，在网格修复之上 | 3/3 | 30 | 1.243 -> 0.798 | 4.885 -> 3.248 | 2.214 -> 1.779 (-12.7) | 5.837 -> 4.247 (-60.9) | 265.0 -> 262.0 (-0.5) | 264.2 -> 258.6 (-1.2) |
| QSA prefill kernel，单独加在网格修复构建上 | 3/3 | 30 | 1.238 -> 1.116 | 4.872 -> 4.507 | 2.203 -> 2.075 (-4.8) | 5.875 -> 5.484 (-8.1) | 267.4 -> 269.0 (+0.3) | 263.3 -> 260.7 (-0.5) |
| GDN prefill kernel，单独加在网格修复构建上 | 3/3 | 30 | 1.237 -> 1.164 | 4.873 -> 4.524 | 2.211 -> 2.152 (-2.6) | 5.823 -> 5.434 (-11.4) | 265.0 -> 262.6 (-0.7) | 263.5 -> 266.3 (+0.5) |
