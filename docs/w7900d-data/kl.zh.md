kl-ref-2k: KL of forced continuations (prefill path, no drafter) against the BF16 reference.

| 构建 | KL 均值 | top-1 一致率 | 来源 |
|---|---|---|---|
| 上游 tokenspeed（仅平台修复） | 0.1123 | 94.72% | `kl_upstream.txt` |
| 解码构建（+ MoE 网格修复，prefill 中逐位相同） | 0.1130 | 95.11% | `moe_pf_kl.txt` |
| MoE prefill 构建 | 0.0972 | 95.55% | `moe_pf_kl.txt` |
| w56：w57 + 已放弃的对齐 | 0.0969 | 95.60% | `kl_w56.txt` |
| w57（上一个构建） | 0.0939 | 95.31% | `kl_w57.txt` |
| 最终候选 | 0.0950 | 95.50% | `kl_final.txt` |

Prefill-path KL of the final candidate: 0.0950, against 0.1123 for upstream tokenspeed and 0.1130 for the decode build (15% and 16% lower); lower is closer to BF16.

Final candidate against w57: KL mean 0.0950 vs 0.0939, top-1 agreement 95.50% vs 95.31%.
