kl-ref-2k: KL of forced continuations (prefill path, no drafter) against the BF16 reference.

| build | KL mean | top-1 agreement | source |
|---|---|---|---|
| upstream tokenspeed (platform fix only) | 0.1123 | 94.72% | `kl_upstream.txt` |
| decode build (+ MoE grid fix, bitwise equal in prefill) | 0.1130 | 95.11% | `moe_pf_kl.txt` |
| MoE-prefill build | 0.0972 | 95.55% | `moe_pf_kl.txt` |
| w56: w57 + the dropped alignment | 0.0969 | 95.60% | `kl_w56.txt` |
| w57 (previous build) | 0.0939 | 95.31% | `kl_w57.txt` |
| final candidate | 0.0950 | 95.50% | `kl_final.txt` |

Prefill-path KL of the final candidate: 0.0950, against 0.1123 for upstream tokenspeed and 0.1130 for the decode build (15% and 16% lower); lower is closer to BF16.

Final candidate against w57: KL mean 0.0950 vs 0.0939, top-1 agreement 95.50% vs 95.31%.
