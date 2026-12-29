Leave-one-out at the round-2 final set (`runs/ablation.tsv`): base 6 runs, each ablation 3 runs.

| switched off | runs | step period ms | added ms | 4K tok/s | 16K tok/s |
|---|---|---|---|---|---|
| nothing (final set) | 6 | 9.892 | | 258.1 | 231.1 |
| quantized dense GEMVs (W8/W8A8/W4A8/W4V, BF16 multi-row) | 3 | 33.636 | +23.743 | 73.9 | 69.6 |
| MoE decode kernels (MXFP4 x A8, shared expert folded, fused router) | 3 | 15.368 | +5.476 | 166.8 | 168.1 |
| hyper-connection kernels (hc_mix, hc3) | 3 | 14.416 | +4.524 | 190.5 | 153.3 |
| draft-confidence cut and its token-mask paths | 3 | 12.247 | +2.354 | 226.3 | 209.9 |
| dispatch and code residency (AQL acquire drop, self-invalidate, code warm, no Infinity Cache allocation for weights) | 3 | 12.040 | +2.148 | 223.7 | 195.3 |
| attention-side kernels (DSA top-k select, vocab top-k, drafter attention, QSA gate) | 3 | 11.132 | +1.240 | 217.3 | 207.8 |
| Gluon GDN verify (+ conv in the in_proj epilogue) | 3 | 10.989 | +1.097 | 232.0 | 215.8 |
| draft-side fusions (draft vocab prefix, selector/walk/publish fusions, copy of target hidden states for the drafter) | 3 | 10.383 | +0.491 | 227.3 | 220.5 |

Without speculative decoding (final kernels, `runs/baselines.tsv`, 2 runs): step period 7.224 ms per token, 4K 137.9 tok/s, 16K 136.9 tok/s.
