Leave-one-out at the round-2 final set (from `contributions.md`, `runs/ablation.tsv`; step period = replay start to replay start, eager work included).

| switched off | runs | step period ms | added ms |
|---|---|---|---|
| nothing (final set) | 6 | 9.892 |  |
| quantized dense GEMVs (W8/W8A8/W4A8/W4V, BF16 multi-row) | 3 | 33.636 | +23.743 |
| MoE decode kernels (MXFP4 x A8, shared expert folded, fused router) | 3 | 15.368 | +5.476 |
| hyper-connection kernels (hc_mix, hc3) | 3 | 14.416 | +4.524 |
| draft-confidence cut and its token-mask paths | 3 | 12.247 | +2.354 |
| dispatch and code residency (AQL acquire drop, self-invalidate, code warm, no Infinity Cache allocation for weights) | 3 | 12.040 | +2.148 |
| attention-side kernels (DSA top-k select, vocab top-k, drafter attention, QSA gate) | 3 | 11.132 | +1.240 |
| Gluon GDN verify (+ conv in the in_proj epilogue) | 3 | 10.989 | +1.097 |
| draft-side fusions (draft vocab prefix, selector/walk/publish fusions, copy of target hidden states for the drafter) | 3 | 10.383 | +0.491 |
