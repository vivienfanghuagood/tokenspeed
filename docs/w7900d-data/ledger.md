Ledger reasoning check (`runs/ledger/ledger.tsv`, `collect_ledger.py`): 120 items per length (100 ledger prompts and the 20 ledger items of the synth set), cap 1024 tokens, greedy, DFlash2 on; correct = final balance equals the key.

### Detection: the previous build against upstream and the other engines

| build | 4K correct | 16K correct |
|---|---|---|
| upstream tokenspeed (platform fix only) | 75/120 | 79/120 |
| w57 (previous build) | 65/120 | 59/120 |
| Strata-rdna3 (community fork), UD-IQ4_XS | 84/120 | 66/120 |
| Strata-rdna3 (closest-bytes check), UD-IQ3_XXS | 79/120 | 75/120 |
| final candidate | 81/120 | 84/120 |

Paired by item (exact McNemar): w57 vs upstream, only w57 correct / only upstream correct: 4K 14 / 24 (p = 0.1433), 16K 8 / 28 (p = 0.0012); final candidate vs upstream: 4K 19 / 13 (p = 0.38), 16K 18 / 13 (p = 0.47): restored to the upstream level, not significantly different from it in either direction.

### Bisect (w57 tree, 4K ledger; two runs where two are listed; decode = median client decode tok/s of the 100 ledger prompts of the first run)

| phase | arm | what changes | 4K correct | decode tok/s |
|---|---|---|---|---|
| 1 | base | w57 as is | 65 / 68 | 498 |
| 1 | specoff | no speculative decoding | 64 | 149 |
| 1 | nofl | every TSW7 switch off | 81 / 81 | 136 |
| 1 | dense | quantized dense GEMVs off | 79 / 79 | 161 |
| 1 | moea8 | MoE A8 activations off | 65 | 494 |
| 1 | attn | attention-side kernels off | 69 | 472 |
| 1 | moepf | MoE prefill kernel off | 74 | 508 |
| 1 | qsapf | QSA prefill kernel off | 59 | 493 |
| 1 | gdnpf | GDN prefill kernel off | 71 | 493 |
| 2 | w4off | int4 dense copies off (int8 instead) | 81 / 83 | 362 |
| 2 | lmh | LM head back to int8 | 67 / 65 | 470 |
| 2 | w8a8off | int8 activation GEMVs off | 61 / 64 | 486 |
| 2 | w4voff | W4V kernel off (W4A8 instead) | 77 | 457 |
| 2 | lmhdraft | draft head back to int8 | 65 | 477 |
| 3 | sk_gdn | int4 skipped on all GDN projections | 67 / 75 | 455 |
| 3 | sk_attn | int4 skipped on all attention projections | 68 / 70 | 485 |
| 3 | sk_shx | int4 skipped on the shared expert | 67 / 71 | 423 |
| 3 | sk_out | int4 skipped on the 80 output-side projections | 80 / 81 | 405 |
| 3 | sk_in | int4 skipped on the input-side projections | 69 / 73 | 388 |
| 4-5 | sk_gdnout | int4 skipped on GDN out_proj only | 70 / 65 | 478 |
| 4-5 | sk_oproj | int4 skipped on attention o_proj only | 72 / 66 | 486 |
| 4-5 | sk_oo | int4 skipped on GDN out_proj and o_proj | 72 / 67 | 478 |
| 4-5 | sk_sdown | int4 skipped on shared-expert down_proj only | 70 / 68 | 420 |

### Fix: GPTQ int4 copies of the 80 output-side weights (4K / 16K; two runs where two are listed)

| arm | what | 4K correct | 16K correct | decode tok/s |
|---|---|---|---|---|
| gq | GPTQ copies, hc3 on | 82 / 87 | 82 / 80 | 505 |
| hc3off | w57 with the hc3 kernel family off (paired control) | 72 / 72 | - | 442 |
| gq_hc3off | GPTQ copies, hc3 family off | 82 | 80 | 452 |
| gqmix_hc3off | GPTQ calibrated on mixed English + Chinese text (not kept) | 79 | 75 | 451 |
| gqall_hc3off | GPTQ also on the input-side weights (not kept) | 81 | 83 | 451 |
| final candidate | GPTQ copies + deterministic hc3 reduction | 81 | 84 | 503 |

Run-to-run spread: 18 arms ran twice on the same build and items; the two runs differ by 0-8 items (median 2; largest sk_gdn / sk_gdn_b, 67 / 75). hc3off 72 / 72 against base 65 / 68 (a gap of 4-7 items) is within that spread.

### Kernels, weights, determinism

- int4 decode kernels on real output-side weights (`int4_kernel_accuracy.txt`): relative error against the fp32 product with the same int4 weights, w4v 1.64e-03-1.67e-03, w4a8 5.41e-03-5.75e-03; runs differing bitwise from the first: 0/200. The int4 g32 weights themselves (relative output error of one GEMV on 8 random activation rows: fp32 product with the dequantized int4 weight against the bf16 weight) are 8.1% away from the bf16 product, the int8 GEMV 0.7%.
- GPTQ against round-to-nearest, per weight, activation-weighted relative squared output error tr(dW H dW^T) / tr(W H W^T), H from the calibration activations (`gptq_errors.txt`): mean over the 80 weights 9.8886e-03 -> 2.5835e-03; GDN out_proj 8.1e-03 -> 2.0e-03, attention o_proj 3.0e-02 -> 2.3e-03, shared-expert down_proj 6.2e-03 -> 3.1e-03.
- Same prompt x20 in one server, distinct outputs per prompt (`determinism.txt`): r_specoff 16, 18, 17; r_base 17, 15, 17; r_hc3off 1, 1, 1; r_w61 1, 1, 1, 1, 1.
- Deterministic hc3 reduction, decode-graph GPU time per step over 7 alternating off/on pairs (`hc3det_cost.txt`, median per run): off 10.539 ms, on 10.620 ms (+0.77%).
