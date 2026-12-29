Ledger reasoning check (`runs/ledger/ledger.tsv`, `collect_ledger.py`): 120 items per length (100 ledger prompts and the 20 ledger items of the synth set), cap 1024 tokens, greedy, DFlash2 on; correct = final balance equals the key.

### Detection: the previous build against upstream and the other engines

| 构建 | 4K 正确 | 16K 正确 |
|---|---|---|
| 上游 tokenspeed（仅平台修复） | 75/120 | 79/120 |
| w57（上一个构建） | 65/120 | 59/120 |
| Strata-rdna3（社区分支），UD-IQ4_XS | 84/120 | 66/120 |
| Strata-rdna3（字节数最接近的对照），UD-IQ3_XXS | 79/120 | 75/120 |
| 最终候选 | 81/120 | 84/120 |

Paired by item (exact McNemar): w57 vs upstream, only w57 correct / only upstream correct: 4K 14 / 24 (p = 0.1433), 16K 8 / 28 (p = 0.0012); final candidate vs upstream: 4K 19 / 13 (p = 0.38), 16K 18 / 13 (p = 0.47): restored to the upstream level, not significantly different from it in either direction.

### Bisect (w57 tree, 4K ledger; two runs where two are listed; decode = median client decode tok/s of the 100 ledger prompts of the first run)

| 阶段 | 臂 | 改动 | 4K 正确 | 解码 tok/s |
|---|---|---|---|---|
| 1 | base | w57 原样 | 65 / 68 | 498 |
| 1 | specoff | 不用投机解码 | 64 | 149 |
| 1 | nofl | 关掉所有 TSW7 开关 | 81 / 81 | 136 |
| 1 | dense | 关掉量化稠密 GEMV | 79 / 79 | 161 |
| 1 | moea8 | 关掉 MoE A8 激活 | 65 | 494 |
| 1 | attn | 关掉注意力侧 kernel | 69 | 472 |
| 1 | moepf | 关掉 MoE prefill kernel | 74 | 508 |
| 1 | qsapf | 关掉 QSA prefill kernel | 59 | 493 |
| 1 | gdnpf | 关掉 GDN prefill kernel | 71 | 493 |
| 2 | w4off | 关掉 int4 稠密副本（改用 int8） | 81 / 83 | 362 |
| 2 | lmh | LM head 改回 int8 | 67 / 65 | 470 |
| 2 | w8a8off | 关掉 int8 激活 GEMV | 61 / 64 | 486 |
| 2 | w4voff | 关掉 W4V kernel（改用 W4A8） | 77 | 457 |
| 2 | lmhdraft | 草稿输出头改回 int8 | 65 | 477 |
| 3 | sk_gdn | GDN 全部投影不用 int4 | 67 / 75 | 455 |
| 3 | sk_attn | 注意力全部投影不用 int4 | 68 / 70 | 485 |
| 3 | sk_shx | 共享专家不用 int4 | 67 / 71 | 423 |
| 3 | sk_out | 80 个输出侧投影不用 int4 | 80 / 81 | 405 |
| 3 | sk_in | 输入侧投影不用 int4 | 69 / 73 | 388 |
| 4-5 | sk_gdnout | 只有 GDN out_proj 不用 int4 | 70 / 65 | 478 |
| 4-5 | sk_oproj | 只有注意力 o_proj 不用 int4 | 72 / 66 | 486 |
| 4-5 | sk_oo | GDN out_proj 和 o_proj 不用 int4 | 72 / 67 | 478 |
| 4-5 | sk_sdown | 只有共享专家 down_proj 不用 int4 | 70 / 68 | 420 |

### Fix: GPTQ int4 copies of the 80 output-side weights (4K / 16K; two runs where two are listed)

| 臂 | 内容 | 4K 正确 | 16K 正确 | 解码 tok/s |
|---|---|---|---|---|
| gq | GPTQ 副本，hc3 开 | 82 / 87 | 82 / 80 | 505 |
| hc3off | w57 关掉 hc3 系列 kernel（配对对照） | 72 / 72 | - | 442 |
| gq_hc3off | GPTQ 副本，hc3 系列关 | 82 | 80 | 452 |
| gqmix_hc3off | 用中英混合文本校准的 GPTQ（未采用） | 79 | 75 | 451 |
| gqall_hc3off | 输入侧权重也做 GPTQ（未采用） | 81 | 83 | 451 |
| 最终候选 | GPTQ 副本 + 确定性 hc3 归约 | 81 | 84 | 503 |

Run-to-run spread: 18 arms ran twice on the same build and items; the two runs differ by 0-8 items (median 2; largest sk_gdn / sk_gdn_b, 67 / 75). hc3off 72 / 72 against base 65 / 68 (a gap of 4-7 items) is within that spread.

### Kernels, weights, determinism

- int4 decode kernels on real output-side weights (`int4_kernel_accuracy.txt`): relative error against the fp32 product with the same int4 weights, w4v 1.64e-03-1.67e-03, w4a8 5.41e-03-5.75e-03; runs differing bitwise from the first: 0/200. The int4 g32 weights themselves (relative output error of one GEMV on 8 random activation rows: fp32 product with the dequantized int4 weight against the bf16 weight) are 8.1% away from the bf16 product, the int8 GEMV 0.7%.
- GPTQ against round-to-nearest, per weight, activation-weighted relative squared output error tr(dW H dW^T) / tr(W H W^T), H from the calibration activations (`gptq_errors.txt`): mean over the 80 weights 9.8886e-03 -> 2.5835e-03; GDN out_proj 8.1e-03 -> 2.0e-03, attention o_proj 3.0e-02 -> 2.3e-03, shared-expert down_proj 6.2e-03 -> 3.1e-03.
- Same prompt x20 in one server, distinct outputs per prompt (`determinism.txt`): r_specoff 16, 18, 17; r_base 17, 15, 17; r_hc3off 1, 1, 1; r_w61 1, 1, 1, 1, 1.
- Deterministic hc3 reduction, decode-graph GPU time per step over 7 alternating off/on pairs (`hc3det_cost.txt`, median per run): off 10.539 ms, on 10.620 ms (+0.77%).
