## Diverse set, same card (`competitors/divset.tsv`, built by `collect_competitors_divset.py` from `divset_headline_src.tsv` and `divset_arms.tsv`)

One timed server at a time on the competitor card; 2 runs per engine; decode = mean of the 5 per-task median decodes over both runs pooled; TTFT = median; GB/step = weight bytes of one single-row decode step, derived from the formats (not measured); tokens/step = ratio of sums for every engine (the others: as the comparison reports them from the engine's per-request log lines; tokenspeed rows: recomputed from their own competitor-card runs in `runs/divset/requests.tsv`, see below); refusals = the diverse set's detector (English and Chinese phrases), out of 100 requests per run; checks = correct answers among the tasks with an answer key.

| engine | weights | GB/step | 4K decode tok/s | 16K decode tok/s | tokens/step, ratio of sums 4K / 16K | 4K TTFT s | 16K TTFT s | refusals | checks | reasoning checks 4K / 16K |
|---|---|---|---|---|---|---|---|---|---|---|
| tokenspeed, final candidate (this branch) | Quark MXFP4 experts, int4/int8 dense (load-time) | 2.05 | 357.7 | 345.7 | 3.32 / 3.22 | 0.59 | 2.42 | 2/200 | 78/92 (85%) | 12/20 / 16/20 |
| tokenspeed, w57 (previous build) | Quark MXFP4 experts, int4/int8 dense (load-time) | 2.05 | 352.0 | 350.1 | 3.27 / 3.25 | 0.59 | 2.42 | 2/200 | 80/92 (87%) | 14/20 / 15/20 |
| Strata-rdna3 (closest-bytes check), UD-IQ3_XXS | UD-IQ3_XXS | 2.70 | 299.9 | 297.8 | 3.18 / 3.13 | 0.77 | 2.71 | 2/200 | 82/92 (89%) | 14/20 / 18/20 |
| Strata-rdna3 (community fork), UD-IQ4_XS | UD-IQ4_XS | 2.66 | 297.3 | 284.7 | 3.25 / 3.16 | 0.71 | 2.6 | 2/200 | 82/92 (89%) | 14/20 / 18/20 |
| Strata-rdna3 (community fork), UD-Q4_K_M | UD-Q4_K_M | 3.19 | 281.7 | 272.5 | 3.3 / 3.09 | 0.72 | 2.6 | 0/200 | 82/92 (89%) | 14/20 / 18/20 |
| Carnelian | UD-IQ4_XS | 2.66 | 191.4 | 182.9 | 2.73 / 2.73 | 0.82 | 2.91 | 2/200 | 82/92 (89%) | 14/20 / 18/20 |
| Strata upstream | UD-Q4_K_XL | 3.11 | 145.6 | 141.0 | 2.55 / 2.55 | 0.89 | 3.16 | 0/200 | 80/92 (87%) | 14/20 / 16/20 |
| llama.cpp | UD-Q4_K_XL | 3.11 | 130.7 | 125.5 | 2.95 / 2.95 | 1.75 | 6.56 | 0/200 | 82/92 (89%) | 14/20 / 18/20 |
| tokenspeed upstream (fork base + gfx1100 platform fix) | Quark MXFP4 | - | 41.3 | 40.6 | 3.50 / 3.38 | 1.63 | 6.22 | 0/200 | 82/92 (89%) | 14/20 / 18/20 |

Refusals: the diverse set's detector (English and Chinese refusal phrases), applied by the comparison to every engine's answers. Refused prompts (task-length-prompt index: engines):

- chat-16K-r9: tokenspeed, w57 (previous build) (2 of 2 runs); tokenspeed, final candidate (this branch) (2 of 2 runs); Strata-rdna3 (community fork), UD-IQ4_XS (2 of 2 runs); Strata-rdna3 (closest-bytes check), UD-IQ3_XXS (2 of 2 runs); Carnelian, UD-IQ4_XS (2 of 2 runs)

The final candidate's row is the comparison's own: its gates passed and were spot-checked by an independent reviewer; the competitor numbers were recomputed by the comparison owner.

GB/step of the final candidate = w57's (2.05): the same int4 format and the same weights in int4; GPTQ changes only the codes and scales.

Answer checks, final candidate vs w57 on this card: reasoning 4K 12/20 vs 14/20; reasoning 16K 16/20 vs 15/20; chat 16K 4/6 vs 5/6.

Answer checks, every engine in the table except w57 (both lengths, 2 runs): 82/92: Strata-rdna3 (closest-bytes check), UD-IQ3_XXS; Strata-rdna3 (community fork), UD-IQ4_XS; Strata-rdna3 (community fork), UD-Q4_K_M; Carnelian, UD-IQ4_XS; llama.cpp, UD-Q4_K_XL; tokenspeed upstream (fork base + gfx1100 platform fix). 80/92: Strata upstream, UD-Q4_K_XL. 78/92: tokenspeed, final candidate (this branch). The final candidate is last, 4/92 below the best.

Lead over the fastest other engine (Strata-rdna3 (closest-bytes check), UD-IQ3_XXS): decode 19% at 4K and 16% at 16K.

### Where the lead comes from (diverse set, competitor card)

tokens/step, ratio of sums = sum of (completion tokens - 1) / sum of verify steps over all requests of the engine and length, the convention the comparison uses for the Strata-family engines (their sum of generated tokens / sum of generated minus accepted drafts). For tokenspeed it is computed from the same competitor-card runs (`runs/divset/requests.tsv`, arm c) with steps = (completion - 1) / the server's per-request accept average; the mean of the per-request averages, which the comparison reports for tokenspeed, is shown beside it. implied ms per verify step = ratio-of-sums tokens/step / decode tok/s (approximate: the decode figure is a mean of task medians). Drafter cut-offs differ: tokenspeed stops verifying drafts below a running confidence of 0.25, Strata-rdna3 uses its own confidence 0.35.

| engine | weights | GB/step (derived) | tokens/step, ratio of sums 4K / 16K | decode tok/s 4K / 16K | implied ms per verify step 4K / 16K |
|---|---|---|---|---|---|
| tokenspeed, final candidate (this branch) | Quark MXFP4 experts, int4/int8 dense (load-time) | 2.05 | 3.32 / 3.22 | 357.7 / 345.7 | 9.3 / 9.3 |
| Strata-rdna3 (closest-bytes check), UD-IQ3_XXS | UD-IQ3_XXS | 2.70 | 3.18 / 3.13 | 299.9 / 297.8 | 10.6 / 10.5 |
| Strata-rdna3 (community fork), UD-IQ4_XS | UD-IQ4_XS | 2.66 | 3.25 / 3.16 | 297.3 / 284.7 | 10.9 / 11.1 |
| Strata-rdna3 (community fork), UD-Q4_K_M | UD-Q4_K_M | 3.19 | 3.3 / 3.09 | 281.7 / 272.5 | 11.7 / 11.3 |

Attribution against Strata-rdna3 (closest-bytes check), UD-IQ3_XXS: the implied verify step of the final candidate is 12% / 11% shorter at 4K / 16K (theirs is 14% / 13% longer), and it reads 24% fewer weight bytes per single-row step (2.05 vs 2.70 GB, derived; load-time int4 dense weights, a different quantization from theirs).

Convention gap for tokenspeed (same runs): the mean of per-request accept averages is 3.71 / 3.65 tokens/step, the ratio of sums 3.32 / 3.22: the mean is 12% / 13% higher at 4K / 16K. Upstream tokenspeed on the same convention (arm u): 3.50 / 3.38 tokens/step, implied 84.7 / 83.3 ms per verify step.

### Old set: slowest requests of Strata-rdna3 (`competitors/old_set_req.tsv`)

- srdna3-iq4: 4K seed 13: 229.3 / 229.2 / 28.2 tok/s over the starts; answer heads identical across starts: yes.
- srdna3-q4km: 4K seed 19: 205.9 / 205.8 / 13.5 tok/s over the starts; answer heads identical across starts: yes.

## Old set, same card (`competitors/old_set.tsv`; one timed server at a time, 3 server starts x 30 prompts per length unless noted)

| engine | weights | drafter | starts | decode tok/s 4K / 16K | decode median 4K / 16K | tokens/step 4K / 16K | TTFT s 4K / 16K | GSM8K-300 |
|---|---|---|---|---|---|---|---|---|
| tokenspeed, decode build (this branch) | Quark MXFP4 experts, int4/int8 dense (load-time) | DFlash2, 8 draft tokens | 3 | 261.6 / 259.3 | 261.7 / 259.0 | 2.43 / 2.47 | 1.61 / 6.26 | 288/300 |
| tokenspeed, earlier decode build (this branch) | Quark MXFP4 + int4/int8 dense | DFlash2, 8 | 3 | 247.9 / 248.9 | 247.0 / 250.3 | 2.41 / 2.48 | 1.61 / 6.23 | 289/300 |
| tokenspeed upstream (platform fix only) | Quark MXFP4 | DFlash2, 8 | 3 | 27.9 / 28.0 | 27.8 / 28.1 | 2.53 / 2.59 | 1.72 / 6.44 | 283/300 |
| Strata-rdna3 (community fork) | UD-IQ4_XS | DFlash2 Q8 (RadixArk), spec 8, conf 0.35 | 3 | 219.7 / 214.9 | 222.4 / 214.7 | 2.41 / 2.34 | 0.71 / 2.62 | 291/300 |
| Strata-rdna3 (community fork) | UD-Q4_K_M | DFlash2 Q8, spec 8, conf 0.35 | 3 | 201.0 / 201.2 | 203.8 / 205.3 | 2.33 / 2.35 | 0.71 / 2.62 | 289/300 |
| Strata-rdna3 (same-bytes check) | UD-IQ3_XXS | DFlash2 Q8, spec 8, conf 0.35 | 1 | 216.2 / 227.3 | 226.8 / 224.1 | - / - | 0.77 / 2.74 | 290/300 |
| Carnelian | UD-IQ4_XS | DFlash2 Q8, spec 6, draft-cap 6, conf 0.40, lookup-chain 3 | 3 | 147.2 / 149.2 | 148.1 / 149.1 | 2.2 / 2.25 | 0.81 / 2.88 | 287/300 |
| Strata upstream | UD-Q4_K_XL | MTP (in-file blk.40, native), spec 4, min-p 0.5 | 3 | 131.6 / 126.5 | 131.3 / 126.4 | 2.24 / 2.17 | 0.88 / 3.14 | 293/300 |
| llama.cpp | UD-Q4_K_XL | DFlash2 (RadixArk -> GGUF bf16), n-max 3 | 3 | 98.9 / 101.9 | 102.2 / 103.1 | 2.36 / 2.41 | 1.68 / 6.38 | 291/300 |
| vLLM | Quark MXFP4 (same checkpoint as ours; MXFP4 via Quark emulation on gfx1100) | MTP, 1 token | 1 | 67.1 / 67.5 | 67.4 / 67.8 | 1.78 / 1.78 | 1.56 / 6.71 | 286/300 |
| SGLang (AMD RDNA contest image) | UD-Q4_K_M (contest-pinned revision) | none (no MTP / graphs per its README) | 1 | 15.8 / 15.8 | 15.8 / 15.7 | 1.0 / 1.0 | 2.22 / 9.75 | 291/300 |

The final candidate on the same prompts (gate cards, not the competitor card; `headline.md`): decode 267.3 / 252.7 tok/s, TTFT 0.60 / 2.47 s at 4K / 16K.
