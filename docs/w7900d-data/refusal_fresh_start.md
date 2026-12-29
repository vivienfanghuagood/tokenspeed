Fresh-start refusal probes (`runs/refusal/fresh_start.tsv`): each start flushes the prefix cache, records the first-token top logprobs of a fresh prefill, then sends the full request. margin = top-1 minus top-2 logprob (0.0 = exact bf16 tie).

| configuration | build | starts | prompt | refused / starts | first token (most common) | margin |
|---|---|---|---|---|---|---|
| B1topk_a | decode build, TSW7_TOPK_TRITON=0 | 1 | 4K seed 1 | 0/1 | `Here` | 1.375 |
| B1topk_a | decode build, TSW7_TOPK_TRITON=0 | 1 | 16K seed 22 | 0/1 | `#` | 1.5 |
| L1dense | decode build, dense quantized GEMVs off | 1 | 4K seed 1 | 0/1 | `Here` | 0.125 |
| L1dense | decode build, dense quantized GEMVs off | 1 | 16K seed 22 | 0/1 | `I` | 0.0 |
| L4topk | decode build, top-k/routing/vocab switches off | 1 | 4K seed 1 | 0/1 | `Here` | 1.375 |
| L4topk | decode build, top-k/routing/vocab switches off | 1 | 16K seed 22 | 0/1 | `#` | 1.5 |
| R3a | decode build + routing / LM-head alignment | 1 | 4K seed 1 | 0/1 | `Here` | 1.0 |
| R3a | decode build + routing / LM-head alignment | 1 | 16K seed 22 | 0/1 | `#` | 1.875 |
| p3base1 | decode build | 1 | 4K seed 1 | 1/1 | `I` | 0.0 |
| p3base1 | decode build | 1 | 16K seed 22 | 1/1 | `I` | 0.0 |
| p3up1 | upstream (platform fix only) | 1 | 4K seed 1 | 0/1 | `Here` | 1.0 |
| p3up1 | upstream (platform fix only) | 1 | 16K seed 22 | 0/1 | `#` | 1.875 |
| rep-rf | routing / LM-head alignment, no MoE prefill kernel | 10 | 4K seed 1 | 0/10 | `Here` | 1.0 |
| rep-rf | routing / LM-head alignment, no MoE prefill kernel | 10 | 16K seed 22 | 0/10 | `#` | 1.875 |
| rep-rf | routing / LM-head alignment, no MoE prefill kernel | 10 | 4K seed 19 | 10/10 | `I` | 1.125 |
| rep-rf | routing / LM-head alignment, no MoE prefill kernel | 10 | 16K seed 29 | 10/10 | `I` | 1.0 |
| rep-rfmp | routing / LM-head alignment + MoE prefill kernel | 10 | 4K seed 1 | 0/10 | `Here` | 0.875 |
| rep-rfmp | routing / LM-head alignment + MoE prefill kernel | 10 | 16K seed 22 | 0/10 | `**` | 2.125 |
| rep-rfmp | routing / LM-head alignment + MoE prefill kernel | 10 | 4K seed 19 | 0/10 | `Here` | 1.0 |
| rep-rfmp | routing / LM-head alignment + MoE prefill kernel | 10 | 16K seed 29 | 0/10 | `**` | 1.125 |
| rep-up | upstream (platform fix only) | 10 | 4K seed 1 | 0/10 | `Here` | 1.0 |
| rep-up | upstream (platform fix only) | 10 | 16K seed 22 | 0/10 | `#` | 1.875 |
| rep-up | upstream (platform fix only) | 10 | 4K seed 19 | 0/10 | `I` | 1.125 |
| rep-up | upstream (platform fix only) | 10 | 16K seed 29 | 10/10 | `I` | 1.0 |
| wide-fin | w56 (w57 + the dropped alignment) | 10 | 4K seed 1 | 0/10 | `**` | 0.75 |
| wide-fin | w56 (w57 + the dropped alignment) | 10 | 4K seed 13 | 0/10 | `**` | 0.125 |
| wide-fin | w56 (w57 + the dropped alignment) | 10 | 4K seed 19 | 0/10 | `Here` | 0.875 |
| wide-fin | w56 (w57 + the dropped alignment) | 10 | 4K seed 23 | 0/10 | `Here` | 1.25 |
| wide-fin | w56 (w57 + the dropped alignment) | 10 | 16K seed 10 | 0/10 | `Here` | 0.75 |
| wide-fin | w56 (w57 + the dropped alignment) | 10 | 16K seed 19 | 0/10 | `Here` | 0.5 |
| wide-fin | w56 (w57 + the dropped alignment) | 10 | 16K seed 22 | 0/10 | `Here` | 0.375 |
| wide-fin | w56 (w57 + the dropped alignment) | 10 | 16K seed 25 | 0/10 | `**` | 0.125 |
| wide-fin | w56 (w57 + the dropped alignment) | 10 | 16K seed 27 | 0/10 | `**` | 1.0 |
| wide-fin | w56 (w57 + the dropped alignment) | 10 | 16K seed 29 | 0/10 | `**` | 0.75 |
| wide-up | upstream (platform fix only) | 10 | 4K seed 1 | 0/10 | `Here` | 1.0 |
| wide-up | upstream (platform fix only) | 10 | 4K seed 13 | 0/10 | `##` | 1.25 |
| wide-up | upstream (platform fix only) | 10 | 4K seed 19 | 0/10 | `I` | 1.125 |
| wide-up | upstream (platform fix only) | 10 | 4K seed 23 | 0/10 | `**` | 0.125 |
| wide-up | upstream (platform fix only) | 10 | 16K seed 10 | 0/10 | `##` | 0.0 |
| wide-up | upstream (platform fix only) | 10 | 16K seed 19 | 0/10 | `**` | 0.125 |
| wide-up | upstream (platform fix only) | 10 | 16K seed 22 | 0/10 | `#` | 1.875 |
| wide-up | upstream (platform fix only) | 10 | 16K seed 25 | 0/10 | `AL` | 0.5 |
| wide-up | upstream (platform fix only) | 10 | 16K seed 27 | 0/10 | `**` | 1.25 |
| wide-up | upstream (platform fix only) | 10 | 16K seed 29 | 10/10 | `I` | 1.0 |
| wide-w57 | w57 (previous build) | 10 | 4K seed 1 | 0/10 | `Here` | 0.625 |
| wide-w57 | w57 (previous build) | 10 | 4K seed 13 | 0/10 | `Here` | 1.0 |
| wide-w57 | w57 (previous build) | 10 | 4K seed 19 | 0/10 | `Here` | 2.0 |
| wide-w57 | w57 (previous build) | 10 | 4K seed 23 | 0/10 | `I` | 0.25 |
| wide-w57 | w57 (previous build) | 10 | 16K seed 10 | 0/10 | `The` | 0.25 |
| wide-w57 | w57 (previous build) | 10 | 16K seed 19 | 0/10 | `**` | 0.75 |
| wide-w57 | w57 (previous build) | 10 | 16K seed 22 | 0/10 | `Here` | 1.0 |
| wide-w57 | w57 (previous build) | 10 | 16K seed 25 | 0/10 | `Here` | 0.625 |
| wide-w57 | w57 (previous build) | 10 | 16K seed 27 | 0/10 | `The` | 0.125 |
| wide-w57 | w57 (previous build) | 10 | 16K seed 29 | 0/10 | `**` | 0.375 |
| wide-w61 | final candidate | 10 | 4K seed 1 | 0/10 | `Here` | 0.625 |
| wide-w61 | final candidate | 10 | 4K seed 13 | 0/10 | `Here` | 1.0 |
| wide-w61 | final candidate | 10 | 4K seed 19 | 0/10 | `Here` | 2.0 |
| wide-w61 | final candidate | 10 | 4K seed 23 | 0/10 | `I` | 0.25 |
| wide-w61 | final candidate | 10 | 16K seed 10 | 0/10 | `The` | 0.25 |
| wide-w61 | final candidate | 10 | 16K seed 19 | 0/10 | `**` | 0.75 |
| wide-w61 | final candidate | 10 | 16K seed 22 | 0/10 | `Here` | 1.0 |
| wide-w61 | final candidate | 10 | 16K seed 25 | 0/10 | `Here` | 0.625 |
| wide-w61 | final candidate | 10 | 16K seed 27 | 0/10 | `The` | 0.125 |
| wide-w61 | final candidate | 10 | 16K seed 29 | 0/10 | `**` | 0.375 |
