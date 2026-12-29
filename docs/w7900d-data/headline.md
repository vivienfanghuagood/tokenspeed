## Diverse set (100 prompts: 5 tasks x 10 prompts x 4K/16K; `runs/divset/requests.tsv`)

decode = mean of the 5 per-task medians, averaged over the runs (per-run values in brackets); summary and retrieval = median decode of that task over all requests of the build; TTFT = median; end-to-end = mean of TTFT + 255 tokens' decode time over all requests; refusals = the set's own detector (English and Chinese refusal phrases); checks = correct answers among the tasks that have an answer key (retrieval, reasoning and the maths chats).

| build | card | runs | 4K decode tok/s | 16K decode tok/s | summary 4K / 16K | retrieval 4K / 16K | 4K TTFT s | 16K TTFT s | 4K end-to-end s | 16K end-to-end s | tokens/step 4K / 16K | refusals | checks |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| upstream tokenspeed (platform fix only) | competitor card | 2 | 41.3 (41.3, 41.3) | 40.6 (40.6, 40.7) | 35.5 / 30.8 | 36.0 / 34.3 | 1.63 | 6.22 | 7.39 | 12.32 | 3.91 / 3.79 | 0/200 | 82/92 (89%) |
| MoE-prefill build | gate cards | 2 | 355.2 (354.2, 356.3) | 349.9 (348.8, 351.1) | 301.6 / 282.4 | 318.9 / 294.4 | 0.79 | 3.23 | 1.44 | 3.89 | 3.69 / 3.65 | 2/200 | 79/92 (86%) |
| final candidate | gate cards | 2 | 356.1 (357.8, 354.4) | 345.5 (345.6, 345.4) | 302.1 / 284.7 | 336.8 / 288.4 | 0.59 | 2.43 | 1.27 | 3.12 | 3.71 / 3.65 | 2/200 | 78/92 (85%) |
| w57 (previous build) | gate cards | 2 | 358.2 (354.8, 361.7) | 353.7 (350.8, 356.6) | 308.6 / 282.2 | 321.7 / 291.2 | 0.59 | 2.42 | 1.24 | 3.09 | 3.67 / 3.65 | 2/200 | 79/92 (86%) |
| w56: w57 + the dropped alignment | gate cards | 2 | 356.3 (357.7, 354.9) | 355.1 (356.2, 353.9) | 293.9 / 283.5 | 309.4 / 306.0 | 0.60 | 2.43 | 1.24 | 3.10 | 3.76 / 3.65 | 4/200 | 79/92 (86%) |

## Old set (30 frozen English prompts per length, 3 servers; one request per prompt and server)

decode and end-to-end = means over requests; TTFT = median.

| build | requests per length | 4K decode tok/s | 16K decode tok/s | 4K TTFT s | 16K TTFT s | 4K end-to-end s | 16K end-to-end s | refusals | source |
|---|---|---|---|---|---|---|---|---|---|
| upstream tokenspeed (platform fix only) | 90 | 27.9 | 28.0 | 1.72 | 6.44 | 10.93 | 15.64 | 0/180 | `competitors/old_set_req.tsv` (same runs as `answers_upstream_base.md`) |
| decode build | 90 | 264.0 | 259.9 | 1.61 | 6.29 | 2.61 | 7.26 | 6/180 | `runs/prefill/decode_build_gate.tsv` (the 180-request gate of `answers_hard30.md` row y) |
| MoE-prefill build | 90 | 262.0 | 258.6 | 0.80 | 3.25 | 1.78 | 4.25 | 0/180 | `runs/prefill/moe_pf.tsv` arm b |
| final candidate | 90 | 267.3 | 252.7 | 0.60 | 2.47 | 1.61 | 3.48 | 0/180 | `runs/prefill/final_gate.tsv`, `runs/answers/final.tsv` |
| w57 (previous build) | 90 | 264.5 | 254.2 | 0.60 | 2.47 | 1.64 | 3.47 | 0/180 | `runs/prefill/final_gate_w57.tsv`, `runs/answers/final_w57.tsv` |
| w56: w57 + the dropped alignment | 90 | 263.5 | 262.1 | 0.60 | 2.49 | 1.58 | 3.46 | 0/180 | `runs/prefill/final_gate_w56.tsv`, `runs/answers/final_w56.tsv` |
