# The fastest single-user decode of Qwen4-35B-A3B on one Radeon PRO W7900D

[tokenspeed](https://github.com/lightseekorg/tokenspeed) is the LightSeek Foundation's open-source LLM inference engine. "Upstream" in this report means the unmodified open-source version with only the platform fix that lets it run on gfx1100, the AMD RDNA3 architecture of the W7900D. On a branch we rewrote the key kernels and execution paths for gfx1100; this report gives that version's speed and quality.

Chinese version: [w7900d-technical-report.zh.md](./w7900d-technical-report.zh.md)　Appendix (all data, experiment log, reproduction): [w7900d-technical-report-appendix.md](./w7900d-technical-report-appendix.md)

> **Conclusions**
> - **Speed:** single-user decode of 357.7 tokens/s with 4K-token prompts and 345.7 tokens/s with 16K-token prompts, 19% / 16% faster than the fastest other engine on the same GPU (299.9 / 297.8).
> - **Time to first token:** 0.59 s at 4K and 2.42 s at 16K; the fastest other engine takes 0.77 / 2.71 s.
> - **Against upstream:** upstream does 41.3 / 40.6 tokens/s on the same GPU. On the full GSM8K we get 1261 right, upstream 1250, not a significant difference (p = 0.15).
> - **Long-context arithmetic:** on 120 long ledger problems (work out one person's balance from a long list of transfers) we get 81 / 84 right at 4K / 16K, upstream 75 / 79: level with upstream.
> - **Answer quality:** on 320 questions with an answer key (GSM8K and reasoning, 4K and 16K) we get 276 right, upstream 277 (p = 1.0, level).
> - **Cost:** dense weights become 4/8-bit integers (the other engines use GGUF quantization), and part of the lead comes from reading 24% fewer bytes per step.
> - **Test conditions:** every engine runs with speculative decoding on, each at its own best setting.

![Single-user decode speed](./w7900d-data/fig_decode_engines.svg)

## 1. Test setup

| Item | Setting |
|---|---|
| GPU | One AMD Radeon PRO W7900D (gfx1100 architecture, 48 GB, about 850 GB/s memory bandwidth) |
| Model | Qwen4-35B-A3B: a mixture-of-experts (MoE) model with about 3B parameters active per token, 40 layers (30 linear-attention, 10 sparse-attention). Expert weights in MXFP4 (4-bit floating point), exported with AMD Quark, AMD's model quantization tool |
| Engines compared | Strata-rdna3 (a community branch of Strata for RDNA3 GPUs), official Strata and Carnelian, all open-source engines built on the GGUF format; plus llama.cpp and upstream tokenspeed. GGUF quantization formats compared: UD-IQ3_XXS, UD-IQ4_XS, UD-Q4_K_M, UD-Q4_K_XL. Versions in Appendix §8 |
| Prompts | 100: summary, retrieval, code, reasoning and chat, 10 of each, each at 4K and 16K tokens; some in Chinese |
| Load | One user, one request at a time; greedy decoding; 256-token answers; no prompt caching |
| Speculative decoding (a small model drafts tokens, the large model checks them in one pass) | Each engine at its own best setting. tokenspeed and Strata-rdna3 use the DFlash2 draft model with 8 tokens per draft; Carnelian 6; llama.cpp 3; official Strata uses the model's built-in prediction head with 4 |
| How speed is measured | Per request: decode speed = (output tokens − 1) / (time of last token − time of first token). Median per task, averaged over the 5 tasks; 2 runs per engine |

## 2. Results

**Speed: on the same GPU, tokenspeed decodes faster than every other engine and has the shortest time to first token.**

| Engine | Weight format | Decode 4K | Decode 16K | First token 4K | First token 16K |
|---|---|---|---|---|---|
| **tokenspeed (this report)** | MXFP4 experts + 4/8-bit integer dense weights | **357.7** | **345.7** | **0.59 s** | **2.42 s** |
| Strata-rdna3 | UD-IQ3_XXS | 299.9 | 297.8 | 0.77 s | 2.71 s |
| Strata-rdna3 | UD-IQ4_XS | 297.3 | 284.7 | 0.71 s | 2.60 s |
| Strata-rdna3 | UD-Q4_K_M | 281.7 | 272.5 | 0.72 s | 2.60 s |
| Carnelian | UD-IQ4_XS | 191.4 | 182.9 | 0.82 s | 2.91 s |
| Strata (official) | UD-Q4_K_XL | 145.6 | 141.0 | 0.89 s | 3.16 s |
| llama.cpp | UD-Q4_K_XL | 130.7 | 125.5 | 1.75 s | 6.56 s |
| upstream tokenspeed | MXFP4 | 41.3 | 40.6 | 1.63 s | 6.22 s |

Decode in tokens/s. [Data](./w7900d-data/competitors.md)

- Part of the lead comes from reading less data: we read 2.05 GB of weights per decode step, the fastest competitor 2.70 GB; we read 24% fewer.
- Speed is stable: across 6 repeats of the same test, speed varies by at most 0.3% ([data](./w7900d-data/abd.md)).

**Quality: level with upstream tokenspeed.**

| Test | tokenspeed (this report) | upstream tokenspeed | Other engines | Note |
|---|---|---|---|---|
| Full GSM8K (1319 grade-school maths word problems) | 1261 | 1250 | — | Paired per-problem test (McNemar test) p = 0.15, level |
| Long ledger problems, 120, 4K / 16K | 81 / 84 | 75 / 79 | Strata-rdna3: IQ4_XS 84 / 66, IQ3_XXS 79 / 75 | Paired against upstream p = 0.38 / 0.47, level |
| Questions with an answer key (GSM8K and reasoning, 160 × 4K/16K), 1024-token answer cap | 276 / 320 | 277 / 320 | — | Paired p = 1.0, level |
| First 300 GSM8K problems | 286 | 283 | 286–293 (vLLM, SGLang, llama.cpp, Strata and others) | Low end of the range |
| Refusals (200 requests) | 2 | 0 | 0–2 | Both on one prompt that 3 other engines also refuse |

Data: [GSM8K](./w7900d-data/gsm_final.md), [long ledger problems](./w7900d-data/ledger.md), [320 questions with an answer key](./w7900d-data/answer_format_320.txt), [46-question sample](./w7900d-data/answer_checks_c1024.md), [first 300 GSM8K](./w7900d-data/gsm300.md)

- Small-sample recheck: on the 46 questions with an answer key in the speed test (retrieval, reasoning, maths chat), at a 1024-token cap we get 40 right, upstream 43, Strata-rdna3 IQ3_XXS 42 (paired against upstream p = 0.25). Of the 3 right only for upstream, 1 hit the cap; in 2 we wrote a wrong answer first and did not restate the value we later worked out. On the 320 questions above this "worked out but not restated" case occurs 26 times for us and 22 for upstream (p = 0.59): no difference ([answer format](./w7900d-data/answer_format_320.txt)).
- The speed test caps answers at 256 tokens, which cuts some answers off. At that cap the 46-question sample above counts 2 runs = 92 answers: we get 78 right, the other engines 80–82. Quality is therefore judged at the 1024 cap (Appendix §2).

## 3. Method

Both we and upstream run speculative decoding; the gap is the time per step. Upstream takes about 84.7 ms per verify step, we take about 9.3 ms ([data](./w7900d-data/competitors.md)). The table goes item by item. "Effect" is what one decode step costs, starting from 9.9 ms, when that item is switched off (the items were measured in a separate set of runs whose baseline step was 9.9 ms) ([data](./w7900d-data/contributions_period.md)). The items interact, so the effects do not add up.

| Optimization | What was slow | What we changed | Effect: step time with it off | Cost |
|---|---|---|---|---|
| Speculative decoding | Without drafts, each forward pass of the large model yields one token | The DFlash2 draft model proposes 8 tokens; the large model checks them in one pass and accepts 3.32 / 3.22 per step on average (4K / 16K) | Upstream has it on too; it sets how many tokens each step yields | Some memory and compute for the draft model |
| Integer dense weights | Dense layers were BF16 (16-bit floating point). Each step checks 8 draft tokens, so every layer is an 8-row matrix product limited by memory bandwidth | Convert dense weights to 8-bit and 4-bit integer copies at load time; kernels written for 8-row inputs | 9.9→33.6 ms | More memory; the accuracy loss is recovered by GPTQ (§5) |
| Expert (MoE) kernels | Each step runs 8 of 256 experts; the stock path launches many kernels and reads more | MXFP4 weights used directly with 8-bit integer activations; shared expert and router in the same kernel | 9.9→15.4 ms | None |
| Fused residual-stream mixing | This model keeps 4 parallel residual streams (hyper-connection): each layer merges them into one input and splits its output back into 4. The stock path does this with many small kernels | Merge, normalize, project and split in one kernel | 9.9→14.4 ms | None |
| Draft confidence cut-off | Draft tokens the small model is unsure of are still checked | Stop checking drafts below confidence 0.25 | 9.9→12.2 ms | None |
| Lower kernel-launch overhead | A step runs over a hundred short kernels, so fixed per-kernel costs weigh heavily | ① Each kernel used to start by waiting for a global memory synchronisation; kernels now refresh the caches they use themselves, so that wait is dropped. ② Kernel code is prefetched into the instruction cache. ③ Weights are read once per step, so they no longer occupy the GPU's 96 MB on-chip cache (Infinity Cache), which is left to data that is read repeatedly | All three together 9.9→12.0 ms | Needs a patched runtime (Appendix §A) |
| Prompt processing (prefill) | Prefill of experts, sparse attention and linear attention used generic slow paths | A dedicated prefill kernel for each of the three | First-token time 4K 1.61→0.60 s, 16K 6.29→2.47 s | None |

First-token [data](./w7900d-data/headline.md) is from a test of 30 prompts × 3 runs.

## 4. How we checked correctness

| Check | Result |
|---|---|
| Full GSM8K, 3 runs | 1261/1319 each time, identical problem by problem; upstream 1250 |
| 8-shot GSM8K (8 solved examples before each problem; long prompts that exercise the prefill kernels) | 1239/1319, no significant difference from earlier versions (p = 0.37) |
| Long ledger problems, 120 at 4K and 120 at 16K | 81 / 84 right, upstream 75 / 79 |
| Distance of the output distribution from the BF16 full-precision reference (KL divergence, lower is better) | 0.0950, upstream 0.1123; top-token agreement 95.50% |
| Deterministic output: the same prompt sent 20 times | One output for each of 5 prompts, identical character by character |
| Refusal recheck: 10 prompts prone to false refusals, 10 cold starts each | 0 refusals; upstream refuses one of them 10 times out of 10 |
| Stress test: 180 requests with every step's output checked for validity | No invalid tokens, no numeric faults |

Data: [GSM8K](./w7900d-data/gsm_final.md), [KL divergence](./w7900d-data/kl.md), [deterministic output](./w7900d-data/determinism.txt), [stress test](./w7900d-data/final_gates.txt)

## 5. Found and fixed: lower accuracy on long ledger problems

- **Problem:** before the fix, accuracy on long ledger problems was clearly below upstream: 59 right at 16K, upstream 79 (p = 0.0012), and below both Strata-rdna3 quantization formats (66 and 75). Neither GSM8K nor the KL divergence showed it.
- **How we found it:** comparing 100 GSM8K problems and 120 ledger problems at 4K and 16K, only the ledger was worse. Re-running with one optimization off at a time traced it to the 4-bit integer copies of the dense layers.
- **Root cause:** three output-side projections (linear-attention output, attention output, shared-expert down projection) were rounded to the nearest 4-bit integer, giving about 8% relative error per matrix product that accumulates across layers. The kernels compute correctly; the error is quantization. KL divergence is measured during prefill, which does not use these copies, so it missed it.
- **Fix:** GPTQ quantization for these 80 weights (calibrated on a short public text; it compensates rounding error column by column), in the same format. Weighted error on the calibration set falls from 9.9e-3 to 2.6e-3 ([data](./w7900d-data/gptq_provenance.txt)). Format and kernels are unchanged, so speed is unchanged; ledger accuracy is back at upstream level.
- **A second problem:** the same prompt gave different outputs on repeats, because one floating-point atomic addition summed in no fixed order. With a fixed-order sum, outputs repeat exactly, at 0.77% more time per step ([data](./w7900d-data/hc3det_cost.txt)). The search is described in Appendix §7.

## 6. Limits and next steps

- Answer quality is level with upstream on 320 questions; the 2–3-question gap on the 46-question sample is small-sample noise.
- Single user only; multi-user throughput not measured yet.
- Tested on one W7900D only; other gfx1100 cards not checked.
- A rare numeric-check warning during startup (about once per 13,000 steps) turned out to be a false positive of the checking tool: in all 9 occurrences the model's logits were correct. The check now reads the logits in one pass (Appendix §9).
- Our integer dense weights differ from the competitors' GGUF quantization, so part of the speed lead comes from reading less data.
