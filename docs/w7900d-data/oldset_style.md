Old set, opening style of the answers and tokens per verify step (`runs/answers/final.tsv`, `runs/answers/final_w56.tsv`; 30 prompts x 3 servers per length; a prompt counts as bold-header when most of its 3 answers open with `**`).

| build | prompt | decode tok/s | prompts with bold-header answers | tokens/step, bold-header answers | tokens/step, "Here are" answers |
|---|---|---|---|---|---|
| w57 | 4K | 264.5 | 7/30 | 2.24 | 2.47 |
| w57 | 16K | 254.2 | 14/30 | 2.19 | 2.54 |
| w56 | 4K | 263.5 | 10/30 | 2.27 | 2.47 |
| w56 | 16K | 262.1 | 8/30 | 2.19 | 2.55 |

Step period of the same gate runs (100-step windows, `runs/prefill/periods_*_gate.txt`):

- w57: mean 8.886 ms over 199 windows (range 8.42-9.38).
- w56: mean 8.897 ms over 193 windows (range 8.44-9.44).

16K decode tok/s per gate GPU: w57 GPU 0 254.9, GPU 1 253.3, GPU 3 254.2; w56 GPU 0 261.7, GPU 1 261.3, GPU 3 263.2.

Diverse set, the same two builds on the competitor card (`runs/divset/requests.tsv`, arms c57 and ac; mean of task medians averaged over 2 runs): w57 352.0 / 350.7, w56 356.1 / 355.7 tok/s at 4K / 16K (-1.1% / -1.4%); on the gate cards (arms b57 and a): +0.6% / -0.4%; old set at 16K: -3.0%.
