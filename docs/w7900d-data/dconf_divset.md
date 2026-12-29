Draft-confidence cut-off (DCONF) on the diverse set, measured on w56 (the final candidate plus the dropped prefill routing / LM-head alignment), 2 runs per value; disclosure only, DCONF stays 0.25 (`runs/divset/dconf.tsv`; decode = mean of the 5 per-task medians, averaged over the runs).

| DCONF | runs | 4K decode tok/s | 16K decode tok/s | tokens/step 4K / 16K |
|---|---|---|---|---|
| 0.20 | 2 | 350.5 | 353.8 | 3.77 / 3.66 |
| 0.25 | 2 | 359.0 | 354.2 | 3.75 / 3.66 |
| 0.30 | 2 | 353.6 | 350.1 | 3.68 / 3.60 |
| 0.35 | 2 | 347.7 | 346.0 | 3.60 / 3.58 |

Spread of the decode headline across the values (max / min - 1): 3.2% at 4K and 2.4% at 16K. Largest spread between the 2 runs of one value: 2.0% at 4K and 2.6% at 16K, so the spread across values is 1.6x / 0.9x the run-to-run spread. Disclosure only: the production setting stays 0.25.
