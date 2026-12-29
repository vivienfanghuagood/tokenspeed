Per-task decode medians on the diverse set (`runs/divset/requests.tsv`), median over all requests of the build and task; tokens/step is the mean of the server's per-request accepted tokens per verify step.

| task | prompt | upstream decode | upstream tok/step | final decode | final tok/step | final out tokens (mean) |
|---|---|---|---|---|---|---|
| chat | 4K | 39.2 | 3.90 | 335.5 | 3.75 | 206 |
| code | 4K | 34.5 | 3.39 | 336.1 | 3.32 | 256 |
| reasoning | 4K | 61.3 | 5.48 | 477.2 | 5.23 | 149 |
| retrieval | 4K | 36.0 | 3.37 | 336.8 | 3.23 | 231 |
| summary | 4K | 35.5 | 3.39 | 302.1 | 3.03 | 256 |
| chat | 16K | 38.5 | 4.00 | 321.9 | 3.73 | 234 |
| code | 16K | 42.4 | 3.70 | 361.0 | 3.67 | 256 |
| reasoning | 16K | 57.2 | 5.14 | 471.5 | 5.10 | 146 |
| retrieval | 16K | 34.3 | 3.14 | 288.4 | 2.94 | 234 |
| summary | 16K | 30.8 | 2.97 | 284.7 | 2.83 | 256 |
