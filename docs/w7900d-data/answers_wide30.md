| configuration | prompt | requests | decode tok/s | tokens/step | refusals | retrieval pass | first 64 tokens = reference |
|---|---|---|---|---|---|---|---|
| round-4 final set | 4K | 90 | 234.2 | 2.428 | 3 | 90 | 0/90 |
| round-4 final set | 16K | 90 | 233.9 | 2.469 | 3 | 90 | 10/90 |
| this branch, every TSW7 switch off | 4K | 30 | 61.2 | 2.564 | 1 | 30 | 30/30 |
| this branch, every TSW7 switch off | 16K | 30 | 62.3 | 2.648 | 0 | 30 | 30/30 |
