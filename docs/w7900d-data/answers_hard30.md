| configuration | prompt | requests | decode tok/s | tokens/step | refusals | retrieval pass | first 64 tokens = reference |
|---|---|---|---|---|---|---|---|
| round-4 final set before W4V_SWIGLU and GDN_CHAIN | 4K | 90 | 234.2 | 2.428 | 3 | 90 | 0/90 |
| round-4 final set before W4V_SWIGLU and GDN_CHAIN | 16K | 90 | 233.9 | 2.469 | 3 | 90 | 10/90 |
| round-4 final set, WGP-mode hc3 | 4K | 90 | 237.0 | 2.426 | 3 | 90 | 0/90 |
| round-4 final set, WGP-mode hc3 | 16K | 90 | 236.5 | 2.473 | 3 | 90 | 11/90 |
| round-4 final set, CU-mode hc3 (hardened) | 4K | 90 | 238.7 | 2.438 | 3 | 90 | 0/90 |
| round-4 final set, CU-mode hc3 (hardened) | 16K | 90 | 234.2 | 2.437 | 3 | 90 | 7/90 |
| + w4v single-pass epilogue + hc3 V=1061 (withdrawn) | 4K | 90 | 260.4 | 2.433 | 3 | 90 | 0/90 |
| + w4v single-pass epilogue + hc3 V=1061 (withdrawn) | 16K | 90 | 259.2 | 2.486 | 3 | 90 | 6/90 |
| hardened build + HC3_ROUTE + DRAFT_NORM_GEMV | 4K | 90 | 244.2 | 2.457 | 3 | 90 | 0/90 |
| hardened build + HC3_ROUTE + DRAFT_NORM_GEMV | 16K | 90 | 239.5 | 2.456 | 3 | 90 | 9/90 |
| hardened build + HC3_ROUTE | 4K | 90 | 241.9 | 2.445 | 3 | 90 | 0/90 |
| hardened build + HC3_ROUTE | 16K | 90 | 238.2 | 2.454 | 3 | 90 | 9/90 |
| this branch, every TSW7 switch off | 4K | 30 | 61.2 | 2.564 | 1 | 30 | 30/30 |
| this branch, every TSW7 switch off | 16K | 30 | 62.3 | 2.648 | 0 | 30 | 30/30 |
| pre-V=1061 hc3 + TRANS-use wait + w4v and GDN conv epilogues (all gates) | 4K | 90 | 247.9 | 2.396 | 3 | 90 | 0/90 |
| pre-V=1061 hc3 + TRANS-use wait + w4v and GDN conv epilogues (all gates) | 16K | 90 | 248.9 | 2.461 | 3 | 90 | 10/90 |
| hc3 V=1061 + TRANS-use wait + w4v and GDN conv epilogues (all gates) | 4K | 90 | 264.0 | 2.443 | 3 | 90 | 0/90 |
| hc3 V=1061 + TRANS-use wait + w4v and GDN conv epilogues (all gates) | 16K | 90 | 259.9 | 2.460 | 3 | 90 | 10/90 |
