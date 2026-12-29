Decode step period over the adopted changes (each row one A/B from `levers.md`, step period ms off -> on; consecutive A/Bs ran on slightly different bases, so the 'on' of one row and the 'off' of the next can differ).

| order | change | experiment | step period ms off -> on |
|---|---|---|---|
| 1 | fewer drafter launches, KV-slot select, sparse-attention splits | rfive | 9.893 -> 9.702 |
| 2 | sparse-attention split count from the kept rows | asii | 9.690 -> 9.637 |
| 3 | SwiGLU inside the drafter GEMV | swig | 9.642 -> 9.618 |
| 4 | gated norm inside the GDN out-projection | gdnchain | 9.625 -> 9.536 |
| 5 | MoE router inside hc3 (CU-mode build) | hcroute_cu | 9.537 -> 9.387 |
| 6 | drafter norm inside its GEMV | dnorm_cu | 9.390 -> 9.344 |
| 7 | W4 GEMV layout and single-pass epilogue | w4v_epi | 9.320 -> 9.044 |
| 8 | hc3 rewrite: native atomics, lean phase B | hc3v1061 | 9.046 -> 8.635 |
| 9 | GDN conv epilogue in one LDS window | gdn_conv_epi | 8.638 -> 8.528 |
| 10 | sparse attention with fewer dependent loads | qsa_lat | 8.570 -> 8.511 |
