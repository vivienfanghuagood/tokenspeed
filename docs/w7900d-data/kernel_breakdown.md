Decode steps in the window: before 30, after 30 (route_kernel calls / 40).
Times are GPU kernel time per decode step under the profiler (ms).

| kernel | before | after | calls/step (after) |
|---|---|---|---|
| w4v_kernel | 2.33 | 2.44 | 93 |
| moe_gu2s_kernel | 2.04 | 2.02 | 40 |
| hc3_kernel | 2.00 | 1.85 | 78 |
| moe_down2s_kernel | 1.26 | 1.22 | 40 |
| w4a8f_kernel | 0.64 | 0.42 | 21 |
| _triton_qsa_sparse_attention_kernel | 0.53 | 0.53 | 10 |
| _gdn_verify_kernel | 0.49 | 0.49 | 30 |
| route_kernel | 0.40 | 0.41 | 40 |
| retained_conv1d_update_kernel | 0.18 | - | - |
| _sel3_kernel | 0.17 | 0.17 | 10 |
| _rmsnorm_gated_rows_kernel | 0.16 | 0.16 | 30 |
| w8a8f_kernel | 0.14 | 0.14 | 14 |
| _dattn_kernel | 0.12 | 0.11 | 5 |
| _qwen4_exp_qsa_compress_and_store_kernel | 0.06 | 0.06 | 10 |
| _qwen4_exp_qsa_score_blocks_kernel | 0.06 | 0.06 | 10 |
| __amd_rocclr_copyBuffer | 0.05 | 0.04 | 14 |
| **all kernels (GPU busy)** | 11.51 | 10.82 | |

| group | before ms | after ms | after share of busy |
|---|---|---|---|
| MoE (router, gate_up, down) | 3.70 | 3.65 | 34% |
| dense W4/W8 GEMV (projections, LM head) | 3.11 | 3.00 | 28% |
| hyper-connection (hc3) | 2.00 | 1.85 | 17% |
| GDN linear attention (verify, conv, gated norm) | 0.83 | 0.64 | 6% |
| QSA sparse attention + indexer + drafter attention | 0.99 | 0.99 | 9% |
| everything else (sampling, drafter glue, copies, small ops) | 0.87 | 0.68 | 6% |
