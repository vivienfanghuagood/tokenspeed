Answer checks with a 1024-token cap (one run per engine, both lengths, tasks with an answer key; same client and checker as the diverse set; tokenspeed: `runs/divset/requests.tsv` arms k and ku; Strata-rdna3: `competitors/srdna3_iq3_c1024.tsv`, from the comparison owner). finish=length = replies that hit the cap.

| 引擎 | 检索 4K | 检索 16K | 推理 4K | 推理 16K | 对话 4K | 对话 16K | 合计 | 写满上限 |
|---|---|---|---|---|---|---|---|---|
| 最终候选 | 10/10 | 10/10 | 7/10 | 8/10 | 3/3 | 2/3 | 40/46 | 6/60 |
| 上游 tokenspeed（仅平台修复） | 10/10 | 10/10 | 8/10 | 9/10 | 3/3 | 3/3 | 43/46 | 6/60 |
| Strata-rdna3（字节数最接近的对照），UD-IQ3_XXS | 10/10 | 10/10 | 7/10 | 9/10 | 3/3 | 3/3 | 42/46 | 6/60 |

Paired by item, final candidate vs upstream: only the final correct 0, only upstream correct 3; exact McNemar p = 0.25.

Items only upstream gets right: expected answer (the prompt's key), the final candidate's first and last non-empty lines and the answer the checker took (`runs/divset/c1k_w61_misses.tsv`, from the per-request files):

| 题目 | 标准答案 | 最终候选的第一行 | 最终候选的最后一行 | 检查器取到的答案 | 输出 token 数 | 结束原因 | 情况 |
|---|---|---|---|---|---|---|---|
| chat-n16384-r5 | 26 | Answer: 4 | ...prepared 54 total hot dogs, and with 40 guests each wanting 2, only 54 - 40 = 14 guests got a second hotdog, meaning 40 - 14 = **26** guests did not get one. | 4 | 250 | stop | 开头给出的最终答案错误，后续推理才得到正确值 |
| reasoning-n16384-r7 | Harper | Final answer: Jordan | The person who finished second is **Harper**. | Jordan | 1013 | stop | 开头给出的最终答案错误，后续推理才得到正确值 |
| reasoning-n4096-r7 | Casey | Final answer: Emery | This | Emery | 1024 | length | 写满 1024 上限 |
