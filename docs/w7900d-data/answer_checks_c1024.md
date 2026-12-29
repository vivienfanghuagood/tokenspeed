Answer checks with a 1024-token cap (one run per engine, both lengths, tasks with an answer key; same client and checker as the diverse set; tokenspeed: `runs/divset/requests.tsv` arms k and ku; Strata-rdna3: `competitors/srdna3_iq3_c1024.tsv`, from the comparison owner). finish=length = replies that hit the cap.

| engine | retrieval 4K | retrieval 16K | reasoning 4K | reasoning 16K | chat 4K | chat 16K | total | finish=length |
|---|---|---|---|---|---|---|---|---|
| final candidate | 10/10 | 10/10 | 7/10 | 8/10 | 3/3 | 2/3 | 40/46 | 6/60 |
| upstream tokenspeed (platform fix only) | 10/10 | 10/10 | 8/10 | 9/10 | 3/3 | 3/3 | 43/46 | 6/60 |
| Strata-rdna3 (closest-bytes check), UD-IQ3_XXS | 10/10 | 10/10 | 7/10 | 9/10 | 3/3 | 3/3 | 42/46 | 6/60 |

Paired by item, final candidate vs upstream: only the final correct 0, only upstream correct 3; exact McNemar p = 0.25.

Items only upstream gets right: expected answer (the prompt's key), the final candidate's first and last non-empty lines and the answer the checker took (`runs/divset/c1k_w61_misses.tsv`, from the per-request files):

| item | expected | final candidate, first line | final candidate, last line | checker took | completion tokens | finish | what happened |
|---|---|---|---|---|---|---|---|
| chat-n16384-r5 | 26 | Answer: 4 | ...prepared 54 total hot dogs, and with 40 guests each wanting 2, only 54 - 40 = 14 guests got a second hotdog, meaning 40 - 14 = **26** guests did not get one. | 4 | 250 | stop | the final answer given at the start is wrong; the working reaches the correct value later |
| reasoning-n16384-r7 | Harper | Final answer: Jordan | The person who finished second is **Harper**. | Jordan | 1013 | stop | the final answer given at the start is wrong; the working reaches the correct value later |
| reasoning-n4096-r7 | Casey | Final answer: Emery | This | Emery | 1024 | length | hit the 1024 cap |
