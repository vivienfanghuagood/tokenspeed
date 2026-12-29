Leave-one-out at the round-2 final set (from `contributions.md`, `runs/ablation.tsv`; step period = replay start to replay start, eager work included).

| 关掉的部分 | 运行次数 | 步周期 ms | 增加 ms |
|---|---|---|---|
| 不关（第二轮最终配置） | 6 | 9.892 |  |
| 量化稠密 GEMV（W8/W8A8/W4A8/W4V，BF16 多行） | 3 | 33.636 | +23.743 |
| MoE 解码 kernel（MXFP4 x A8，共享专家并入，融合 router） | 3 | 15.368 | +5.476 |
| hyper-connection kernel（hc_mix、hc3） | 3 | 14.416 | +4.524 |
| 草稿置信度截断及其 token 掩码路径 | 3 | 12.247 | +2.354 |
| 派发与代码驻留（去掉 AQL acquire、自失效、代码预热、权重不在 Infinity Cache 中分配） | 3 | 12.040 | +2.148 |
| 注意力侧 kernel（DSA top-k 选择、词表 top-k、草稿注意力、QSA gate） | 3 | 11.132 | +1.240 |
| Gluon GDN verify（+ in_proj 收尾中的卷积） | 3 | 10.989 | +1.097 |
| 草稿侧融合（草稿词表前缀、selector/walk/publish 融合、给草稿模型的目标隐藏状态拷贝） | 3 | 10.383 | +0.491 |
