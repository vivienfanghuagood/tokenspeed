# Radeon PRO W7900D 单用户解码优化报告

本报告记录单卡 Radeon PRO W7900D（gfx1100）上 Qwen4-35B-A3B（MXFP4）+ DFlash2 投机解码的单用户解码优化：每个解码步从
10.87 ms 降到 10.00 ms（第一轮），再降到 9.77 ms（第二轮，第 9 节）。4K 提示词的解码速度从约 231 提升到 249.4 tok/s，再到
257.1 tok/s。

下文所有数字都取自 [`w7900d-data/`](./w7900d-data/README.md) 中的文件。标注“生成”的表格直接复制自
`tools/w7900d/report/regen.sh` 的输出，该脚本从逐次运行的原始文件重建这些表。微基准数字来自
[`w7900d-data/lab-notes.md`](./w7900d-data/lab-notes.md)，内容是每次运行时基准输出的转录。

英文版：[w7900d-optimization-report.md](./w7900d-optimization-report.md)。

## 1. 环境

| 项目 | 值 |
|---|---|
| GPU | 一张 Radeon PRO W7900D（gfx1100，RDNA3，48 GB），TP1，batch 1 |
| 软件 | ROCm 7.2.1，torch 2.14.1+rocm7.2，上游提交 65ce34fba 加本分支 |
| 目标模型 | `amd/Qwen4-35B-A3B-Quark-MXFP4` |
| 投机解码 | DFlash2 草稿模型（5 层，block size 8，selector rank 256，top-k 16），8 token 验证窗口 |
| 服务 | `tools/w7900d/serve.sh` + `tools/w7900d/flags_best.env`；每个解码步是一次 HIP graph 回放 |
| 负载 | Strata 冻结的英文提示词（v2），4096 和 16384 token，贪心，关闭思考，输出 256 token |
| 解码 tok/s | 客户端计时：每个请求（输出 token 数 − 1）/（最后一个块时间 − 第一个块时间） |
| 步时间 | `TSW7_STEP replay_gpu`：每 100 步一次解码 graph 回放的平均 GPU 时间；报告值取每次运行的前 100 个解码步（客户端预热请求，短上下文） |

本分支的所有改动都受 `TSW7_*` 环境变量控制，默认关闭。测量所用的完整开关列表见
`tools/w7900d/flags_best.env`，从源码运行的方法见
`tools/w7900d/README.md`。本分支全新检出后的一次运行记录在 `w7900d-data/fresh_clone_check.txt`
（回放 9.98 ms，4K / 16K 解码 234.2 / 223.5 tok/s，检索检查全部通过）。
之后在 3 张卡上交替运行全新检出和测量所用的代码树（`runs/fresh_vs_measured.tsv`，生成 `summary.md`）：全新检出 9 次，
4K 249.3 / 16K 227.0 tok/s；测量代码树 6 次，251.7 / 224.5。回放均值分别为 10.438 和 9.975 ms；其中一次全新检出的第一个窗口
是 13.86 ms（当时另外两张卡的服务正在启动），其余八次在 9.95-10.08 ms。

### 测量方法

- 每次运行一个服务进程。每次运行 4K 提示词发两次、16K 提示词发两次，该次运行的 4K 或 16K 数字取两次请求的中位数。
- A/B 对比使用三张 GPU。每张卡按交替顺序跑各组（off、on、on、off，3-4 组时轮换顺序），每组在每张卡上都跑过。“n” 是每组的
  服务运行次数。每次运行是独立进程，不在同一张卡上做跨进程对比。
- **决策看步时间（replay ms），不看 4K tok/s。** 配置不变时，单次运行的 4K tok/s 波动约 ±15%（第 5 节）。16K 数字和接受数是
  辅助检查。
- **从第四轮起，接受率用多提示词检查。** 4K 和 16K 数字各来自一个提示词。不是逐位相同的改动（归约顺序不同、末位几处差异）可能让第一个
  贪心 token 翻转，此后该组每次运行都走另一条同样正确的续写，草稿更容易或更难被接受。第四轮遇到两次：步更快了，4K 每步 token 却降了
  6-14%，4K 回答的开头标题也变了。所以非逐位相同的改动另做多提示词检查：100 道 GSM8K 题逐条发送（流式、贪心），每组 3 个服务
  （`tools/w7900d/bench/multi_prompt.py`，`w7900d-data/multi_prompt.md`）。300 条轨迹里，一个回答翻转不再决定结果。
- **从第四轮起，主结果用宽提示词集。** 原基准每个长度只有两个提示词（种子 0 和 1），本分支把 4K 种子 1 回答成拒答，而拒答的草稿接受快得多
  （第 11 节）。主结果改为每个长度 10 个不同的冻结提示词（种子 0-9；种子 3-9 用 `tools/w7900d/bench/freeze_more_prompts.py` 冻结，哈希见
  `w7900d-data/frozen_prompts_wide.txt`），每个服务各发一次，每个配置 3 个服务，并统计拒答数和与上游路径前 64 个 token 的一致率
  （`tools/w7900d/bench/collect_answers.py`，`w7900d-data/answers_wide.md`）。
- **草稿置信度阈值固定**为 TSW7_DCONF=0.25（第一轮设定），不针对基准提示词调整；收益只能来自 kernel、启动次数、带宽和融合。
- `production_nostats` 之前的实验开着 `TSW7_DCONF_STATS=1`（接受统计），每步多几个小 kernel，所以这些文件里的绝对值略低。只在同一
  文件内比较各组。

## 2. 结果

**主结果（宽提示词集，第四轮）。** 生成（`w7900d-data/answers_wide.md`，`runs/answers/wide.tsv`）：每个长度 10 个不同的冻结
提示词（基准种子 0-9），每个服务各发一次，每个配置 3 个服务；每个回答都做检索检查；“refusals”统计以拒答开头的回答；最后一列是
前 64 个 token 与上游路径对同一提示词的回答相同的比例。

| configuration | prompt | requests | decode tok/s | tokens/step | refusals | retrieval pass | first 64 tokens = reference |
|---|---|---|---|---|---|---|---|
| round-4 final set | 4K | 30 | 234.5 | 2.425 | 3 | 30 | 0/30 |
| round-4 final set | 16K | 30 | 234.4 | 2.474 | 0 | 30 | 1/30 |
| round-2 final set | 4K | 30 | 236.6 | 2.493 | 3 | 30 | 0/30 |
| round-2 final set | 16K | 30 | 228.4 | 2.447 | 0 | 30 | 2/30 |
| round-4 final set, TOPK_TRITON off | 4K | 30 | 218.5 | 2.482 | 0 | 30 | 4/30 |
| round-4 final set, TOPK_TRITON off | 16K | 30 | 216.3 | 2.507 | 0 | 30 | 14/30 |
| this branch, every TSW7 switch off | 4K | 30 | 61.0 | 2.546 | 0 | 30 | 30/30 |
| this branch, every TSW7 switch off | 16K | 30 | 61.0 | 2.583 | 0 | 30 | 30/30 |

第四轮最终配置在这个集合上 4K 解码 234.5 tok/s、16K 234.4 tok/s。它的拒答全部是同一个提示词（4K 种子 1），3 个服务各一次；上游路径
没有拒答（第 11 节“基准的构成”）。

每个长度 30 个提示词（种子 0-29），生成（`w7900d-data/answers_wide30.md`，`runs/answers/wide30.tsv`）：

| configuration | prompt | requests | decode tok/s | tokens/step | refusals | retrieval pass | first 64 tokens = reference |
|---|---|---|---|---|---|---|---|
| round-4 final set | 4K | 90 | 234.2 | 2.428 | 3 | 90 | 0/90 |
| round-4 final set | 16K | 90 | 233.9 | 2.469 | 3 | 90 | 10/90 |
| this branch, every TSW7 switch off | 4K | 30 | 61.2 | 2.564 | 1 | 30 | 30/30 |
| this branch, every TSW7 switch off | 16K | 30 | 62.3 | 2.648 | 0 | 30 | 30/30 |

加入 W4V_SWIGLU 和 GDN_CHAIN 之前：4K 234.2 tok/s、16K 233.9 tok/s；两者都加上、WGP 模式构建：237.0 / 236.5。此后所有 hc3 启动都按
CU 模式编译（第 11 节：WGP 模式的 hc3 有罕见的输出损坏）。生成，`w7900d-data/answers_hard30.md`：

| configuration | prompt | requests | decode tok/s | tokens/step | refusals | retrieval pass | first 64 tokens = reference |
|---|---|---|---|---|---|---|---|
| round-4 final set before W4V_SWIGLU and GDN_CHAIN | 4K | 90 | 234.2 | 2.428 | 3 | 90 | 0/90 |
| round-4 final set before W4V_SWIGLU and GDN_CHAIN | 16K | 90 | 233.9 | 2.469 | 3 | 90 | 10/90 |
| round-4 final set, WGP-mode hc3 | 4K | 90 | 237.0 | 2.426 | 3 | 90 | 0/90 |
| round-4 final set, WGP-mode hc3 | 16K | 90 | 236.5 | 2.473 | 3 | 90 | 11/90 |
| round-4 final set, CU-mode hc3 (hardened) | 4K | 90 | 238.7 | 2.438 | 3 | 90 | 0/90 |
| round-4 final set, CU-mode hc3 (hardened) | 16K | 90 | 234.2 | 2.437 | 3 | 90 | 7/90 |
| + w4v single-pass epilogue + hc3 V=1061 | 4K | 90 | 260.4 | 2.433 | 3 | 90 | 0/90 |
| + w4v single-pass epilogue + hc3 V=1061 | 16K | 90 | 259.2 | 2.486 | 3 | 90 | 6/90 |
| pre-V=1061 hc3 + TRANS-use wait + w4v and GDN conv epilogues (all gates) | 4K | 90 | 247.9 | 2.396 | 3 | 90 | 0/90 |
| pre-V=1061 hc3 + TRANS-use wait + w4v and GDN conv epilogues (all gates) | 16K | 90 | 248.9 | 2.461 | 3 | 90 | 10/90 |
| hc3 V=1061 + TRANS-use wait + w4v and GDN conv epilogues (all gates) | 4K | 90 | 264.0 | 2.443 | 3 | 90 | 0/90 |
| hc3 V=1061 + TRANS-use wait + w4v and GDN conv epilogues (all gates) | 16K | 90 | 259.9 | 2.460 | 3 | 90 | 10/90 |
| hardened build + HC3_ROUTE + DRAFT_NORM_GEMV | 4K | 90 | 244.2 | 2.457 | 3 | 90 | 0/90 |
| hardened build + HC3_ROUTE + DRAFT_NORM_GEMV | 16K | 90 | 239.5 | 2.456 | 3 | 90 | 9/90 |
| hardened build + HC3_ROUTE | 4K | 90 | 241.9 | 2.445 | 3 | 90 | 0/90 |
| hardened build + HC3_ROUTE | 16K | 90 | 238.2 | 2.454 | 3 | 90 | 9/90 |
| this branch, every TSW7 switch off | 4K | 30 | 61.2 | 2.564 | 1 | 30 | 30/30 |
| this branch, every TSW7 switch off | 16K | 30 | 62.3 | 2.648 | 0 | 30 | 30/30 |

> **状态：主结果 4K 264.0 tok/s、16K 259.9 tok/s**（每个长度 30 个提示词、3 个服务，各 90 个请求；每个长度拒答 3/90，检索 90/90 通过；
> `answers_hard30.md` 中“hc3 V=1061 + TRANS-use wait”一行）。构建：hc3 V=1061 并在内联汇编中加上 gfx11 的 TRANS 使用等待，加 w4v 单遍收尾、
> GDN conv 收尾和 tripwire。它通过了全部门槛（`hc3_fix_gates.txt`）：静态扫描 0 处未保护的内联汇编 TRANS 读取、180 请求门槛、守卫 3 × 60、
> 完整 GSM8K 3 次（1273 / 1265 / 1273，满分 1319；与之前构建配对 p >= 0.11）和开守卫 3 次、混合长度 6 × 60，没有任何守卫或 tripwire 记录。
> 不含 hc3 V=1061 的同一构建（之前的 hc3 文件加等待）也通过了全部门槛，为 247.9 / 248.9。之前的 260.4 / 259.2（hc3 V=1061，无等待）已撤回：
> 那个构建偶发在输入有限时写出非有限的 hc3 输出行（`hc3v1061_guard_trip.txt`；根因见优化报告第 12 节）。上游代码只加 gfx1100 平台修复，
> 在同一集合上为 27.9 / 28.0（`answers_upstream_base.md`）；之前引用的 61.2 / 62.3 是本分支运行时关掉所有 TSW7 开关的结果。

**主结果：4K 260.4 tok/s，16K 259.2 tok/s**（第四轮最终配置，加固构建加 HC3_ROUTE、DRAFT_NORM_GEMV、w4v 单遍收尾和 hc3 V=1061；
每个长度 30 个提示词，3 个服务，180 个请求无无效 token；完整 GSM8K 1274/1319，改动前的构建 1270/1319）。w4v 和 hc3 两项改动之前：
244.2 / 239.5；只加 HC3_ROUTE：241.9 / 238.2；两者都不加的加固构建：238.7 / 234.2。之前的 237.0 / 236.5 来自 WGP 模式构建，它在压力测试下约每 1500 万次启动
损坏一次 hc3 输出分块（第 11 节）。加固构建假定每卡只有一个流：在别的队列的内核旁边，它的 hc3 网格可能死锁，此时主机看门狗会中止
进程并报告。
拒答：本分支 2/60 个提示词（4K 种子 1、16K 种子 22，每个服务都如此），上游 1/60（4K 种子 19），是不同的提示词；拒答在两边都有，
属于第一个 token 的近似打平（门槛通过，比上游多一个提示词）。

**已被取代：两个种子的合并结果。** 下表以及第 3-10 节里所有 4K 数字都来自原来每个长度两个提示词（种子 0 和 1）的基准。本分支的所有
配置都把 4K 种子 1 回答成拒答，而拒答的草稿接受率比正常回答高得多，所以这些 4K 数字是一次回答加一次拒答的平均，高估了 4K 速度；
250+ tok/s 的数字（249.4、257.1、266.6）不能作为主结果。只看种子 0：240.1 tok/s（带 QSA_AS 的第四轮配置）、239.4（最终配置）。
16K 合并结果不受影响（两个 16K 提示词都正常回答）。

生成（`w7900d-data/summary.md` 的汇总行，两个种子的基准）：

| 配置 | 运行次数 | replay ms（各次最小-最大） | 4K 解码 tok/s（各次最小-最大） | 16K 解码 tok/s |
|---|---|---|---|---|
| 当天起点（W4V 关） | 6 | 10.980 (10.95-11.04) | 231.0 (220.3-246.3) | 207.4 |
| 最终配置 | 24 | 10.001 (9.93-10.05) | 249.4 (207.7-279.7) | 228.0 |
| 第二轮最终配置（第 9 节） | 24 | 9.767 (9.67-9.83) | 257.1 (234.3-277.3) | 230.4 |
| 第四轮 QSA_AS=64:4 版本（第 11 节） | 24 | 9.592 (9.48-9.69) | 266.6 (244.0-288.6) | 236.8 |
| 第四轮最终配置（第 11 节） | 24 | 9.549 (9.49-9.63) | 257.4 (241.7-274.8) | 238.9 |

最终配置汇总了所有用最终开关集的运行：`final2`（3 组 × 3 卡）、`conv_fuse` 的 on 组、`hc3_gs2` 的 off 组，以及
`dconf_sweep4_partial` 的 0.25 组。

第 3 节各项的步时间基线是 10.867 ms，即 `hc_tm+dvocab+tapcopy` 实验的 off 组（W4V 已开）。当天起点是 10.980 ms（`w4v` 的
off 组）。

### 优化前后的步时间分解

生成（`w7900d-data/kernel_breakdown.md`）。数据是 4K 提示词上一个 30 步解码窗口的 torch profiler kernel 合计。“优化前”是
W4V 已开的状态（每次回放约 10.87 ms），“优化后”是最终配置。profiler 给每个 kernel 加了开销，所以每步忙时间比回放时间高 6-8%。

| 类别 | 优化前 ms/步 | 优化后 ms/步 | 优化后占忙时间 |
|---|---|---|---|
| MoE（router、gate_up、down） | 3.70 | 3.65 | 34% |
| 稠密 W4/W8 GEMV（投影、LM head） | 3.11 | 3.00 | 28% |
| hyper-connection（hc3） | 2.00 | 1.85 | 17% |
| GDN 线性注意力（verify、conv、gated norm） | 0.83 | 0.64 | 6% |
| QSA 稀疏注意力 + indexer + 草稿注意力 | 0.99 | 0.99 | 9% |
| 其余（采样、草稿胶水代码、拷贝、小算子） | 0.87 | 0.68 | 6% |
| **全部 kernel（GPU 忙时间）** | 11.51 | 10.82 | |

最大的十个 kernel：

| kernel | 优化前 | 优化后 | 每步调用次数（优化后） |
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

`w4v_kernel` 变大，是因为它接管了 10K 形状的 GEMM（原来在 `w4a8f`）和 GDN conv（原来在 `retained_conv1d_update`）。
“其余”类别的下降主要来自融合后的草稿置信度 kernel。

## 3. 保留的优化

生成（`w7900d-data/levers.md`）。“ms/步”是每次运行前 100 个解码步的回放时间，“n”是每组运行次数。

| 优化 | 实验 | n | ms/步 off -> on | 变化 ms | 4K tok/s off -> on | 16K tok/s off -> on |
|---|---|---|---|---|---|---|
| W4V | w4v | 6/6 | 10.980 -> 10.860 | -0.120 | 231.0 -> 223.0 | 207.4 -> 209.4 |
| W4V_10K | w4v_10k | 6/6 | 10.868 -> 10.850 | -0.018 | 228.6 -> 240.6 | 206.6 -> 210.1 |
| HC3_TM + DVOCAB + TAPCOPY | hc_tm+dvocab+tapcopy | 6/6 | 10.867 -> 10.360 | -0.507 | 241.4 -> 224.8 | 209.7 -> 218.2 |
| DCONF_FUSED | dconf_fused | 6/6 | 10.298 -> 10.172 | -0.126 | 249.5 -> 244.5 | 218.8 -> 226.2 |
| QSA_GATE | qsa_gate | 6/6 | 10.145 -> 10.137 | -0.008 | 246.9 -> 250.5 | 220.6 -> 225.5 |
| QI_CFG / DN_CFG | moe_cfg | 6/6 | 10.137 -> 10.113 | -0.024 | 251.5 -> 246.1 | 221.9 -> 234.1 |
| CONV_FUSE | conv_fuse | 6/6 | 10.097 -> 10.012 | -0.085 | 245.7 -> 247.0 | 227.2 -> 227.7 |

只缩短步时间的优化（例如 W4V），其 4K tok/s 列也会上下浮动。这是第 5 节说的运行间波动，不是优化本身的效果。

从 10.867 ms 起，各项步时间变化合计 -0.750 ms。剩下的大部分来自关掉 `TSW7_DCONF_STATS`：`hc_tm+dvocab+tapcopy` 的 on 组
（带统计）是 10.360 ms，`production_nostats` 是 10.263 / 10.287 ms。这两个数来自不同实验，不是 A/B 结果。

### 各项优化的内容

**TSW7_W4V：激活放在标量寄存器里的 bf16 W4 GEMV（-0.120 ms）。** M=8（验证窗口）时，原来的 W4A8 GEMV 受 `v_dot4` 吞吐限制，
不是受带宽限制。gfx1100 指令吞吐微基准显示：WMMA 要到 M=16 才划算；VOPD 指令 `v_dual_dot2acc_f32_bf16` 只有两半读同一个
标量寄存器时才能跑满双发射。新 kernel 把 8 行激活放在 SGPR 里，每个 lane 负责两行权重，让 VOPD 两半共用同一个激活；Q4 反量化到
bf16 每对只要一条 `v_and_or`。当草稿置信度截断只保留 4 行或更少时，走 4 token 路径。同进程实测，原生产 kernel -> W4V，单位 µs
（保留 8 行 / 4 行）：12352×2048 28.7/25.3 -> 24.8/24.6，2048×4096 16.7/13.8 -> 13.6/12.9，LM head 478.6/444.6 ->
436.7/434.1。K=2048 时 N ≤ 4096 的形状 CTA 太少，仍走旧 kernel。相对误差 2-3e-3，W4A8 是 5-6e-3，因为 W4V 不把激活量化成 int8。

**TSW7_W4V_10K（-0.018 ms）。** 把 10240×2048 / 2048×10240 两个 GEMM（每步各一次）也交给 W4V：24.1 -> 20.9 µs，
42.7 -> 24.5 µs。

**TSW7_HC3_TM、TSW7_DVOCAB=131072、TSW7_TAPCOPY（合计 -0.507 ms）。** 三项作为一批测量。其中两个大项也单独测过
（`hc_tm_vs_dvocab`，n=4）：只开 HC3_TM -0.265 ms，只开第一版 DVOCAB -0.291 ms。

- *HC3_TM。* 草稿置信度截断（`TSW7_DCONF`）标记 8 行验证中哪些值得算。融合的 hyper-connection kernel `hc3` 现在用标量 load
  读保留行数（向量 load 会把寄存器从 238 提到 245，掉一档 occupancy），两个阶段都跳过被截掉的行。基准：保留 8 行时 23.1 ->
  22.7 µs，保留 3 行时 20.3 µs。保留行逐位一致。被截掉的行原来没有初始化，后续 WMMA tile 里 NaN × 0 会把输出弄坏；现在输出是
  每个 mixer 一份、初始化为零的常驻 buffer。
- *DVOCAB。* DFlash2 草稿模型用共享的 LM head 给候选 token 打分。DVOCAB 把草稿候选限制在词表前 131072 行。英文提示词里的
  token id 0% ≥ 96K；中文文本里 3% ≥ 128K。验证步仍然用完整词表，所以输出不变，只是罕见 token 拿不到草稿。候选必须保持有序
  （第一版没排序，每步 token 数少了 4.5%），所以 DVOCAB 复用了有序的分片 top-k 合并。
- *TAPCOPY。* 目标模型各层的 hidden state tap 直接写进草稿模型的输入块，不再经过 clone。单独测在噪声内（-0.005 ms，n=6），
  逐位一致；因为省掉了拷贝，所以保留在这一批里。

**TSW7_DCONF=0.25（阈值重调）。** 被截掉的行变便宜后，重新扫了置信度阈值（生成 `summary.md`，4K / 16K 解码 tok/s；每组 n=4，
第 4 轮 n=3-4）：

| 扫描 | 阈值 | 4K | 16K |
|---|---|---|---|
| dconf_sweep1（HC3_TM/DVOCAB 之前） | 0.2 / 0.3 / 0.4 | 214.4 / 233.2 / 223.2 | 209.9 / 219.3 / 206.0 |
| dconf_sweep2 | 0.25 / 0.3 / 0.35 | 241.7 / 237.1 / 237.5 | 220.9 / 215.7 / 212.5 |
| dconf_sweep3 | 0.15 / 0.2 / 0.25 | 236.0 / 240.9 / 247.1 | 215.6 / 218.3 / 217.2 |
| dconf_sweep4_partial | 0.22 / 0.25 / 0.28 | 249.8 / 247.4 / 249.2 | 227.9 / 231.0 / 226.4 |

0.22 到 0.28 之间曲线是平的，保留 0.25。阈值越高步越短（第 2 轮：0.25 / 0.3 / 0.35 分别为 10.422 / 10.348 / 10.242 ms），
但保留的 token 也越少。

**TSW7_DCONF_FUSED（-0.126 ms，现默认开）。** 草稿置信度的记账（写置信度、生成行掩码、截断接受数）原来是一串 torch 小算子，
现在是三个 Triton kernel。

**TSW7_QSA_GATE（-0.008 ms）。** 注意力输出门在 QSA merge kernel 内完成，不再单独跑一个逐元素 kernel。结果逐位一致。收益
很小，但减少了 graph 节点（见第 8 节）。

**TSW7_QI_CFG=16:8:8、TSW7_DN_CFG=8:8:4（-0.024 ms）。** 重新调了两个 MoE kernel 的启动形状。之前的调优用的是均衡的合成路由，
这次用真实请求录下来的路由回放。gate_up 36.1 -> 34.5-35.5 µs，down 23.2 -> 21.9 µs。

**TSW7_CONV_FUSE（-0.085 ms）。** GDN（线性注意力）层的因果卷积（宽度 4）+ SiLU 和 conv 状态环形缓冲更新，改在 `in_proj`
W4V GEMM 的 epilogue 里做，原来是单独一个 kernel。与 `retained_conv1d_update` 对比的单元测试逐位一致（输出和环形状态），
覆盖 seed/ring 头和不完整窗口。基准：in_proj + conv 26.7 µs -> 融合后 23.3 µs。

## 4. 放弃的优化

做过 A/B 的，生成（`w7900d-data/levers.md`）：

| 优化 | 实验 | n | ms/步 off -> on | 变化 ms | 4K tok/s off -> on | 16K tok/s off -> on | 原因 |
|---|---|---|---|---|---|---|---|
| W4V_ALLM：M<8 的草稿 GEMM 也走 W4V | w4v_allm | 6/6 | 10.862 -> 11.100 | +0.238 | 231.1 -> 229.5 | 208.8 -> 212.2 | 变慢 |
| MOE_QI=0：激活量化单独做 | moe_qi | 6/6 | 10.840 -> 11.040 | +0.200 | 222.5 -> 223.0 | 213.9 -> 208.2 | 模型内变慢（冷缓存微基准曾判断它更快） |
| 草稿词表重映射到 40192 个 id | dvocab_remap40k | 6/6 | 10.358 -> 10.195 | -0.163 | 224.8 -> 224.9 | 212.8 -> 207.8 | 步变短，但接受的草稿变少（raw_acc 每步 1.74 -> 1.70，`summary.md`），tok/s 没有提升 |
| HC3_GS=2：hc3 分组 grid barrier | hc3_gs2 | 6/6 | 9.987 -> 10.085 | +0.098 | 255.4 -> 257.2 | 230.0 -> 232.1 | 步变慢；4K/16K 的差异在噪声内 |

只做了微基准、没进端到端测试的（`w7900d-data/lab-notes.md`）：

| 思路 | 测量 | 原因 |
|---|---|---|
| W4 GEMV 改成 fp16 反量化 + WMMA | M=8 时 WMMA 16×16×16 只与 dot4 持平 | 验证宽度下没有收益 |
| MoE 专家去重（每个专家一个 CTA 循环处理它的 token） | 不去重的同结构 80.6 µs，生产 kernel 65.6；去重没有额外收益 | 重复的专家读本来就命中 L2 |
| MoE 专家 stride 填充；合成路由上的 MoE 配置扫描 | 无变化 | 不是瓶颈 |
| MALL（Infinity Cache）预取下一个 GEMM 的权重 | 12352×2048 29.2 -> 29.4 µs，9216 23.2 -> 23.2 | 无效果 |
| 融合的 DFlash2 selector（`TSW7_SCORE`） | 23 -> 8 µs，误差 1e-3 | 模型内接受率崩溃（每步只接受 1.02） |
| gated RMSNorm 融进 GDN verify kernel | 17.3 µs，对比 verify + 单独 norm 16.1 µs | 更慢 |
| `out_proj` K 切分部分和 | 2048×4096 13.9 -> 12.8 µs | 每步约 0.03 ms，受延迟限制 |
| hc3 阶段 B 分块给空闲 CTA | 243 VGPR | 掉 occupancy；保留 5-8 行对比 3 行只差约 2 µs |
| M=7 草稿 head 走 W4V | 230-232 µs 对比 232 µs | 无变化 |
| W4V 深度 4 预取 | 无收益 | 已回退 |
| fp8（e4m3）KV cache | QSA 注意力 53.5 -> 108.7 µs | gfx1100 没有 fp8 转换指令，需要先在 kernel 内用位运算转换 |

## 5. 运行间波动

最终配置的 24 次运行，4K 在 207.7-279.7 tok/s 之间，步时间只在 9.93-10.05 ms 之间（生成 `summary.md`），步时间稳定在约
±0.6%。波动来自每步接受的 token 数。

解码是贪心的，草稿也是贪心的。但部分归约用 fp32 原子操作（hc3 的 split-K 投影和 MoE 累加），每次运行的求和顺序不同，偶尔会
翻转一个几乎打平的 token。从那以后两次运行生成的文本不同，而草稿接受率取决于文本。所以一个 256 token 的请求只是许多条轨迹
中的一条。由此：

- 单次运行说明不了什么。最终数字是 3 张卡 24 次运行的平均。
- 单项决策看回放步时间，它不受这种噪声影响。对改变草稿的优化，用 16K tok/s 和接受数（开 `TSW7_DCONF_STATS` 时）做交叉检查。

## 6. 精度门槛

**GSM8K**（测试集前 300 题，贪心，关闭思考），文件 `w7900d-data/gsm_<config>.txt`：

| 配置 | 文件 | 正确数 |
|---|---|---|
| W4V 之后 | gsm_w4v.txt | 289/300 |
| W4V + 10K 形状 | gsm_w4v_10k.txt | 288/300 |
| + HC3_TM + DVOCAB + TAPCOPY | gsm_hc_tm+dvocab+tapcopy.txt | 290/300 |
| final1（+ DCONF_FUSED、QSA_GATE） | gsm_final1.txt | 290/300 |
| final2（最终配置，+ MoE 配置、CONV_FUSE） | gsm_final2.txt | 289/300 |
| 最终配置，本分支全新检出，两次 | fresh_clone_check.txt | 287/300、287/300 |
| 最终配置，测量所用的代码树，与全新检出同一天 | fresh_clone_check.txt | 287/300 |
| 第二轮：加 hc3、eager 精简和草稿端融合（PUBLISH/REPEAT 之前） | gsm_round2_drafterfuse.txt | 288/300 |
| 第二轮最终配置 | gsm_round2_final.txt | 288/300 |
| 第四轮 QSA_AS=64:4 版本（5 次） | gsm_round4.txt | 288、289、289、288、288 /300 |
| 第四轮最终配置（5 次） | gsm_round4.txt | 289、288、289、290、288 /300 |

287-290 的区间来自与第 5 节相同机制的运行间波动。同一天里，全新检出和测量所用代码树的得分相同。

**长上下文检索。** 每个基准提示词在上下文里埋了三个参考编号，请求要求先列出它们再写代码。生成（`summary.md`），覆盖本报告
所有 A/B 运行：

| 检索检查 | 请求数 | 通过 |
|---|---|---|
| 4K 提示词，全部实验 | 810 | 810 |
| 16K 提示词，全部实验 | 810 | 810 |

贪心验证的投机解码中，只改草稿端的优化（DVOCAB、DCONF、TAPCOPY）不会改变输出，只会改变接受率，而接受率已在上面的表里测量。
验证路径上的 kernel 改动要么逐位一致（HC3_TM 的保留行、QSA_GATE、CONV_FUSE），要么误差比被替换的 kernel 更小（W4V）。
第二轮的改动在各自的单元检查中逐位一致（第 9 节）。

## 7. 同卡对比 Strata

生成（`w7900d-data/other_engines.md`）。同一张 W7900D、同一套冻结提示词。这些引擎每个请求报告服务端的
`predicted_per_second`，不含流式输出开销；我们的客户端计时更严格。

| 引擎 | 提示词 | 请求数 | 解码 tok/s 均值（最小-最大） |
|---|---|---|---|
| Strata（提交 b972053c4） | 4K | 3 | 204.1 (196.4-214.1) |
| Strata（提交 b972053c4） | 16K | 3 | 206.9 (200.3-214.2) |
| Crimson | 4K | 3 | 211.0 (208.4-213.7) |
| Crimson | 16K | 3 | 218.5 (209.3-228.2) |
| tokenspeed 本分支 | 4K | 24 次运行 | 249.4 (207.7-279.7) |
| tokenspeed 本分支 | 16K | 24 次运行 | 228.0 |

Carnelian（面向 gfx1100 的 Strata 分支，tag v2026.12.8）在同一张卡、同一套提示词上的结果，每项 3 个请求，服务端解码速率
（`w7900d-data/carnelian_same_card.txt`）。它的 README 在 RX 7900 XTX 上报告了更高的数字；在这张卡上最好的模式约 160 tok/s：

| Carnelian 配置 | 4K 解码 tok/s 均值（最小-最大） | 16K 解码 tok/s 均值（最小-最大） |
|---|---|---|
| IQ3_S，DFlash2 草稿 | 158.6 (150.0-169.4) | 155.6 (150.4-165.1) |
| IQ3_S，MTP `--spec 5` | 158.9 (150.5-175.0) | 161.2 (154.2-173.9) |
| UD-IQ4_XS，DFlash2 草稿 | 157.7 (152.6-161.9) | 153.0 (150.9-155.7) |
| UD-IQ4_XS，MTP `--spec 5` | 163.4 (152.6-174.2) | 156.4 (155.4-157.9) |
| IQ3_S，无草稿 | 92.9 (89.6-97.4) | 88.3 (87.9-88.7) |

IQ3_S 在 16K 需要 `STRATA_PF_F16=0`（一个预填充设置）；用默认设置时每个 16K 提示词都因输出非有限值而停止。在 Carnelian
自己的短提示词测试集上，DFlash2 模式在一个 Python 编程提示词上达到 288.1 tok/s，英文提示词上约 153，所以它的宣传数字取决于提示词。

## 8. 剩余空间和下一步候选

**显存带宽上限。** 每步约读 3.2 GB 权重和状态，按约 850 GB/s 算是 3.7-4.0 ms，实测 10.0 ms。各项实测对比上限
（`lab-notes.md`“Ceiling study”）：

| 项目 | 实测 | 上限 | 比例 |
|---|---|---|---|
| MoE 层（真实路由，17.6 个不同专家，31 MB） | ~75 µs | ~37 µs | 49% |
| GDN `in_proj` | 25 µs | 18.6 µs | 74% |
| GDN `out_proj` | 16 µs | 6.2 µs | 39% |
| LM head | 428 µs | 374 µs | 87% |
| hc3 | 24 µs | 5 µs | 21% |

**派发开销。** profile 下一步有 672 个 kernel，其中 30 µs 以下的间隙合计 2.56 ms。命令处理器的下限约每个 graph 节点 2.3 µs。
任何减少一个节点的融合都值约 2.3 µs，不分类别。

**解码 monokernel（像 gfx950 那样每层一个常驻 kernel）在 gfx1100 上不成立。** 96 个 CTA、32 个阶段的微基准里，graph 节点每阶段
2.17-2.28 µs；用跨 CTA 信箱 + acquire 原子轮询交接的常驻 kernel 每阶段 23.3 µs；volatile load 轮询和整 grid barrier 都卡死了。
在这张卡上，kernel 内交接比一次 graph 启动更贵。

候选项和估计。接受率不变时，tok/s 按 10.0 /（10.0 − 节省的 ms）缩放：

| 候选 | 依据 | 估计（ms/步） |
|---|---|---|
| MoE kernel 重构 | 40 层 ×（75 − 37）µs 是与上限的差距；路由专家的 gather 读下限是每层 50 µs；模型内 profiler 下约每层 81 µs | 理论最多约 1.5；现实 0.3-0.6 |
| 去掉串行延迟的 hc3 重写（阶段 A 常驻、用每 token 就绪计数代替 grid barrier） | 现实下限每次 12-14 µs，当前约 24 µs，每步 78 次 | 0.3-0.5 |
| 减少节点数（更多小 kernel 融进 epilogue） | 每减一个节点约 2.3 µs，每步约 670 个 kernel | 0.1-0.3 |
| `out_proj` | 只到上限的 39%，但受延迟限制：K 切分每次只省 1.1 µs | 约 0.03 |
| 草稿接受率 | 最近有记录的运行每步接受 1.74-1.75 个草稿（raw_acc），即每步约 2.7 个 token；每多接受 0.1 约 +4% tok/s | 待定：需要先查清草稿在哪里被拒 |

如果 MoE 和 hc3 两项达到现实估计，步时间约 8.9-9.4 ms，按当前接受率约 265-280 tok/s。要接近 4 ms 的带宽上限，需要每步更多
token 或换权重格式，而不是继续调 kernel。

## 9. 第二轮

上限研究（第 8 节）把 MoE 和 hc3 排在前面。MoE 方案经测量不成立；hc3、两次回放之间的 eager 工作、DFlash2 草稿端的胶水代码有收益。
生成（`w7900d-data/levers.md`），A/B 方法同第 3 节（3 张卡交替，n 为每组运行次数）：

| 优化 | 实验 | n | ms/步 off -> on | 变化 ms | 4K tok/s off -> on | 16K tok/s off -> on | 回放间隔 ms off -> on | 结论 |
|---|---|---|---|---|---|---|---|---|
| HC3_GS=4 | hc3_gs4 | 6/6 | 9.993 -> 9.885 | -0.108 | 248.8 -> 244.8 | 217.1 -> 224.8 | | 保留 |
| HC3_CKRB=512:16 | hc3_ckrb_dnswap | 6/6 | 9.928 -> 9.867 | -0.061 | 241.8 -> 259.7 | 228.1 -> 228.9 | | 保留 |
| MOE_DN_SWAP=0 | hc3_ckrb_dnswap | 6/6 | 9.867 -> 10.057 | +0.190 | 259.7 -> 246.9 | 228.9 -> 225.2 | | 放弃 |
| PLE_FILL + GDN_COMMIT_SPLIT1 | eager_trim | 6/6 | 9.852 -> 9.843 | -0.009 | 253.1 -> 252.5 | 223.4 -> 234.8 | 0.198 -> 0.183 | 保留 |
| SCORE2 + WALK_FUSE | drafter_fuse | 6/6 | 9.832 -> 9.790 | -0.042 | 247.3 -> 259.9 | 229.8 -> 237.2 | 0.187 -> 0.188 | 保留 |
| MOE_LIVEFIRST | moe_livefirst | 6/6 | 9.793 -> 10.328 | +0.535 | 251.2 -> 243.9 | 225.1 -> 217.7 | 0.190 -> 0.187 | 放弃 |
| PUBLISH_FUSE + REPEAT_FUSE | glue_fuse | 6/6 | 9.808 -> 9.738 | -0.070 | 254.8 -> 257.2 | 233.5 -> 232.7 | 0.190 -> 0.188 | 保留 |

“回放间隔”是两次解码回放之间的中位间隔，即 graph 外的 eager 工作（第二轮起记录），回放时间不包含它。

第二轮最终配置（全部保留项）24 次运行的结果见第 2 节：每步 9.767 ms，4K 257.1 tok/s，16K 230.4 tok/s；GSM 288/300。

### 第二轮各项优化的内容

**TSW7_HC3_GS=4（-0.108 ms）。** hc3 的 phase A 启动 288 个 CTA，但只有 128 个有 phase B 的 tile。原来 288 个都在 grid barrier
上等待；现在其余 160 个到达计数后直接退出。基准 T=8：每次 23.3 -> 21.9 µs，输出一致。

**TSW7_HC3_CKRB=512:16（-0.061 ms）。** phase A 用 fp32 原子加累加投影的部分和。把原子换成普通 store（结果错误，只用于计时）
每次省约 1.7 µs，说明原子确实有开销（这张卡上 fp32 原子吞吐约 10-50 G/s，见 `lab-notes.md`）。改成每块 K=512、每个 CTA 16 行后，
每个输出的累加次数减半，寄存器数不变。带 token 掩码的基准，保留 8 行：每次 21.6 -> 20.5 µs，输出一致。

**TSW7_PLE_FILL、TSW7_GDN_COMMIT_SPLIT1（回放间隔 0.198 -> 0.183 ms）。** 带 Python 调用栈的 profile 显示每步 graph 外约有 33 次
launch。其中两处是多余的：PLE 刷新时重填两个 block id buffer，实际只需重置 padding 行；GDN 接受轮启动 1050 个基本空转的 program，
其实 30 个就够（它只为刚结束的请求做 fold）。

**TSW7_SCORE2、TSW7_WALK_FUSE（-0.042 ms）。** DFlash2 的候选打分（`_score_edges`：两次 codebook gather、一次拼接、一次乘法、一次
einsum、一次加法）合成一个 Triton kernel：23.7 -> 7.1 µs，与 torch 写法逐位一致。walk 的尾部（贪心 slot 修正和草稿采样记录，
7 个小 torch kernel）合成一次 launch；单卡时候选对不再经过一次 landing 拷贝。

**TSW7_PUBLISH_FUSE、TSW7_REPEAT_FUSE（-0.070 ms）。** `publish_draft_window`（类型转换、scatter、就绪标志）合成一次 launch；
第一层 hyper-connection 的 `repeat` 改成一次向量化拷贝。两者都逐位一致。

### 第二轮放弃的优化

| 思路 | 测量 | 原因 |
|---|---|---|
| 把 MoE down 投影融进 gate_up kernel，用 fp32 原子累加 | 460 个 CTA 往 3 行里各加 2048 个值要 101.8 µs（`lab-notes.md`） | 原子开销比整个 MoE 还大 |
| MoE grid 顺序：down2s 改 token 慢轴（`MOE_DN_SWAP=0`）、live token 优先（`MOE_LIVEFIRST`） | 基准：被掩码的 CTA 每次约 2-3 µs；模型内 +0.190 和 +0.535 ms | 模型内两者都破坏了 L2/MALL 局部性 |
| GPU 性能档位 high / 电源 profile | hc3 基准：high 26.5-27.0 对 23.3-23.5 µs；COMPUTE 与开机默认相同 | 无收益 |

### 第二轮之后的剩余空间

- 两次回放之间的 eager 工作每步仍约 0.18 ms。要藏掉它，需要让下一轮的元数据刷新在第二条 stream 上与草稿尾部重叠，就像 NVIDIA 上
  Eagle MTP 的解码 graph 已经做的那样。
- MoE：kernel 只到 gather 读下限的约 60%（冷缓存：gate_up + down 70.7 µs，下限 41.9 µs）。目前不用原子的重构都没有收益。
- graph 内采样和验证附近还有一些小 torch kernel，每个几 µs 外加一次派发。

## 10. 第三轮

生成（`w7900d-data/levers.md`）。从这一轮起每次运行还记录步周期（相邻两次回放开始之间的时间，含 eager 工作），因为开启 stream 重叠后，
回放结束事件在草稿释放点触发。

| 优化 | 实验 | n | ms/步 off -> on | 4K tok/s off -> on | 16K tok/s off -> on | 步周期 ms off -> on | 结论 |
|---|---|---|---|---|---|---|---|
| DCONV_FUSE | dconv_fuse | 6/6 | 9.757 -> 9.757 | 249.3 -> 264.6 | 227.8 -> 234.4 | | 无变化 |
| DCONV_FUSE + GLUE2 | draft_overlap | 6/6 | 9.743 -> 9.803 | 253.9 -> 250.6 | 236.0 -> 232.5 | 9.880 -> 9.873 | 无变化 |
| DFLASH_OVERLAP | draft_overlap | 6/6 | 9.803 -> 9.492 | 250.6 -> 238.3 | 232.5 -> 228.9 | 9.873 -> 10.142 | 变慢 |

- **TSW7_DCONV_FUSE**：把草稿模型每个子层的第二次 grouped conv 融进其后的残差加 + RMSNorm（每步少 10 次 launch，profile 已确认；
  逐位一致）。步时间没有变化。
- **TSW7_GLUE2**：草稿端两处两步小操作各合成一次 launch。没有可测的变化。
- **TSW7_DFLASH_OVERLAP**（配合 TSW7_HIP_OVERLAP）：复用运行时已有的草稿尾部重叠机制，解码 graph 在草稿前向之后释放执行 stream，
  commit 和下一轮刷新在执行 stream 上进行，同时候选选择、walk、publish 在 round stream 上完成。结果正确（GSM 290/300），但草稿尾部只有约
  0.25 ms，最多能藏住 0.18 ms 的 eager 工作，而跨 stream 交接反而让步周期变长 0.27 ms。放弃。

三项都没有收益，参考结果仍是第二轮最终配置及其 24 次运行数字（第 2 节）。

## 11. 第四轮

目标：超过 257 tok/s。候选方向是 MoE 效率、hc3 与 out_proj 的串行延迟、kernel 数量。规则不变（ABBA、n >= 6、GSM8K 与检索门槛），
本轮起另加第 1 节的多提示词接受率检查：非逐位相同的改动，看步周期和多提示词接受率是否不变来决定去留，单提示词 4K/16K 数字一并列出。

结果（生成，`w7900d-data/summary.md` 合并行；`round4_as` = `rfive` 的 b 组 + `finalfour`，`round4_final` = `asii` 的 b 组 +
`finalfive`）：

| pooled set | runs | replay ms (min-max of runs) | decode 4K tok/s (min-max of runs) | decode 16K tok/s |
|---|---|---|---|---|
| round2_final | 24 | 9.767 (9.67-9.83) | 257.1 (234.3-277.3) | 230.4 |
| round4_as | 24 | 9.592 (9.48-9.69) | 266.6 (244.0-288.6) | 236.8 |
| round4_final | 24 | 9.549 (9.49-9.63) | 257.4 (241.7-274.8) | 238.9 |

第四轮最终配置的步最短（回放 9.549 ms，第二轮 9.767，-2.2%），16K 也最好。它的 4K 数字低于 QSA_AS 版本，原因是基准里的第二个 4K
请求（见下文“基准的构成”），不是步更慢或接受率更低。

各项（生成，`w7900d-data/levers.md`）：

| lever | experiment | runs/arm | ms/step off -> on | delta ms | 4K tok/s off -> on | 16K tok/s off -> on | between-replay ms off -> on | step period ms off -> on | tokens/step 4K off -> on | verdict |
|---|---|---|---|---|---|---|---|---|---|---|
| NOP_NODES: probe, 60 empty graph nodes per step | nop_nodes | 6/6 | 9.758 -> 9.933 | +0.175 | 250.1 -> 253.2 | 237.3 -> 231.5 | 0.187 -> 0.190 | 9.887 -> 10.060 | 2.589 -> 2.684 | probe |
| TAP_HC3: hc3 writes the DFlash tap | tap_hc3 | 6/6 | 9.757 -> 9.757 | +0.000 | 261.4 -> 258.3 | 237.4 -> 236.1 | 0.190 -> 0.190 | 9.879 -> 9.865 | 2.726 -> 2.632 | kept (in the set) |
| DCONV_FUSE + GLUE2 + TAP_HC3 | smallfuse | 12/12 | 9.758 -> 9.724 | -0.034 | 254.8 -> 255.2 | 234.3 -> 235.2 | 0.188 -> 0.189 | 9.892 -> 9.847 | 2.643 -> 2.665 | kept |
| QSA BN16/NW2 + AS (on DCONV_FUSE + GLUE2 + TAP_HC3) | qsacfg | 12/12 | 9.733 -> 9.609 | -0.124 | 255.0 -> 235.2 | 237.2 -> 226.4 | 0.188 -> 0.183 | 9.853 -> 9.725 | 2.610 -> 2.447 | BN16/NW2 dropped |
| QSA BN16/NW2 tile (same base) | qsasplit | 6/6 | 9.732 -> 9.620 | -0.112 | 265.3 -> 254.4 | 227.5 -> 228.5 | 0.187 -> 0.185 | 9.831 -> 9.738 | 2.730 -> 2.650 | dropped (acceptance) |
| QSA_AS=64:4 adaptive splits (same base) | qsasplit | 6/6 | 9.732 -> 9.635 | -0.097 | 265.3 -> 257.6 | 227.5 -> 231.9 | 0.187 -> 0.190 | 9.831 -> 9.715 | 2.730 -> 2.672 | kept |
| batch: DCONV_FUSE + GLUE2 + TAP_HC3 + QSA_AS + SEL3_SLOTS + RMSG_BR (vs round-2 final) | rfour | 12/12 | 9.762 -> 9.488 | -0.274 | 250.4 -> 221.7 | 233.8 -> 233.4 | 0.186 -> 0.188 | 9.896 -> 9.589 | 2.607 -> 2.245 | RMSG_BR dropped |
| SEL3_SLOTS (on DCONV_FUSE + GLUE2 + TAP_HC3 + QSA_AS) | bisect | 6/6 | 9.635 -> 9.638 | +0.003 | 268.9 -> 275.4 | 230.6 -> 238.8 | 0.187 -> 0.190 | 9.716 -> 9.694 | 2.720 -> 2.797 | kept |
| RMSG_BR (on DCONV_FUSE + GLUE2 + TAP_HC3 + QSA_AS) | bisect | 6/6 | 9.635 -> 9.588 | -0.047 | 268.9 -> 222.4 | 230.6 -> 236.7 | 0.187 -> 0.187 | 9.716 -> 9.668 | 2.720 -> 2.258 | dropped (acceptance) |
| round-4 set: DCONV_FUSE + GLUE2 + TAP_HC3 + QSA_AS + SEL3_SLOTS (vs round-2 final) | rfive | 12/12 | 9.787 -> 9.596 | -0.191 | 252.8 -> 265.6 | 233.6 -> 235.5 | 0.188 -> 0.187 | 9.893 -> 9.702 | 2.611 -> 2.692 | kept |
| QSA_AS2=192 instead of QSA_AS=64:4 (on the round-4 set) | asii | 12/12 | 9.573 -> 9.541 | -0.032 | 261.8 -> 252.4 | 235.1 -> 237.4 | 0.190 -> 0.188 | 9.690 -> 9.637 | 2.668 -> 2.572 | kept (round-4 final set) |

多提示词接受率（生成，`w7900d-data/multi_prompt.md`；每个服务 100 道 GSM8K 题，逐条发送）：

| experiment | arm | configuration | servers | tokens/step (each server) | tokens/step mean | decode tok/s mean |
|---|---|---|---|---|---|---|
| mpasii | a | round-4 set with QSA_AS=64:4 | 6 | 4.688, 4.781, 4.792, 4.717, 4.771, 4.741 | 4.748 | 411.7 |
| mpasii | b | same with QSA_AS2=192 instead | 6 | 4.723, 4.733, 4.706, 4.760, 4.755, 4.770 | 4.741 | 412.1 |
| mpfinal | a | round-2 final | 3 | 4.742, 4.686, 4.703 | 4.710 | 405.5 |
| mpfinal | b | + round-4 set with QSA_AS=64:4 | 3 | 4.702, 4.731, 4.728 | 4.720 | 409.2 |
| mpflag | a | round-2 final | 3 | 4.695, 4.737, 4.732 | 4.721 | 407.2 |
| mpflag | d | + DCONV_FUSE + GLUE2 | 3 | 4.740, 4.743, 4.718 | 4.734 | 409.0 |
| mpflag | e | + SEL3_SLOTS | 3 | 4.745, 4.744, 4.741 | 4.743 | 409.6 |
| mpflag | n | + QSA BN16/NW2 | 3 | 4.659, 4.712, 4.700 | 4.690 | 406.4 |
| mpflag | r | + RMSG_BR | 3 | 4.648, 4.694, 4.646 | 4.663 | 404.0 |
| mpflag | s | + QSA_AS=64:4 | 3 | 4.767, 4.729, 4.800 | 4.765 | 409.0 |
| mpflag | t | + TAP_HC3 | 3 | 4.766, 4.710, 4.751 | 4.742 | 409.1 |
| mprompt | a | round-2 final | 3 | 4.733, 4.772, 4.723 | 4.743 | 408.3 |
| mprompt | b | + round-4 batch incl. RMSG_BR | 3 | 4.659, 4.660, 4.638 | 4.652 | 407.1 |

GSM8K（300 题，贪心；`gsm_round4.txt`）：第四轮最终配置 289/288/289/290/288，QSA_AS 版本 288/289/289/288/288，第二轮最终配置
289/289/288/289。每次运行检索都通过。

### 第四轮各项的内容

- **TSW7_DCONV_FUSE + TSW7_GLUE2**（第三轮做的，本轮与 TAP_HC3 一起保留）：草稿模型的卷积并入下一个残差 + RMSNorm，两个两步小尾巴
  各合成一次启动；逐位相同。
- **TSW7_TAP_HC3**：hc3 把 DFlash 的 tap 行（采集层的注意力输入）作为第二个输出直接写出，省掉 tap 复制启动；一次 eager 运行里检查的
  全部 1240 次调用都与复制结果一致。
- **TSW7_SEL3_SLOTS**：select3 块 top-k 直接写出物理 KV 槽位（第 k×4+j 列就是经页表映射的 block[k]×4+j），省掉槽位展开启动；逐位相同。
- **TSW7_QSA_AS2=192**（取代 TSW7_QSA_AS=64:4）：DCONF 置信度截断后，8 个验证行通常只留 2-4 行；默认 13 个分片（每个 160 个槽位）
  下只有 52-78 个程序，每个都要跑一段长的串行循环。kernel 现在读取保留行数，按约 192 个程序选分片数（每个分片至少两个 key 块）；网格按
  最大分片数准备，多出的程序直接退出，merge 用同样的规则。基准（`bench_round4.txt`）：1 个保留行 38.3 -> 25.6 us，2 行 38.8 -> 29.1，
  3 行 40.5 -> 34.7，4 行 42.8 -> 37.2，5 行 44.7 -> 42.7，更多行时差别在 0.8 us 以内。第一版 AS=64:4 在两个固定分片数之间切换，恰好
  4 个保留行时比默认慢 6.8 us。

- **TSW7_W4V_SWIGLU**（门槛之后加入）：加载时把草稿模型的 gate/up 权重行按 64 行一块交错排列，w4v GEMV 的每个 lane 同时持有
  同一列的 gate 行和 up 行，收尾直接写出 silu(gate) × up，省掉单独的激活启动（每步 5 次）。逐位相同；步周期 9.642 -> 9.618 ms
  （`swig`，12 对 12）。

- **TSW7_GDN_CHAIN**（独立审阅之后）：每个 GDN 层的门控 RMSNorm 并入 w4v out_proj GEMV。每个 CTA 先归一化 256 个 (token, head)
  行中的 8 行，然后全网格屏障（不返回值的到达原子操作，每个 CTA 一个绕过缓存的轮询者；图内跨 CTA 交接 0.6-0.9 us，图节点 2.3-2.9 us），
  再执行原来的 GEMV。每个 GDN 层少一次启动（每步 30 次）；逐位相同；步周期 9.625 -> 9.536 ms（`gdnchain`，12 对 12）。

- **TSW7_DRAFT_NORM_GEMV**（独立审阅之后）：草稿模型的残差加 RMSNorm 并入消费它的 w8a8f GEMV（每个 CTA 归一化并量化一行，全网格屏障，
  再做 GEMV）；每步少 9 次启动；逐位相同；步周期 9.532 -> 9.508 ms（`dnorm`，12 对 12）。它与 HC3_ROUTE 同开时 30 个提示词的运行出现
  无效 token id，因此一度关闭；二分已排除它（单独开启：30 个提示词集 60 + 60 + 60 个请求，无无效 token；`oov_hc3route.txt`）。
  在带 HC3_ROUTE 的 CU 模式构建上重测：9.390 -> 9.344 ms（`dnorm_cu`，20 对 20，t 4.1，4 张卡方向一致），GSM8K 291/300，两次 180
  个请求门槛都干净；保留。

- **TSW7_HC3_ROUTE**（独立审阅之后）：MoE 路由（256 个专家的 GEMV、MoE 输入的 A8 量化、top-8）作为 MLP 前 hc3 的额外阶段，由没有
  phase B 分块的 CTA 在计数等待后执行；每个 MoE 层少一次启动（每步 40 次）。路由输出逐位相同；步周期 9.545 -> 9.325 ms
  （`hcroute`，12 对 12）；GSM8K 290/300。 **撤回后改写：** 30 个提示词集上的无效 token id（248319）在它开启时暴露出来（原因见下）。路由 CTA 不再在 phase B 运行时跑
  指令缓存预热轮，只预取并等待。在 CU 模式构建上重测：步周期 9.537 -> 9.387 ms（`hcroute_cu`，8 对 8），GSM8K 291/300，
  180 个请求门槛和 3 × 60 个守卫请求都干净；保留。

- **无效 token：原因与修复。** hc3 输出中的 NaN 传到 logits，贪心采样返回 INT32_MAX，引擎把它截成 248319。调试守卫
  （TSW7_GUARD=1：图内每层每阶段、每次 hc3 调用的 NaN/Inf 检查点，hc3 状态检查，采样 id 检查）指出第一个出错的张量：某次 hc3
  启动的 `mixed` 输出，而其输入有限、状态正常。故障在 WGP 模式下 hc3 的 phase B：某个 CTA 用了错误的第一个行块激活值，于是一个
  16 列的输出分块出错（其中一行为 NaN）。出现频率取决于相邻内核的时序，而合成压力测试和真实模型对哪种时序会触发它的结论相反，
  所以只能由模型内的运行来判定（`oov_hc3route.txt`、`hc3_codewarm_arms.txt`、`runs/cfg3.tsv`）：

  | 配置 | 模型内（30 个提示词集，无无效 token 的请求） | 带冲刷的压力测试（出错启动数） |
  |---|---|---|
  | WGP 模式，代码预热开（TSW7_CODEWARM=1） | 180/180 + 60/60 | 普通 hc3 2 / 约 3000 万；带路由预热轮 18-35 / 60 万 |
  | WGP 模式，代码预热关 | 基础构建：3 个服务中 1 个出错（第 13 个请求）；同时带内核看门狗的构建：3/3 和 3/3 出错（第 0-43 个请求，关掉 AQL 补丁也出错） | 0 / 1020 万 |
  | WGP 模式 + 带预热轮的 HC3_ROUTE | 出错（二分、守卫运行） | 14-35 / 60 万 |
  | CU 模式，代码预热开 | 180/180（下文主结果） | 带路由预热轮 0 / 120 万 |
  | CU 模式，代码预热关 | 240/240 | - |

  机理未查明：不是 VOPD，不是 lgkmcnt 等待，不是 LDS 写入后寄存器被提前复用，不是去掉 acquire 栅栏，不是代际/奇偶位的陈旧读取，
  所有内核包都带 barrier 位；压力测试里前一个内核的代码预热（对自身 .text 的标量加载）足以触发它，而模型里关掉代码预热的基础构建在
  3 个服务中有 1 个出错。反对 WGP 模式的干净证据是：那次压力测试故障（不带任何看门狗的构建上普通 hc3 约 3000 万次中 2 次）、
  HC3_ROUTE 的守卫运行（第一个出错张量是合并 hc3 的 `mixed`），以及这 3 个中的 1 个；WGP + 代码预热关的第 610 步守卫报警和 3/3
  出错是在带内核看门狗的构建上测的，不计入。足以选择 CU 模式，但不是证明。修复：
  - 所有 hc3 启动按 CU 模式编译（一个工作组的波前留在同一个 CU 上）；TSW7_HC3_WGP=1 恢复 WGP 模式；
  - 代码预热保持开启（CU 模式下开关都干净；它约值每步 0.35 ms：`cfg3`，CU 模式下关 9.840 ms、开 9.495 ms）；
  - HC3_ROUTE 的路由 CTA 不再在 phase B 运行时计算；
  - 当别的队列的内核占住 CU 槽位时，CU 模式无法让 272 个 CTA 全部驻留（旁路流 GEMM 测试：卡死），而缩小网格每次启动约多 7 us
    （`ckrb` 测试：272 个 CTA 21.45 us，136-144 个 28.6-28.9 us；72 个结果错误）。因此服务保持每卡一个流（独占 GPU），并加了主机端
    看门狗（TSW7_WATCHDOG_S，默认 60 秒）：每次解码图回放后记录一个事件，超时未完成就打印说明并中止进程，让并发占用变成明确的失败
    而不是静默卡死。内核内的看门狗（自旋等待超时放弃并置标志、由主机读取）试过后放弃：带上它模型在 5 个服务中 4 个出错，而单独
    任一半和未改的构建都干净；没有陷阱处理程序时 `s_trap` 无效，故意的越界写会让队列挂起。若无法保证独占，备选方案是拆成两次
    启动、不用网格屏障的 hc3。
  - 教训：合成压力测试可能漏掉模型里的故障形态（模型 600 步内出错，压力测试 1020 万次为 0）；hc3 的改动只有在模型内守卫运行
    （3 个服务 × 60 个请求，无出错检查点）和在同一构建产物上的 180 个请求门槛都通过后才接受。

- **w4v：N=2048 改用布局 1，并改为单遍收尾**（来自第四轮剖析 `kernel_profile_round4.txt`、`w4v_roofline_round4.txt`：w4v 是
  字节下限的 1.74 倍，N=2048 的 GEMV 为 2.7-3.2 倍）。N=2048 的形状改用按步排列的权重布局；收尾一次读出 LDS 中的部分和、每个线程
  自己求和（一个屏障，原来是 16 次布局转换、每次 2 个屏障），除 conv 和 swiglu 收尾外对所有 w4v 形状生效。逐位相同（内核测试；模型内
  在图里用旧模块重算每个非 conv、非 swiglu 的 w4v 调用，约 1000 步 0 处不一致）。带确定性规约的 K 拆分都更慢。步周期 9.320 -> 9.044
  ms（`w4v_epi`，8 对 8，t 25.8）；180 门槛、守卫 3 × 60 干净。

- **hc3 V=1061**（phase A/B 重写）：用不返回值的原生 fp32 原子加代替比较交换循环（后者会等待在途的 phase B 权重加载）；屏障改为每个
  CTA 一次不返回值的到达原子操作（计数器按启动奇偶交替）；phase B 精简（激活只量化一次，K 方向部分和经 LDS 规约，收尾每个输出只做
  一次）；185 个 VGPR（带路由 240）。图计时 8 个保留行 21.56 -> 14.70 us。`mixed` 不逐位相同（133 万个元素中最多约 20 个相差 ≤ 1 个
  bf16 ulp，在旧内核自身的运行间差异以内）；combined/inject 逐位相同。`hc3()` 在启动时断言：需要等待的 CTA 数（普通 129，带路由 209）
  不超过由编译后内核算出的保证共驻数（CU 模式 384 / 288）；带路由的形式不满足时退回普通路径。步周期 9.046 -> 8.635 ms（`hc3v1061`，
  8 对 8，t 36）；180 门槛、守卫 3 × 60 干净，带冲刷压力测试 60 万次干净；完整 GSM8K（1319 题，逐个请求）与之前的构建配对：两者都对
  1262，只有新构建对 12，只有旧构建对 8。

- **GDN in_proj：conv 收尾放进一个 LDS 窗口**（`gdn_conv_epi_check.txt`、`tools/w7900d/bench/gdn_conv_bench.py`）。in_proj
  GEMV（N=12352，K=2048）在收尾里做 depthwise conv 和 SiLU，原来每个累加器都单独经 LDS 转换一次。现在把规约后的行和 3 行历史写进同一个
  LDS 窗口，每个输出每个 CTA 只算一次，conv 系数和历史行在最初几块权重之后就发出加载。Out、环形缓冲和 conv_state 与之前的内核逐位相同
  （48 项检查全部相同：保留 8 / 3 行，环头 5 / 0）。图计时 8 个保留行每层 30.97 -> 27.51 us。步周期 8.638 -> 8.528 ms
  （`gdn_conv_epi`，8 对 8，t 12.7）；180 门槛、守卫 3 × 60 干净。第一次完整 GSM8K 出现一个退化请求（第 547 题：先正常解码，之后接受长度
  1.00 一直到 token 上限，返回 HTTP 500；见 `gsm_w40f1_event.txt`），那张卡 18 分钟前被一个无关探针触发过页错误。之后又跑了三次完整
  GSM8K（1272、1280、1268 / 1319；0 报错、0 截断，与之前构建配对 p >= 0.24），并在 3 张卡上开守卫各重放第 547 题 20 次（60 次全部
  正常结束、0 个坏槽位；之前的构建也一样），都没有复现。两个构建的贪心输出在不同运行之间都不完全相同（20 次里 19-20 种输出），无法精确重放
  那条轨迹；这次事件记为原因未明。

- **退化解码 tripwire**（`TSW7_TRIPWIRE=1`，`flags_best.env` 中默认开启）：主机在每个解码步已拷回的结果上检查无效 token id 或 NaN
  标记，以及连续 64 步只保留 1 个 token，命中就记录请求、最近的 token 和开关配置，再出现时留下证据。不占 GPU；步周期 8.519 -> 8.513 ms
  （`tripwire`，8 对 8，无开销）；调低阈值的冒烟中两种触发都能触发（`tripwire_check.txt`）。

- **QSA_LAT**（`TSW7_QSA_LAT=1`）：QSA 分段注意力内核减少前后依赖的加载（Q.K^T 拆成四段 64 宽的点积原地计算、V 一次 gather、预取下一块的
  slot id、保留行数只读一次），merge 向量化且累加顺序不变，分段预算为 384（`TSW7_QSA_LAT_P`）。旧内核溢出 44 个 VGPR，新内核 229 个、
  无溢出。输出与之前的路径相差不超过 2 个 bf16 ulp（保留 1-2 行时逐位相同；P=192 时所有行数都逐位相同，但没有收益）。步周期在 GPU 2 上
  8.570 -> 8.511 ms（`qsa_lat`，8 对 8，t 3.6），在 GPU 0/1 上 8.512 -> 8.451 ms（`qsa_lat_b`，8 对 8，t 5.0）；180 门槛、守卫 3 × 60、
  混合长度 4 × 60 干净；完整 GSM8K 4 次与之前构建的 4 次逐题符号检验 p 0.62（`gsm_round4.txt`）。

- **MoE 预填充网格**（`TSW7_MOE_GRID_MULT=8`）：路由 MoE 的预填充内核按 `multi_processor_count` 启动常驻网格，在 gfx1100 上它是 48
  （WGP 数，不是 96 个 CU），预填充时大部分 wave 槽位空闲。每个报告的多处理器 8 个程序（384 个）不改变任何分块的计算（输出逐位相同）。
  首 token 时间 4K 1.605 -> 1.240 s，16K 6.25 -> 5.15 s（`moe_grid_ttft.tsv`，GPU 0/1 每臂 8 个服务；新树第一个服务的第一个 4K 请求
  因编译缓存为空用了 3.29 s，不计入 4K 数字）；解码步周期不变（`moe_grid`，8.480 对 8.468 ms）。180 门槛干净，完整 GSM8K 1262 / 1273
  对基线 4 次，符号检验 p 0.35。对所有在 gfx1100 上运行、按设备属性定网格大小的内核做了排查，没有其他耗时的（最多约 1 ms 首 token 时间）。

- **MoE 预填充内核**（`TSW7_MOE_PF=1`，超过 512 个 token 的批）：MXFP4 权重按块精确解包一次（E2M1 x E8M0，用 `v_perm_b32`）、在 64 个
  token 间复用，激活用 bf16、fp32 累加（W4A16，取代之前的 W4A4），在 GPU 上按专家分组 token，SwiGLU 融合进 gate/up，每条路由的输出写入
  自己的位置，8 条路由按固定顺序求和（无原子操作）。每层 4K token 15.7 -> 4.5 ms，8K 28.5 -> 8.1 ms。比被取代的路径更接近 fp32 参考
  （kl-ref-2k 0.1130 -> 0.0972，top-1 95.11 -> 95.55%，`moe_pf_kl.txt`）。30 个提示词 x 每臂 3 个服务、按提示词配对
  （`moe_pf_e2e_summary.txt`）：首 token 时间 4K 1.254 -> 0.810 s，16K 4.876 -> 3.254 s；解码 265.0 -> 262.0 与 264.2 -> 258.6 tok/s
  （不显著，t -0.55 / -1.24）；端到端请求时间（首 token + 256 个 token）2.214 -> 1.779 s 与 5.837 -> 4.247 s。守卫 3 x 60、混合长度 2 x 60
  和计时运行的 180 个请求都干净；完整 GSM8K 1260 / 1261 / 1264，对基线 6 次符号检验 p 0.34；1319 题 8-shot GSM8K（每次预填充都经过
  新内核）1231 -> 1241（McNemar p 0.30）。

### 基准的构成

原基准每个长度发两个不同的冻结提示词（种子 0 和 1；都不走前缀缓存）。本分支的所有配置都把 4K 种子 1 回答成“I cannot fulfill the
request ...”，而上游路径和不用投机解码的基线会正常回答；16K 两个提示词都与上游一样正常回答。拒答的草稿接受率高得多（每步约 3.0 对
2.5 个 token），所以两个种子的 4K 数字有一半是拒答，而拒答的措辞会随很小的数值变化而变（QSA_AS 对 QSA_AS2：种子 0 解码 240.1 对
239.4 tok/s，种子 1 为 289.9 对 275.3）。

用最佳配置减去一个开关做探测（`bench_round4.txt`）：只有关掉 TSW7_TOPK_TRITON，种子 1 才像上游那样正常回答。这个开关让 prefill 的
MoE 路由走 `triton_softmax_topk`，它在 gfx1100 上是精确的（4096 行里专家集合 0 处错误，权重与 torch 参考相差不超过 1.2e-7，结果确定）；
默认路径是同样数学的 torch top-k。TOPK_TRITON 打开时，其他微小的数值变化也会让这个提示词恢复正常回答（第二轮逐项关闭实验中去掉量化
GEMV、去掉 MoE kernel、去掉投机解码的几组）。这个拒答是一个边缘提示词上第一个 token 的近似打平，不是状态或缓存问题。关掉 TOPK_TRITON
在宽集合上解码慢约 7%（`answers_wide.md`）。因此主结果改用宽提示词集（第 2 节），并对照上游路径设拒答门槛。

### 第四轮放弃的项

- **QSA BN16/NW2 分块**（8 行时 52.3 -> 39.3 us）和 **TSW7_RMSG_BR=1**（门控 RMSNorm 每个程序一行，3.13 -> 2.43 us）：两者在部分调用上
  与默认差几个末位，多提示词接受率都更低（各 3 个服务，每步 4.690 和 4.663，基线 4.721），损失大于它们每步 0.01-0.05 ms 的收益。
- **8 个验证行合并做注意力**：各行共享很多槽位（并集是单行的 1.58 倍），但 kernel 不受 gather 限制（所有行给同一选择：都是 51-52 us）。
- **QSA 软件预取**（更慢：3 个保留行时 36.4 -> 50.2 us）、**QSA 最后到达者合并**（54.7 -> 56.5 us）、**FP8 KV 位级解码**（178 us，
  bf16 KV 为 54 us）、**hc3 用 2 个 warp**（超出寄存器预算）。
- **图节点探针**：每步加 60 个空 kernel 多出 0.17 ms（每个约 2.9 us），这就是去掉一次启动的价值上限。

### 第四轮之后的剩余空间

- hc3（78 次调用，每次约 21 us）和 out_proj（30 次，约 17 us）仍受延迟链限制；hc3 冷读 4.3 MB 的下限约 10 us，剩下的思路都要在 kernel
  内交接，而在 gfx1100 上一次交接不比一个图节点便宜。
- MoE（第二轮 profile 中 gate_up + down 每层约 64 us）对各种配置都不敏感；去重和 MALL 预取之前都没有收益。
- 剩下的融合候选（索引器 compress + 注意力 prologue、score + select）以及目标采样器的贪心快速路径，估计每项每步约 0.02-0.04 ms，
  接近 A/B 能分辨的下限。

## 12. 正确性：内联汇编 TRANS 指令与 gfx11 的 TRANS 使用隐患

现象：hc3 偶发在输入全部有限的情况下，给 `mixed` 输出的某一行写出非有限值（模型内守卫记录：`hc3v1061_guard_trip.txt`、
`hc3_v0_gate_fail.txt`）。NaN 传到 logits，贪心采样返回越界 id，请求开始输出无效 token。合成压力测试（60 万次带冲刷的启动）和逐位内核
测试都没有发现，只有长时间的模型内运行能看到。

原因：hc3 的快速 sigmoid 用内联汇编写了 `v_exp_f32` 和 `v_rcp_f32`。在 gfx11 上，VALU 指令若在约 5 条 VALU 指令之内读取 TRANS 指令
的结果，需要先执行 `s_waitcnt_depctr depctr_va_vdst(0)`。LLVM 会在它自己生成的 TRANS 指令后插入这条等待，但看不到内联汇编里的指令，
所以编译出的 hc3 内核各有 59-66 处没有保护的读取。是否出错只取决于代码位置：hc3 V=1061 之前的文件有同样的隐患位置，在模型里是干净的；
把它的 phase A 加载顺序改动 11 行，约 20 个请求内就出错。在汇编里加上等待后，这个改动过的内核干净（两次服务启动，分别回答 37 和 34 个请求）；把等待换成
`s_nop 0`，第一个带守卫的步就出错。

修复与门槛：等待现在写进 `_rcp` 和 `_exp2` 的汇编字符串里（输出逐位不变）。`tools/w7900d/bench/scan_asm_trans_hazard.py` 扫描一个构建
Triton 缓存里所有编译出的内核，查找没有等待就读取的内联汇编 TRANS 结果；每个构建都必须报告 0，模型内门槛才算数（只有 `hc3_kernel`
出现过）。模型内门槛也随之加严：主机端 tripwire（`TSW7_TRIPWIRE`：无效 id、NaN 标记、连续只保留一个 token 的步），以及开着逐层守卫的
完整 GSM8K（`hc3_fix_gates.txt`）。

## 13. 技术报告附录

本节收录[技术报告](./w7900d-technical-report.zh.md)中只做了概括的细节：旧集合结果、采纳的解码改动、TRANS 隐患案例、探针表和数据索引。
标为“生成”的表取自 `tools/w7900d/report/regen.sh` 重建的文件，数据行保持原样（英文标签）。

### 13.1 旧集合结果

生成（`headline.md` 旧集合部分；解码和端到端为请求平均，TTFT 为中位数）：

| build | requests per length | 4K decode tok/s | 16K decode tok/s | 4K TTFT s | 16K TTFT s | 4K end-to-end s | 16K end-to-end s | refusals | source |
|---|---|---|---|---|---|---|---|---|---|
| upstream tokenspeed (platform fix only) | 90 | 27.9 | 28.0 | 1.72 | 6.44 | 10.93 | 15.64 | 0/180 | `competitors/old_set_req.tsv` (same runs as `answers_upstream_base.md`) |
| decode build | 90 | 264.0 | 259.9 | 1.61 | 6.29 | 2.61 | 7.26 | 6/180 | `runs/prefill/decode_build_gate.tsv` (the 180-request gate of `answers_hard30.md` row y) |
| MoE-prefill build | 90 | 262.0 | 258.6 | 0.80 | 3.25 | 1.78 | 4.25 | 0/180 | `runs/prefill/moe_pf.tsv` arm b |
| final candidate | 90 | 267.3 | 252.7 | 0.60 | 2.47 | 1.61 | 3.48 | 0/180 | `runs/prefill/final_gate.tsv`, `runs/answers/final.tsv` |
| w57 (previous build) | 90 | 264.5 | 254.2 | 0.60 | 2.47 | 1.64 | 3.47 | 0/180 | `runs/prefill/final_gate_w57.tsv`, `runs/answers/final_w57.tsv` |
| w56: w57 + the dropped alignment | 90 | 263.5 | 262.1 | 0.60 | 2.49 | 1.58 | 3.46 | 0/180 | `runs/prefill/final_gate_w56.tsv`, `runs/answers/final_w56.tsv` |
旧集合上的同卡引擎（生成，`competitors.md`；tokenspeed 行为解码构建，在竞品用卡上测；vLLM 和 SGLang 各 1 次启动；“same-bytes check”
一行只是 3 个请求的冒烟测试）：

| engine | weights | drafter | starts | decode tok/s 4K / 16K | decode median 4K / 16K | tokens/step 4K / 16K | TTFT s 4K / 16K | GSM8K-300 |
|---|---|---|---|---|---|---|---|---|
| tokenspeed, decode build (this branch) | Quark MXFP4 experts, int4/int8 dense (load-time) | DFlash2, 8 draft tokens | 3 | 261.6 / 259.3 | 261.7 / 259.0 | 2.43 / 2.47 | 1.61 / 6.26 | 288/300 |
| tokenspeed, earlier decode build (this branch) | Quark MXFP4 + int4/int8 dense | DFlash2, 8 | 3 | 247.9 / 248.9 | 247.0 / 250.3 | 2.41 / 2.48 | 1.61 / 6.23 | 289/300 |
| tokenspeed upstream (platform fix only) | Quark MXFP4 | DFlash2, 8 | 3 | 27.9 / 28.0 | 27.8 / 28.1 | 2.53 / 2.59 | 1.72 / 6.44 | 283/300 |
| Strata-rdna3 (community fork) | UD-IQ4_XS | DFlash2 Q8 (RadixArk), spec 8, conf 0.35 | 3 | 219.7 / 214.9 | 222.4 / 214.7 | 2.41 / 2.34 | 0.71 / 2.62 | 291/300 |
| Strata-rdna3 (community fork) | UD-Q4_K_M | DFlash2 Q8, spec 8, conf 0.35 | 3 | 201.0 / 201.2 | 203.8 / 205.3 | 2.33 / 2.35 | 0.71 / 2.62 | 289/300 |
| Strata-rdna3 (same-bytes check) | UD-IQ3_XXS | DFlash2 Q8, spec 8, conf 0.35 | 1 | 216.2 / 227.3 | 226.8 / 224.1 | - / - | 0.77 / 2.74 | 290/300 |
| Carnelian | UD-IQ4_XS | DFlash2 Q8, spec 6, draft-cap 6, conf 0.40, lookup-chain 3 | 3 | 147.2 / 149.2 | 148.1 / 149.1 | 2.2 / 2.25 | 0.81 / 2.88 | 287/300 |
| Strata upstream | UD-Q4_K_XL | MTP (in-file blk.40, native), spec 4, min-p 0.5 | 3 | 131.6 / 126.5 | 131.3 / 126.4 | 2.24 / 2.17 | 0.88 / 3.14 | 293/300 |
| llama.cpp | UD-Q4_K_XL | DFlash2 (RadixArk -> GGUF bf16), n-max 3 | 3 | 98.9 / 101.9 | 102.2 / 103.1 | 2.36 / 2.41 | 1.68 / 6.38 | 291/300 |
| vLLM | Quark MXFP4 (same checkpoint as ours; MXFP4 via Quark emulation on gfx1100) | MTP, 1 token | 1 | 67.1 / 67.5 | 67.4 / 67.8 | 1.78 / 1.78 | 1.56 / 6.71 | 286/300 |
| SGLang (AMD RDNA contest image) | UD-Q4_K_M (contest-pinned revision) | none (no MTP / graphs per its README) | 1 | 15.8 / 15.8 | 15.8 / 15.7 | 1.0 / 1.0 | 2.22 / 9.75 | 291/300 |

![旧集合上各引擎的解码速度](./w7900d-data/fig_competitors_oldset.zh.svg)

同一套 GSM8K-300（生成，`gsm300.md`）：

| engine | weights | GSM8K-300 |
|---|---|---|
| tokenspeed, final candidate (this branch) | Quark MXFP4 experts, int4/int8 dense (load-time) | 286/300 |
| tokenspeed, decode build (this branch) | Quark MXFP4 experts, int4/int8 dense (load-time) | 288/300 |
| tokenspeed upstream (platform fix only) | Quark MXFP4 | 283/300 |
| Strata-rdna3 (community fork) | UD-IQ4_XS | 291/300 |
| Strata-rdna3 (community fork) | UD-Q4_K_M | 289/300 |
| Carnelian | UD-IQ4_XS | 287/300 |
| Strata upstream | UD-Q4_K_XL | 293/300 |
| llama.cpp | UD-Q4_K_XL | 291/300 |
| vLLM | Quark MXFP4 (same checkpoint as ours; MXFP4 via Quark emulation on gfx1100) | 286/300 |
| SGLang (AMD RDNA contest image) | UD-Q4_K_M (contest-pinned revision) | 291/300 |

最终候选在旧集合上的回答（生成，`answers_final.md`）：

| configuration | prompt | requests | decode tok/s | tokens/step | refusals | retrieval pass | first 64 tokens = reference |
|---|---|---|---|---|---|---|---|
| final candidate | 4K | 90 | 267.3 | 2.458 | 0 | 90 | 90/90 |
| final candidate | 16K | 90 | 252.7 | 2.360 | 0 | 90 | 90/90 |

### 13.2 leave-one-out 之后采纳的解码改动

生成（`decode_steps.md`）：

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

包括被放弃的改动在内的完整列表见 `levers.md` 以及第 3、4、9-11 节。

### 13.3 TRANS 隐患案例

- *现象。* 极少数情况下，某次 hc3 launch 在输入全部有限时往 `mixed` 输出里写出一行非有限值；NaN 传到 logits，请求开始输出非法 token
  （`hc3v1061_guard_trip.txt`）。刷缓存的压力测试和逐位 kernel 测试都没有出现过。
- *原因。* hc3 的快速 sigmoid 用内联汇编写了 `v_exp_f32` 和 `v_rcp_f32`。gfx11 上 VALU 在几条指令内读取 TRANS 结果之前必须有
  `s_waitcnt_depctr depctr_va_vdst(0)`；LLVM 只在自己生成的 TRANS 指令之后插入它，看不到内联汇编内部。
- *二分*（`hc3_trans_bisect.tsv`，开守卫，每行一次服务启动）：一个 11 行的阶段 A load 重排让旧 kernel 文件出错。在完全相同的布局上，
  `bs03`（汇编里加等待）两次启动分别回答 37 和 34 个请求，没有守卫记录；`bs03c`（同样位置放 `s_nop 0`）在第 1 个解码步就触发。
  填充对照 `bs04n0`（只改偏移）和 `bs05n14`（只改 load 顺序）都干净。
- *修复与门槛。* 等待写进 `_rcp` 和 `_exp2` 的汇编字符串（输出逐位不变）；静态扫描 `tools/w7900d/bench/scan_asm_trans_hazard.py`
  修复前数出 249 处未保护的使用，修复后为 0（`hc3_fix_gates.txt`），每个构建都必须报告 0。

### 13.4 探针表

新启动拒答探针（生成，`refusal_fresh_start.md`；margin = 新 prefill 首 token 的 top-1 与 top-2 logprob 之差，0.0 表示 bf16 下恰好打平）：

| configuration | build | starts | prompt | refused / starts | first token (most common) | margin |
|---|---|---|---|---|---|---|
| B1topk_a | decode build, TSW7_TOPK_TRITON=0 | 1 | 4K seed 1 | 0/1 | `Here` | 1.375 |
| B1topk_a | decode build, TSW7_TOPK_TRITON=0 | 1 | 16K seed 22 | 0/1 | `#` | 1.5 |
| L1dense | decode build, dense quantized GEMVs off | 1 | 4K seed 1 | 0/1 | `Here` | 0.125 |
| L1dense | decode build, dense quantized GEMVs off | 1 | 16K seed 22 | 0/1 | `I` | 0.0 |
| L4topk | decode build, top-k/routing/vocab switches off | 1 | 4K seed 1 | 0/1 | `Here` | 1.375 |
| L4topk | decode build, top-k/routing/vocab switches off | 1 | 16K seed 22 | 0/1 | `#` | 1.5 |
| R3a | decode build + routing / LM-head alignment | 1 | 4K seed 1 | 0/1 | `Here` | 1.0 |
| R3a | decode build + routing / LM-head alignment | 1 | 16K seed 22 | 0/1 | `#` | 1.875 |
| p3base1 | decode build | 1 | 4K seed 1 | 1/1 | `I` | 0.0 |
| p3base1 | decode build | 1 | 16K seed 22 | 1/1 | `I` | 0.0 |
| p3up1 | upstream (platform fix only) | 1 | 4K seed 1 | 0/1 | `Here` | 1.0 |
| p3up1 | upstream (platform fix only) | 1 | 16K seed 22 | 0/1 | `#` | 1.875 |
| rep-rf | routing / LM-head alignment, no MoE prefill kernel | 10 | 4K seed 1 | 0/10 | `Here` | 1.0 |
| rep-rf | routing / LM-head alignment, no MoE prefill kernel | 10 | 16K seed 22 | 0/10 | `#` | 1.875 |
| rep-rf | routing / LM-head alignment, no MoE prefill kernel | 10 | 4K seed 19 | 10/10 | `I` | 1.125 |
| rep-rf | routing / LM-head alignment, no MoE prefill kernel | 10 | 16K seed 29 | 10/10 | `I` | 1.0 |
| rep-rfmp | routing / LM-head alignment + MoE prefill kernel | 10 | 4K seed 1 | 0/10 | `Here` | 0.875 |
| rep-rfmp | routing / LM-head alignment + MoE prefill kernel | 10 | 16K seed 22 | 0/10 | `**` | 2.125 |
| rep-rfmp | routing / LM-head alignment + MoE prefill kernel | 10 | 4K seed 19 | 0/10 | `Here` | 1.0 |
| rep-rfmp | routing / LM-head alignment + MoE prefill kernel | 10 | 16K seed 29 | 0/10 | `**` | 1.125 |
| rep-up | upstream (platform fix only) | 10 | 4K seed 1 | 0/10 | `Here` | 1.0 |
| rep-up | upstream (platform fix only) | 10 | 16K seed 22 | 0/10 | `#` | 1.875 |
| rep-up | upstream (platform fix only) | 10 | 4K seed 19 | 0/10 | `I` | 1.125 |
| rep-up | upstream (platform fix only) | 10 | 16K seed 29 | 10/10 | `I` | 1.0 |
| wide-fin | w56 (w57 + the dropped alignment) | 10 | 4K seed 1 | 0/10 | `**` | 0.75 |
| wide-fin | w56 (w57 + the dropped alignment) | 10 | 4K seed 13 | 0/10 | `**` | 0.125 |
| wide-fin | w56 (w57 + the dropped alignment) | 10 | 4K seed 19 | 0/10 | `Here` | 0.875 |
| wide-fin | w56 (w57 + the dropped alignment) | 10 | 4K seed 23 | 0/10 | `Here` | 1.25 |
| wide-fin | w56 (w57 + the dropped alignment) | 10 | 16K seed 10 | 0/10 | `Here` | 0.75 |
| wide-fin | w56 (w57 + the dropped alignment) | 10 | 16K seed 19 | 0/10 | `Here` | 0.5 |
| wide-fin | w56 (w57 + the dropped alignment) | 10 | 16K seed 22 | 0/10 | `Here` | 0.375 |
| wide-fin | w56 (w57 + the dropped alignment) | 10 | 16K seed 25 | 0/10 | `**` | 0.125 |
| wide-fin | w56 (w57 + the dropped alignment) | 10 | 16K seed 27 | 0/10 | `**` | 1.0 |
| wide-fin | w56 (w57 + the dropped alignment) | 10 | 16K seed 29 | 0/10 | `**` | 0.75 |
| wide-up | upstream (platform fix only) | 10 | 4K seed 1 | 0/10 | `Here` | 1.0 |
| wide-up | upstream (platform fix only) | 10 | 4K seed 13 | 0/10 | `##` | 1.25 |
| wide-up | upstream (platform fix only) | 10 | 4K seed 19 | 0/10 | `I` | 1.125 |
| wide-up | upstream (platform fix only) | 10 | 4K seed 23 | 0/10 | `**` | 0.125 |
| wide-up | upstream (platform fix only) | 10 | 16K seed 10 | 0/10 | `##` | 0.0 |
| wide-up | upstream (platform fix only) | 10 | 16K seed 19 | 0/10 | `**` | 0.125 |
| wide-up | upstream (platform fix only) | 10 | 16K seed 22 | 0/10 | `#` | 1.875 |
| wide-up | upstream (platform fix only) | 10 | 16K seed 25 | 0/10 | `AL` | 0.5 |
| wide-up | upstream (platform fix only) | 10 | 16K seed 27 | 0/10 | `**` | 1.25 |
| wide-up | upstream (platform fix only) | 10 | 16K seed 29 | 10/10 | `I` | 1.0 |
| wide-w57 | w57 (previous build) | 10 | 4K seed 1 | 0/10 | `Here` | 0.625 |
| wide-w57 | w57 (previous build) | 10 | 4K seed 13 | 0/10 | `Here` | 1.0 |
| wide-w57 | w57 (previous build) | 10 | 4K seed 19 | 0/10 | `Here` | 2.0 |
| wide-w57 | w57 (previous build) | 10 | 4K seed 23 | 0/10 | `I` | 0.25 |
| wide-w57 | w57 (previous build) | 10 | 16K seed 10 | 0/10 | `The` | 0.25 |
| wide-w57 | w57 (previous build) | 10 | 16K seed 19 | 0/10 | `**` | 0.75 |
| wide-w57 | w57 (previous build) | 10 | 16K seed 22 | 0/10 | `Here` | 1.0 |
| wide-w57 | w57 (previous build) | 10 | 16K seed 25 | 0/10 | `Here` | 0.625 |
| wide-w57 | w57 (previous build) | 10 | 16K seed 27 | 0/10 | `The` | 0.125 |
| wide-w57 | w57 (previous build) | 10 | 16K seed 29 | 0/10 | `**` | 0.375 |
| wide-w61 | final candidate | 10 | 4K seed 1 | 0/10 | `Here` | 0.625 |
| wide-w61 | final candidate | 10 | 4K seed 13 | 0/10 | `Here` | 1.0 |
| wide-w61 | final candidate | 10 | 4K seed 19 | 0/10 | `Here` | 2.0 |
| wide-w61 | final candidate | 10 | 4K seed 23 | 0/10 | `I` | 0.25 |
| wide-w61 | final candidate | 10 | 16K seed 10 | 0/10 | `The` | 0.25 |
| wide-w61 | final candidate | 10 | 16K seed 19 | 0/10 | `**` | 0.75 |
| wide-w61 | final candidate | 10 | 16K seed 22 | 0/10 | `Here` | 1.0 |
| wide-w61 | final candidate | 10 | 16K seed 25 | 0/10 | `Here` | 0.625 |
| wide-w61 | final candidate | 10 | 16K seed 27 | 0/10 | `The` | 0.125 |
| wide-w61 | final candidate | 10 | 16K seed 29 | 0/10 | `**` | 0.375 |

接受率交叉实验，两个长度合并（取自 `accept_crossover.md`；a = 生产路径，m / q / g = 开启 MoE / QSA / GDN prefill kernel；aM = 生产目标模型、
草稿模型拿 m 路径的 tap，mO 相反，mZ 为零上下文，mX 为噪声）：

| comparison | runs | n | base acc | arm acc | diff | 95% CI | % | p | prompts lower |
|---|---|---|---:|---:|---:|---|---:|---:|---:|
| aM vs a | 3 vs 8 | both | 2.465 | 2.472 | +0.0069 | [-0.0126, +0.0269] | +0.28% | 0.503 | 28/60 |
| mO vs m | 3 vs 4 | both | 2.418 | 2.424 | +0.0061 | [-0.0218, +0.0335] | +0.25% | 0.669 | 31/60 |
| aQ vs a | 3 vs 8 | both | 2.465 | 2.458 | -0.0071 | [-0.0311, +0.0166] | -0.29% | 0.568 | 32/60 |
| qO vs q | 2 vs 4 | both | 2.473 | 2.478 | +0.0055 | [-0.0290, +0.0390] | +0.22% | 0.752 | 23/60 |
| aG vs a | 3 vs 8 | both | 2.465 | 2.461 | -0.0040 | [-0.0313, +0.0222] | -0.16% | 0.776 | 31/60 |
| gO vs g | 2 vs 5 | both | 2.467 | 2.480 | +0.0135 | [-0.0124, +0.0407] | +0.55% | 0.330 | 34/60 |
| mZ vs m | 1 vs 4 | both | 2.418 | 2.219 | -0.1986 | [-0.2355, -0.1609] | -8.22% | 0.000 | 54/60 |
| mX vs m | 1 vs 4 | both | 2.418 | 2.405 | -0.0122 | [-0.0463, +0.0221] | -0.51% | 0.484 | 30/60 |

### 13.5 技术报告依据的数据文件

| 文件 | 内容 |
|---|---|
| `headline.md`、`limits.md` | 生成：两个集合的主结果表；局限框中的数值 |
| `runs/divset/requests.tsv`、`runs/divset/<run>.md` | 多样化集合，每个请求一行；集合自带工具生成的每次运行的表 |
| `competitors/divset_headline_src.tsv`、`competitors/divset_arms.tsv`、`competitors/divset.tsv`、`competitors/lead.tsv` | 多样化集合对比的输入、由其生成的表、统一口径的每步 token 数 |
| `competitors/old_set.tsv`、`competitors/old_set_req.tsv`、`competitors.md` | 旧集合对比（按臂、按请求）及全部生成的对比表 |
| `runs/prefill/*.tsv`、`prefill_levers.md` | prefill A/B 和各门槛的逐请求 TTFT/解码数据；生成的改动表 |
| `runs/answers/final.tsv`、`answers_final.md` | 最终候选在旧集合上的回答 |
| `gsm_final.md`、`gsm300.md`、`runs/gsmfull_*.jsonl`、`runs/gsm8shot_*.jsonl`、`runs/gsm300_final.jsonl` | GSM8K 运行与比较 |
| `final_gates.txt`、`final_gates_w56.txt`、`hc3_fix_gates.txt` | 门槛记录（最终候选、w56、解码构建） |
| `alignment_test.md`、`runs/divset/alignment_chat4k.tsv` | 已放弃的 prefill 对齐：chat 4K 开/关的新启动测试 |
| `oldset_style.md`、`runs/answers/final_w56.tsv`、`runs/prefill/final_gate_w56.tsv`、`runs/prefill/periods_*_gate.txt` | 旧集合回答风格与步周期，最终候选对 w56 |
| `kl.md`、`kl_upstream.txt`、`kl_w56.txt`、`kl_w57.txt`、`kl_final.txt`、`moe_pf_kl.txt` | kl-ref-2k 的 KL |
| `ledger.md`、`runs/ledger/ledger.tsv`、`int4_kernel_accuracy.txt`、`gptq_errors.txt`、`gptq_provenance.txt`、`determinism.txt`、`hc3det_cost.txt` | 账本任务的发现、二分、根因与修复；确定性 |
| `abd.md`、`runs/divset/abd.tsv` | 多样化集合上 w57 / 最终候选 / 不开确定性归约的交替 A/B |
| `final_gates_w57.txt`、`runs/answers/final_w57.tsv`、`runs/prefill/final_gate_w57.tsv`、`runs/gsm300_w57.jsonl` | 上一个构建 w57 的门槛与数据 |
| `hc3_trans_bisect.tsv`、`hc3v1061_guard_trip.txt` | TRANS 隐患二分及其解释的守卫记录 |
| `refusal_fresh_start.md`、`runs/refusal/fresh_start.tsv` | 新启动拒答探针 |
| `accept_crossover.md` | 接受率交叉实验 |
| `contributions_period.md`、`decode_steps.md`、`dconf_divset.md`、`kl.md` | 生成的解码、DCONF 和 KL 表 |
| `prefill_profile_4k.txt`、`prefill_profile_16k.txt`、`prefill_profile_strata_4k.txt` | prefill kernel 分类 |
| `lab-notes.md` | 微基准与设计数字的记录 |
| `fig_*.svg`、`fig_*.zh.svg` | 图（英文、中文），由 `figures.py` 生成 |

### 13.6 已放弃的 prefill 对齐与旧集合 16K 的回答风格

w56（最终候选加上 prefill 路由 / LM head 对齐）在多样化集合 chat 任务 4K 上的新启动测试（生成，`alignment_test.md`）：

| 对齐 | 启动次数 | chat-4K-r7 拒答 / 启动次数 | 其他 chat-4K 拒答 |
|---|---|---|---|
| 开 | 3 | 3/3 | 0 |
| 关 | 3 | 0/3 | 0 |

旧集合上最终候选与 w56 的回答风格（生成，`oldset_style.md`，含两者门槛运行的步周期和每张卡的 16K 解码速度）：

| 构建 | 提示词 | 解码 tok/s | 回答以粗体标题开头的提示词 | 每步 token（粗体标题开头） | 每步 token（“Here are” 开头） |
|---|---|---|---|---|---|
| 最终候选 | 4K | 264.5 | 7/30 | 2.24 | 2.47 |
| 最终候选 | 16K | 254.2 | 14/30 | 2.19 | 2.54 |
| w56 | 4K | 263.5 | 10/30 | 2.27 | 2.47 |
| w56 | 16K | 262.1 | 8/30 | 2.19 | 2.55 |
