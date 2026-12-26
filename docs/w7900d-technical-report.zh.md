# 单卡 Radeon PRO W7900D 上 Qwen4-35B-A3B 单用户解码 250+ tok/s 技术报告

本报告说明 tokenspeed 如何在一张 Radeon PRO W7900D（gfx1100，RDNA3）上，把 Qwen4-35B-A3B（MXFP4）的单用户解码做到 257.1 tok/s，
只讲核心技术和各自的贡献。

所有数字都来自 [`w7900d-data/`](./w7900d-data/README.md) 中的文件。标注“生成”的表格和两张图都由 `tools/w7900d/report/regen.sh`
从原始数据重建；微基准和设计数字见 [`w7900d-data/lab-notes.md`](./w7900d-data/lab-notes.md)。逐项 A/B 的完整记录，包括没有收益的
尝试，见[优化报告](./w7900d-optimization-report.zh.md)。

英文版：[w7900d-technical-report.md](./w7900d-technical-report.md)。

## 1. 问题与条件

**模型。** Qwen4-35B-A3B 是 40 层的混合模型：
- 30 层用 GDN 线性注意力，10 层用 QSA 稀疏注意力；
- 每层都有 256 个专家的 MoE 块（top-8 加一个共享专家）；
- 每个块外面都包着 hyper-connection：4 条残差流，用学到的动态权重混合。

checkpoint 是 `amd/Qwen4-35B-A3B-Quark-MXFP4`（专家为 MXFP4，稠密权重为 BF16）。投机解码用 DFlash2 草稿模型：5 层，块长 8 个
token，所以每步验证 1 个锚点 token 加 7 个草稿。

**硬件。** 一张 W7900D：gfx1100（RDNA3），wave32，48 GB。这张卡上的微基准（`lab-notes.md`）：
- **访存。** DRAM 最好约 850 GB/s（简单单 load 循环约 580 GB/s）；96 MB Infinity Cache（MALL）约 2.5 TB/s；L2 为 3.6-4.6 TB/s。
- **M=8 的计算。**
  - int8 `v_dot4` 的速率约为 FP16 dot2 的一半；
  - WMMA 16x16x16 在 M=8 时只和 dot4 持平，要到 M=16 才划算；
  - 双发射的 `v_dual_dot2acc_f32_bf16` 只有两半读同一个标量寄存器时才能跑满。
- **派发。** HIP graph 里一个 kernel 带默认内存 acquire 时，命令处理器开销约 3.3 µs，去掉 acquire 约 2.3 µs。
- **原子操作。** fp32 原子加只能做到每秒约 10-50 G 次。
- **常驻 kernel 不划算。** 常驻 kernel 里跨 CTA 交接一次每阶段 23.3 µs，而 graph 节点只要约 2.2 µs。所以 gfx950 上那种“一个
  kernel 跑完整层”（解码 monokernel）的做法在这里不划算。

**为什么 RDNA3 上单用户解码难。** batch 1、验证窗口 8 行时，几乎每个运算都是 M=8 的细长矩阵乘向量：每字节权重对应的计算太少，
藏不住延迟；每步的小操作又太多，派发开销不能忽略。

**基线。** 上游 tokenspeed 在 gfx1100 上起不来：平台层的 occupancy 查询在 QSA block-score kernel 上失败。加上这个平台修复、
关掉本分支全部优化开关后（下称“上游路径”），同一张卡 4K 解码 60.7 tok/s，每步 GPU kernel 时间 39.08 ms、1518 个 kernel，其中一半
以上花在 hipBLASLt BF16 GEMM 上（`kernel_profile_upstream.txt`）。同一张卡、同一套提示词下，Strata 为 204.1 tok/s（第 4 节表格）。

## 2. 方案结构

![一个解码步](./w7900d-data/fig_decode_step.png)

一个解码步就是一次 HIP graph 回放：
1. **验证前向。** 目标模型把 8 行跑过 40 层。每层里：
   - hc3 合并 4 条残差流；
   - in_proj W4V GEMV 送入 mixer（Gluon GDN verify 或 QSA 稀疏注意力），之后接 out_proj；
   - 第二个 hc3 把结果混回各条残差流；
   - 融合 router 选出专家，再由两个 MoE kernel 依次做 gate_up（共享专家已并入）和 down。
2. **验证。** LM head 给所有行打分，贪心验证接受最长的匹配草稿前缀。
3. **起草。** DFlash2 草稿模型读取目标模型 5 层的 hidden state，提出下一个 8 token 块；候选选择和 walk 都在 GPU 上完成；
   置信度截断标出下一步哪些行值得验证。
4. **刷新。** graph 外有一小段 eager 工作，在两次回放之间刷新元数据。

时间花在哪里：上游路径对比本分支（由两份 kernel profile 生成，`profiles.md`）：

![每个解码步的 GPU 时间](./w7900d-data/fig_step_breakdown.png)

| profile | 解码步数 | 每步 kernel 数 | 每步 GPU kernel 时间（ms） |
|---|---|---|---|
| 上游路径（全部 TSW7 开关关闭） | 20 | 1518 | 39.08 |
| 本分支（第二轮最终配置） | 20 | 603 | 9.78 |

上游路径里 hyper-connection 的投影也走 hipBLASLt GEMM，所以图中算在“dense”里。每步 kernel 时间降到 1/4，kernel 数降到约 1/2.5；
投机解码再把 9.8 ms 的一步变成约 2.5 个 token。

## 3. 关键贡献

每项技术的贡献用“在最终配置里只关掉这一项”来测（leave-one-out，A/B 方法同第 4 节）。生成（`contributions.md`）：

| 关掉的部分 | 运行次数 | 步周期 ms | 增加 ms | 4K tok/s | 16K tok/s |
|---|---|---|---|---|---|
| 不关（最终配置） | 6 | 9.892 | | 258.1 | 231.1 |
| 量化稠密 GEMV（W8/W8A8/W4A8/W4V，BF16 多行） | 3 | 33.636 | +23.743 | 73.9 | 69.6 |
| MoE 解码 kernel（MXFP4 x A8、共享专家并入、融合 router） | 3 | 15.368 | +5.476 | 166.8 | 168.1 |
| hyper-connection kernel（hc_mix、hc3） | 3 | 14.416 | +4.524 | 190.5 | 153.3 |
| 草稿置信度截断及其 token 掩码路径 | 3 | 12.247 | +2.354 | 226.3 | 209.9 |
| 派发与代码驻留（去 AQL acquire、自失效、代码预热、MALL 不分配） | 3 | 12.040 | +2.148 | 223.7 | 195.3 |
| 注意力侧 kernel（DSA top-k、词表 top-k、草稿注意力、QSA gate） | 3 | 11.132 | +1.240 | 217.3 | 207.8 |
| Gluon GDN verify（含 in_proj epilogue 里的 conv） | 3 | 10.989 | +1.097 | 232.0 | 215.8 |
| 草稿端融合（草稿词表前缀、selector/walk/publish 融合、tap 拷贝） | 3 | 10.383 | +0.491 | 227.3 | 220.5 |

投机解码本身的贡献：同样的 kernel、不用草稿模型时，每个 token 一步 7.224 ms，4K 解码 137.9 tok/s；加上 DFlash2 和置信度截断后为
258.1。

“增加 ms”是在最终配置下单独关掉一项的边际代价，各项相加不等于总量。“步周期”是相邻两次回放开始之间的时间，包含 eager 工作。

### 3.1 M=8 的量化稠密 GEMV（关掉后 +23.7 ms）

稠密权重（注意力和 GDN 投影、hyper-connection 的 GEMV、草稿模型各层、LM head）在 checkpoint 里是 BF16。M=8 时 hipBLASLt 按分块
GEMM 处理，只用到很小一部分带宽。本分支换成为 gfx1100 写的权重量化 GEMV：

- **W8 与 W8A8。** int8 权重，每 32 个值一个 fp16 scale。W8A8 每次调用把 8 行激活一次性量化进 LDS，用 `v_dot4_i32_iu8` 做点积。
  W8 的 LM head 读权重达到 813 GB/s。
- **W4A8。** Q4_1 风格的无符号 4 bit 权重，每 32 个一个 fp16 scale 和最小值；每对 nibble 用 `v_dot4` 与 int8 激活点乘，最小值项由
  每组激活之和补上。大形状从 W8A8 换成 W4A8 后，M=8 时每步 GEMM 时间从 5.34 降到约 4.3 ms。
- **W4V**（最大的几个投影、10K 形状和 LM head）。A8 kernel 在 M=8 时卡在 `v_dot4` 吞吐上，W4V 改为激活保持 BF16、装进标量寄存器：
  - 每个 lane 负责两行权重，这样双发射 `v_dual_dot2acc_f32_bf16` 的两半读同一个标量寄存器，这是唯一能跑满双发射的写法；
  - Q4 nibble 转 BF16 每对只要一条 `v_and_or`；
  - 置信度截断只保留 4 行或更少时，走只算 4 行的路径。

  相比 W4A8：12352x2048 从 28.7 降到 24.8 µs，LM head 从 478.6 降到 436.7 µs；每步 -0.120 ms（`levers.md`）。
- **BF16 多行 GEMV**，处理剩下的小 BF16 形状。

**精度。** W4V 相对误差 2-3e-3，W4A8 为 5-6e-3。相对 BF16 参考的 KL：W8A8 加其他 kernel 为 0.1123（top-1 95.21%），与只量化权重的
W8 基线（0.1124 / 94.92%）相同。

### 3.2 MoE 解码 kernel（关掉后 +5.5 ms）

上游路径里 MoE 块每步要 8.3 ms kernel 时间（见第 2 节图）。本分支每层只用三次 launch：
1. **融合 router。** 一个 kernel 完成 gate GEMV 和 x 的 int8 量化，最后完成的 CTA 再算 softmax top-8（有序键，打平时取 id 小的）。
2. **gate_up。** 每个 CTA 负责一个（路由，32 行中间结果），路由放在 grid 的快轴：
   - 共享同一专家的路由连续执行，命中 L2：78.7 -> 68.3 µs，逐位一致；
   - 共享专家在同一次 launch 里作为每个 token 的一条额外路由来算：基准中每层 143.8 -> 113.2 µs；
   - SwiGLU 的输出直接以 int8 量化格式写出，down kernel 直接读，不需要单独的量化 launch。
3. **down。** 每个 CTA 负责一个（token，8 行输出），在寄存器里把 8 条路由和带门控的共享专家加起来，不用原子操作。

MXFP4 权重与 int8 激活相乘。每对 E2M1 码用两次 `v_perm_b32` 查表再相减精确解出（`2·e2m1(c) = perm(T, c) − perm(T, c ^ 8)`），
替代了每个权重字约 25 条 VALU：71.3 -> 62.9 µs，逐位一致。launch 形状用真实请求录下的路由调过。

**精度。** 激活从 A4 换成 A8，相对误差从 0.201 降到 0.018，KL 从 0.1169 降到 0.1074（top-1 94.97 -> 95.26%）。

### 3.3 hyper-connection kernel hc3（关掉后 +4.5 ms）

每个块的边界都要混合 4 条 2048 宽的残差流：
- 一个 264 x 8192 的投影生成动态权重和一个 256 维的低秩向量；
- 一个 256 -> 8192 的上投影加逐元素混合，更新各条残差流。

上游是两个 GEMM 加若干逐元素 kernel，每步约 78 次。

**设计。** hc3 用一次 launch 完成，分两个阶段，中间一个 grid barrier：
- **阶段 A**：先把残差流与块输出合并，并按每 32 个一组量化成 int8；每个 CTA 再算自己那段 512 宽 K 块、16 行输出的 split-K 投影
  部分和，用 fp32 原子加累加到双缓冲累加器里。缓冲区奇偶在设备上由 barrier 代数决定，所以 graph 怎么排都安全。
- **grid barrier**：没有阶段 B tile 的 CTA 到达计数后直接退出，只有 128 个 tile CTA 等待代数翻转。
- **阶段 B**：每个 tile 用累加器和 RMS 系数重建 P，做缩放 SiLU 并在 LDS 里量化，然后跑 W8A8 上投影（权重在阶段 A 之前就开始读，
  DRAM 延迟与阶段 A 重叠），最后写出混合后的残差流。

grid 正好填满常驻 wave 槽位（不超过 238 个 VGPR），barrier 要求如此。开置信度截断时，两个阶段都只算保留前缀的行。

**实测。** 把多次 launch 合成一次时，T=8 下整条链从 26.5 降到 23.3 µs，每步少约 160 个 graph 节点；到达即退出的 barrier 和 512:16
分块再降到 20.5 µs（每步 -0.108 和 -0.061 ms，`levers.md`）。

**精度。** KL 0.1124（top-1 95.21%）；唯一的不确定性来自 fp32 原子加的顺序。

### 3.4 投机解码：DFlash2 加置信度截断（137.9 -> 258.1 tok/s）

DFlash2 用 5 层草稿模型的一次前向（以目标模型的 tap 为条件）起草整个 8 token 块。本分支把草稿模型和验证前向放在同一个 graph 里：

- **候选。** 只用目标 LM head 的前 131072 行打分（`TSW7_DVOCAB`）。验证用完整词表，所以对输出无损：英文 token id 0%、中文 3% 在
  这个范围之外。以下三步各融合成一个 kernel：
  - 低秩转移打分（23.7 -> 7.1 µs，逐位一致）；
  - walk 尾部；
  - 窗口发布。
- **草稿置信度截断**（`TSW7_DCONF=0.25`）。草稿模型写出逐步选取概率的累乘，累乘低于 0.25 之后的行标为不值得验证。验证前向里所有
  按行并行的 kernel 都读这个掩码、跳过被截掉的行：
  - MoE kernel 跳过这些行的路由（MoE 开销与保留 token 数成正比）；
  - hc3 两个阶段只算保留前缀；
  - W4 GEMV 在保留 4 行或更少时走 4 行路径；
  - QSA 注意力跳过被截掉的行。

  阈值在 0.15-0.4 之间扫过，0.22-0.28 一段是平的。
- **graph 内记账。** 写置信度、生成掩码、截断接受数是三个小 Triton kernel（-0.126 ms）；目标模型的 tap 直接写进草稿模型的输入
  （`levers.md`）。

**实测。** 去掉置信度截断，每步多 2.354 ms；去掉草稿端融合，每步多 0.491 ms。

**精度。** 贪心验证的投机解码中，草稿端的改动不会改变输出，只影响接受率。

### 3.5 派发开销与代码驻留（关掉后 +2.1 ms）

每步约 600 个 kernel，命令处理器开销和冷代码都成了一阶问题：

- **去掉 acquire。** ROCm 运行时给每个 kernel 包加 agent 范围的内存 acquire，每次派发约 1 µs。本分支给所有 Triton/Gluon kernel
  加上自失效序言（`buffer_gl0_inv; buffer_gl1_inv; s_dcache_inv`），再用一个小的 rocprofiler-sdk 工具库，只对以这段序言开头的
  kernel 去掉包上的 acquire：graph 每节点开销从 3.27 降到 2.28 µs。没有序言的 kernel（torch、hipBLASLt、blit）保留 acquire。
  压力测试中，有序言时 0 次读到旧数据；不加序言直接去掉 acquire 时为 8e7 次。
- **代码预热。** 权重流经 L2 和 MALL 时会把 kernel 代码挤出去，每个 kernel 都要等自己的代码从 DRAM 读回（out_proj 热态 18.3 µs，
  模型内 29.2 µs）。两处修复：
  - `TSW7_CODEWARM` 在失效序言之后，每 128 B 用一条标量 load 预取 kernel 的代码段：冷态 29.2 -> 21.6 µs；
  - `TSW7_DLC=2` 让权重读取不在 MALL 中分配，代码和状态得以常驻。

### 3.6 注意力与线性注意力 kernel（关掉后分别 +1.2 和 +1.1 ms）

- **Gluon GDN verify。** 每个 wave 负责一个（head，16 个 value 列）。Gram 矩阵和 S·hᵀ 用 WMMA 算；8x8 的门控与衰减运算留在寄存器里；
  前代用 LDS 广播完成。保留历史的 key 也用 WMMA，fp32 拆成 BF16 高低两部分。
  - 基准：61-74 -> 12.3-12.6 µs，输出相对误差在 1.6e-4 以内；
  - 验证窗口的因果卷积放进 in_proj W4V 的 epilogue，与单独的 kernel 逐位一致。
- **QSA 一侧。**
  - DSA top-k 选择改为基于 L2 原子的 3 轮直方图：16K 43.3 -> 29.3 µs，逐位一致；
  - 草稿注意力合成一次 launch，带 K/V 预取，最后到达的 program 负责合并：31.8 -> 17.3 µs；
  - 注意力输出门控放进 QSA merge kernel。

## 4. 结果

生成（`summary.md`、`comparison.md`）：

| 引擎 | 4K 解码 tok/s | 16K 解码 tok/s | 测量方式 |
|---|---|---|---|
| tokenspeed 上游路径（全部 TSW7 开关关闭） | 60.7 | 65.0 | 2 次运行，客户端计时 |
| tokenspeed 本分支，不用投机解码 | 137.9 | 136.9 | 2 次运行，客户端计时 |
| tokenspeed 本分支（第二轮最终配置） | 257.1 | 230.4 | 24 次运行，客户端计时 |
| Strata b972053c4 | 204.1 | 206.9 | 3 个请求，服务端计时 |
| Crimson | 211.0 | 218.5 | 3 个请求，服务端计时 |
| Carnelian v2026.12.8（最好的模式：iq4xs-mtp） | 163.4 | 156.4 | 3 个请求，服务端计时 |

- **步时间。** 最终配置 24 次运行，每次回放平均 9.767 ms（9.67-9.83）。
- **精度门槛。**
  - GSM8K（测试集前 300 题，贪心）：最终配置 288/300（`gsm_round2_final.txt`），之前各配置在 287-290 之间（`gsm_*.txt`）。
  - 长上下文检索：每个基准请求都必须复述提示词里埋的三个参考编号；4K 和 16K 各 810 个请求全部通过（`summary.md`）。
- **方法。**
  - 每次运行是一个独立服务进程；冻结的英文提示词 4096 和 16384 token 各发两次，贪心解码，输出 256 token，客户端计时。
  - A/B 在 3 张卡上交替运行（off、on、on、off）。决策看步时间，因为单次运行的 4K tok/s 波动约 ±15%：贪心解码加 fp32 原子操作，
    偶尔会翻转一个几乎打平的 token，从而改变请求剩余部分的草稿接受率。
  - 最终配置 24 次运行，4K 在 234.3-277.3 tok/s 之间，步时间保持在 9.67-9.83 ms。

## 5. 剩余空间

- **带宽上限差距。** 每步约读 3.2 GB 权重和状态，按约 850 GB/s 计为 3.7-4.0 ms，实测 9.8 ms。
- **MoE。** 差距最大：约 75 µs/层，上限约 37 µs（49%）。冷缓存基准中 gate_up + down 为 70.7 µs，gather 读下限为 41.9 µs。
- **hc3 和 out_proj。** hc3 只到字节上限的约 21%，GDN out_proj 39%，两者都受串行延迟限制，而不是数据量。
- **派发。** 还有约 600 个 kernel（每个 2.3 µs 的派发下限），以及回放之间约 0.18 ms 的 eager 工作。
- **接受率。** 每个验证步约 2.7 个 token，每多接受 0.1 个草稿约值 4%。
