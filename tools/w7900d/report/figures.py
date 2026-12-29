# Copyright (c) 2026 LightSeek Foundation
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

"""Figures for docs/w7900d-technical-report*.md and the appendix of the optimization report, generated from the files
in docs/w7900d-data.

usage: figures.py DATA_DIR

Writes vector SVG files into DATA_DIR, each in English (fig_<name>.svg) and Chinese (fig_<name>.zh.svg); run
final_tables.py first (several figures read its tables):
- fig_decode_step: one decode step and one verify layer as a flow, with kernel-group times from the round-2 profile;
- fig_step_breakdown: GPU kernel time per decode step by kernel group, upstream path vs this branch;
- fig_step_progress: decode step period over the adopted changes (decode_steps.md);
- fig_prefill_breakdown: GPU time of one 4K prefill by kernel class, this branch before the prefill work vs Strata;
- fig_competitors: diverse-set decode tok/s of every engine on the competitor card, annotated with weight GB per
  single-row step and tokens per verify step (competitors/divset_report.tsv, written by final_tables.py; tokenspeed's tokens/step as a ratio of sums from
  competitors/lead.tsv, the convention of the other engines);
- fig_competitors_oldset: the same on the old set (competitors/old_set.tsv);
- fig_ttft: TTFT per build on both prompt sets, with the closest competitor (hatched) for reference.
Text uses Lato (Latin) and WenQuanYi Zen Hei (Chinese) when installed, matplotlib's default sans otherwise, and is
stored as paths.
"""

import csv
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.rcParams["svg.hashsalt"] = (
    "w7900d-report"  # stable ids: regen does not churn the SVGs
)
from matplotlib import font_manager

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

DATA = Path(sys.argv[1])
INSTALLED = {f.name for f in font_manager.fontManager.ttflist}
FONTS = [f for f in ("Lato", "WenQuanYi Zen Hei") if f in INSTALLED] or ["sans-serif"]
plt.rcParams.update(
    {
        "font.family": FONTS,
        "font.size": 9,
        "svg.fonttype": "path",
        "axes.edgecolor": "#b3b3b3",
        "axes.labelcolor": "#191919",
        "xtick.color": "#666666",
        "ytick.color": "#191919",
        "text.color": "#191919",
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)
# Categorical slots in fixed order (validated light-mode palette); text stays in the text inks.
SERIES = [
    "#257de0",
    "#f47230",
    "#00b894",
    "#f2a600",
    "#ee7fac",
    "#008a17",
    "#6a4ce2",
    "#9a9a9a",
]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"

# Every label, in English and Chinese. Engine, kernel and switch names stay as they are.
T = {
    "en": {
        "4K": "4K prompt",
        "16K": "16K prompt",
        "groups": [
            "MoE experts + router",
            "dense GEMV/GEMM (projections, heads)",
            "hyper-connections",
            "GDN linear attention",
            "sparse attention + drafter attention",
            "other (sampling, drafter glue, norms, copies)",
        ],
        "upstream_path": "upstream path\n(every TSW7 switch off)",
        "branch_r2": "this branch\n(round-2 profile)",
        "step_x": "GPU kernel time per decode step (ms)",
        "refresh": "metadata refresh,\nstate commit\n(eager, between replays)",
        "verify": "target verify forward: 8 rows (anchor + 7 drafts) x 40 layers",
        "head": "LM head, greedy verify,\naccept",
        "draft": "DFlash2 drafter (5 layers)\n+ draft head, selector,\nwalk, confidence cut",
        "next": "next step's 8 rows",
        "layer": "one layer of the verify forward (x40):",
        "layer_boxes": [
            "hc3: combine +\nprojection | grid\nbarrier | up + mix",
            "in_proj W4V\n(+ GDN conv)",
            "Gluon GDN verify (30)\nor QSA sparse\nattention (10)",
            "out_proj W4V\n(+ gated norm)",
            "hc3 (+ MoE\nrouter phases)",
            "MoE gate_up\n+ shared expert",
            "MoE\ndown",
        ],
        "legend_step": "kernel time per step (round-2 profile): MoE + router {0:.2f} ms, dense GEMV/GEMM {1:.2f} ms, "
        "hyper-connections {2:.2f} ms, GDN {3:.2f} ms, sparse + drafter attention {4:.2f} ms, other {5:.2f} ms",
        "progress_y": "decode step period (ms)",
        "progress_base": "round-2 set",
        "pf_classes": [
            "routed MoE",
            "QSA attention",
            "GDN",
            "dense GEMMs",
            "hyper-connections",
            "other",
        ],
        "pf_ours": "this branch before the\nprefill work (busy ms)",
        "pf_strata": "Strata-rdna3\n(busy ms, layers 1-39)",
        "pf_x": "GPU kernel time of one 4096-token prefill (ms)",
        "comp_div_x": "decode tok/s, diverse set: mean of the 5 per-task median decodes (2 runs), batch 1",
        "comp_old_x": "decode tok/s, old set: mean over 90 requests per length (30 for vLLM and SGLang), batch 1",
        "annot": "{gb} GB/step, {t4} / {t16} tokens/step",
        "annot_nogb": "{t4} / {t16} tokens/step",
        "ttft_x": "TTFT (s, median)",
        "old_set": "old set",
        "div_set": "diverse set",
        "strata_ref": "Strata-rdna3 UD-IQ4_XS",
        "builds": {
            "upstream tokenspeed (platform fix only)": "upstream tokenspeed",
            "decode build": "decode build",
            "MoE-prefill build": "MoE-prefill build",
            "final candidate": "final candidate",
        },
        "steps": {},
        "engines": {},
    },
    "zh": {
        "4K": "4K 提示词",
        "16K": "16K 提示词",
        "groups": [
            "MoE 专家 + 路由",
            "稠密 GEMV/GEMM（投影、输出头）",
            "hyper-connection",
            "GDN 线性注意力",
            "稀疏注意力 + 草稿注意力",
            "其他（采样、草稿胶水、归一化、拷贝）",
        ],
        "upstream_path": "上游路径\n（所有优化关闭）",
        "branch_r2": "本分支\n（第二轮 profile）",
        "step_x": "每个解码步的 GPU kernel 时间（ms）",
        "refresh": "元数据刷新、\n状态提交\n（两次回放之间，eager）",
        "verify": "目标模型验证前向：8 行（1 个锚点 + 7 个草稿）x 40 层",
        "head": "LM head、贪心验证、\n接受",
        "draft": "DFlash2 草稿模型（5 层）\n+ 草稿输出头、候选选择、\nwalk、置信度截断",
        "next": "下一步的 8 行",
        "layer": "验证前向中的一层（x40）：",
        "layer_boxes": [
            "hc3：合并 +\n投影 | 网格屏障\n| 上投影 + 混合",
            "in_proj W4V\n（+ GDN 卷积）",
            "Gluon GDN verify（30 层）\n或 QSA 稀疏\n注意力（10 层）",
            "out_proj W4V\n（+ 门控归一化）",
            "hc3（+ MoE\n路由阶段）",
            "MoE gate_up\n+ 共享专家",
            "MoE\ndown",
        ],
        "legend_step": "每步 kernel 时间（第二轮 profile）：MoE + 路由 {0:.2f} ms，稠密 GEMV/GEMM {1:.2f} ms，"
        "hyper-connection {2:.2f} ms，GDN {3:.2f} ms，稀疏 + 草稿注意力 {4:.2f} ms，其他 {5:.2f} ms",
        "progress_y": "解码步周期（ms）",
        "progress_base": "第二轮配置",
        "pf_classes": [
            "路由 MoE",
            "QSA 注意力",
            "GDN",
            "稠密 GEMM",
            "hyper-connection",
            "其他",
        ],
        "pf_ours": "本分支 prefill 工作之前\n（GPU 忙碌 ms）",
        "pf_strata": "Strata-rdna3\n（GPU 忙碌 ms，第 1-39 层）",
        "pf_x": "一次 4096 token prefill 的 GPU kernel 时间（ms）",
        "comp_div_x": "解码 tok/s，多样化集合：5 类任务解码中位数的平均（2 次运行），batch 1",
        "comp_old_x": "解码 tok/s，旧集合：每个长度 90 个请求的平均（vLLM 和 SGLang 为 30 个），batch 1",
        "annot": "每步 {gb} GB，每步 {t4} / {t16} token",
        "annot_nogb": "每步 {t4} / {t16} token",
        "ttft_x": "TTFT（s，中位数）",
        "old_set": "旧集合",
        "div_set": "多样化集合",
        "strata_ref": "Strata-rdna3 UD-IQ4_XS",
        "builds": {
            "upstream tokenspeed (platform fix only)": "上游 tokenspeed",
            "decode build": "解码构建",
            "MoE-prefill build": "MoE prefill 构建",
            "final candidate": "最终候选",
        },
        "steps": {
            "rfive": "减少草稿 launch、KV 槽位选择、稀疏注意力分块",
            "asii": "按保留行数定稀疏注意力分块数",
            "swig": "SwiGLU 并入草稿 GEMV",
            "gdnchain": "门控归一化并入 GDN 输出投影",
            "hcroute_cu": "MoE 路由并入 hc3（CU 模式构建）",
            "dnorm_cu": "草稿归一化并入其 GEMV",
            "w4v_epi": "W4 GEMV 布局与单遍收尾",
            "hc3v1061": "hc3 重写：原生原子操作、精简阶段 B",
            "gdn_conv_epi": "GDN 卷积收尾放进一个 LDS 窗口",
            "qsa_lat": "稀疏注意力减少相互依赖的 load",
        },
        "engines": {
            "tokenspeed, final candidate (this branch)": "tokenspeed 最终候选（本分支）",
            "tokenspeed, w57 (previous build)": "tokenspeed w57（上一个构建）",
            "tokenspeed upstream (fork base + gfx1100 platform fix)": "上游 tokenspeed（仅 gfx1100 平台修复）",
            "tokenspeed, decode build (this branch)": "tokenspeed 解码构建（本分支）",
            "tokenspeed upstream (platform fix only)": "上游 tokenspeed（仅平台修复）",
        },
    },
}


def ink_on(fill):
    r, g, b = (int(fill[i : i + 2], 16) / 255 for i in (1, 3, 5))
    return "white" if 0.2126 * r + 0.7152 * g + 0.0722 * b < 0.45 else INK


def save(fig, name, lang):
    fname = name + (".zh.svg" if lang == "zh" else ".svg")
    fig.savefig(
        DATA / fname, format="svg", bbox_inches="tight", metadata={"Date": None}
    )
    plt.close(fig)
    # Keep the SVG free of trailing whitespace so the repository's whitespace hook leaves it unchanged.
    path = DATA / fname
    path.write_text(
        "\n".join(line.rstrip() for line in path.read_text().splitlines()) + "\n"
    )
    print("wrote", fname)


def md_table(path, header_start):
    """Rows (lists of cells) of the first markdown table in `path` whose header starts with `header_start`."""
    rows, on = [], False
    for line in Path(path).read_text().splitlines():
        if line.startswith(header_start):
            on = True
            continue
        if on:
            if not line.startswith("|"):
                break
            if not line.startswith("|---"):
                rows.append([c.strip() for c in line.strip("|").split("|")])
    return rows


def engine_label(name, lang):
    name = T[lang]["engines"].get(name, name)
    if lang != "zh":
        return name
    return (
        name.replace(" (community fork)", "（社区分支）")
        .replace(" (closest-bytes check)", "（字节数最接近的对照）")
        .replace(", UD-", "，UD-")
    )


def hbar_stack(ax, cases, labels, colors, unit, min_label):
    for y, (name, vals) in enumerate(cases):
        left = 0.0
        for i, v in enumerate(vals):
            ax.barh(
                y,
                v,
                left=left,
                height=0.6,
                color=colors[i],
                edgecolor="white",
                linewidth=1.5,
                label=labels[i] if y == 0 else None,
            )
            if v >= min_label:
                ax.text(
                    left + v / 2,
                    y,
                    f"{v:.1f}",
                    ha="center",
                    va="center",
                    fontsize=7.5,
                    color=ink_on(colors[i]),
                )
            left += v
        ax.text(
            left * 1.01 + 0.1,
            y,
            f"{left:.1f} {unit}",
            va="center",
            fontsize=8.5,
            color=INK,
        )
    ax.set_yticks(range(len(cases)), [c[0] for c in cases])
    ax.invert_yaxis()
    ax.xaxis.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)


# ------------------------------------------------------------------ decode step breakdown (kernel profiles)
GROUPS = [
    r"moe|route_kernel|fused_moe|expert|softmax_topk|topk_softmax|_stage[12]|warpMergeSortTopK|bitonicSortKV"
    r"|softmax_warp|mm_mxfp4_decode_quantize|fused_gate_sigmoid|quantize_a8",
    r"w4v|w4a8|w8a8|w8_decode|bf16m|Cijk|gemv|_fwd_folded|matmul|mm_kernel",
    r"hc3|hc_mix|hyperconnection|projection_epilogue|mix_epilogue|_combine|combine_norm|Cijk_SB",
    r"gdn|conv1d|rmsnorm_gated|l2norm|retained|chunk_|fused_gdn|recurrent",
    r"qsa|sel3|dsa|_dattn|gqa|attention|attn",
]


def load_profile(path):
    text = Path(path).read_text().splitlines()
    steps = float(re.search(r"steps ([\d.]+)", text[0]).group(1))
    out = [0.0] * (len(GROUPS) + 1)
    for line in text[1:]:
        m = re.match(r"\s+([\d.]+) ms\s+[\d.]+% n=\s*\d+ avg=\s*[\d.]+us\s+(.+)$", line)
        if not m:
            continue
        for i, rx in enumerate(GROUPS):
            if re.search(rx, m.group(2)):
                out[i] += float(m.group(1)) / steps
                break
        else:
            out[-1] += float(m.group(1)) / steps
    return out


PROFILE_UP = load_profile(DATA / "kernel_profile_upstream.txt")
PROFILE_R2 = load_profile(DATA / "kernel_profile_round2.txt")


def step_breakdown(lang):
    t = T[lang]
    fig, ax = plt.subplots(figsize=(8.6, 2.6))
    hbar_stack(
        ax,
        [(t["upstream_path"], PROFILE_UP), (t["branch_r2"], PROFILE_R2)],
        t["groups"],
        SERIES[:5] + [SERIES[7]],
        "ms",
        1.0,
    )
    ax.set_xlabel(t["step_x"], color=INK2)
    ax.legend(
        fontsize=7.5,
        ncol=3,
        loc="upper center",
        bbox_to_anchor=(0.45, -0.32),
        frameon=False,
    )
    save(fig, "fig_step_breakdown", lang)


def decode_step(lang):
    t = T[lang]
    fig, ax = plt.subplots(figsize=(13, 6))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 44)
    ax.axis("off")

    def box(x, y, w, h, text, color, fs=10):
        ax.add_patch(
            FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4", fc=color, ec="none")
        )
        ax.text(
            x + w / 2,
            y + h / 2,
            text,
            ha="center",
            va="center",
            fontsize=fs,
            color=ink_on(color),
        )

    def arrow(x0, y0, x1, y1):
        ax.add_patch(
            FancyArrowPatch(
                (x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=14, color=INK2
            )
        )

    top = 27
    box(1, top, 14, 11, t["refresh"], SERIES[7])
    box(19, top, 40, 11, t["verify"], "#3d3d5c", fs=11)
    box(63, top, 15, 11, t["head"], SERIES[1])
    box(82, top, 17, 11, t["draft"], SERIES[6])
    for x0, x1 in ((15.8, 18.2), (59.8, 62.2), (78.8, 81.2)):
        arrow(x0, top + 5.5, x1, top + 5.5)
    arrow(90, top - 0.6, 90, top - 4)
    ax.text(90, top - 6.4, t["next"], ha="center", fontsize=9, color=INK2)
    ly = 5
    ax.text(1, ly + 13, t["layer"], fontsize=10, color=INK)
    colors = [
        SERIES[2],
        SERIES[1],
        SERIES[4],
        SERIES[1],
        SERIES[2],
        SERIES[0],
        SERIES[0],
    ]
    widths = [14, 11, 15, 11, 11, 12, 8]
    x = 1
    for i, (txt, c, w) in enumerate(zip(t["layer_boxes"], colors, widths)):
        box(x, ly, w, 10, txt, c, fs=8.5)
        if i:
            arrow(x - 1.2, ly + 5, x - 0.1, ly + 5)
        x += w + 1.5
    arrow(39, top - 0.6, 39, ly + 10.8)
    ax.text(
        50,
        0.3,
        t["legend_step"].format(*PROFILE_R2),
        ha="center",
        fontsize=8,
        color=INK2,
    )
    save(fig, "fig_decode_step", lang)


def step_progress(lang):
    t = T[lang]
    rows = md_table(DATA / "decode_steps.md", "| order |")
    names = [t["progress_base"]]
    vals = [float(rows[0][3].split("->")[0])]
    for r in rows:
        names.append(t["steps"].get(r[2], r[1]))
        vals.append(float(r[3].split("->")[1]))
    fig, ax = plt.subplots(figsize=(9.5, 4.2))
    xs = list(range(len(vals)))
    ax.plot(xs, vals, color=SERIES[0], linewidth=2, marker="o", markersize=5)
    for i in (0, len(vals) - 1):
        ax.annotate(
            f"{vals[i]:.3f} ms",
            (i, vals[i]),
            textcoords="offset points",
            xytext=(-10, 8),
            fontsize=8.5,
        )
    ax.set_ylim(0, max(vals) * 1.12)
    ax.set_xticks(xs, names, rotation=35, ha="right", fontsize=8)
    ax.set_ylabel(t["progress_y"], color=INK2)
    ax.yaxis.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    save(fig, "fig_step_progress", lang)


# ------------------------------------------------------------------ prefill breakdown at 4K
def ours_class(name):
    if name.startswith(("MoE", "router")):
        return 0
    if name.startswith("QSA"):
        return 1
    if name.startswith("GDN"):
        return 2
    if name.startswith(("dense", "shared expert")):
        return 3
    if name.startswith("hc"):
        return 4
    return 5


def strata_class(name):
    for key, i in (("MoE", 0), ("QSA", 1), ("GDN", 2), ("dense", 3), ("hc", 4)):
        if name.startswith(key):
            return i
    return 5


PF_OURS = [0.0] * 6
for line in (DATA / "prefill_profile_4k.txt").read_text().splitlines()[2:]:
    m = re.match(r"(.+?)\s+([\d.]+)\s+[\d.]+\s+\d+\s+[\d.]+$", line)
    if m:
        PF_OURS[ours_class(m.group(1))] += float(m.group(2))
PF_STRATA = [0.0] * 6
for line in (DATA / "prefill_profile_strata_4k.txt").read_text().splitlines()[1:]:
    m = re.match(r"\s+(.+?)\s+([\d.]+) ms n=\d+$", line)
    if m:
        PF_STRATA[strata_class(m.group(1))] += float(m.group(2))


def prefill_breakdown(lang):
    t = T[lang]
    fig, ax = plt.subplots(figsize=(8.6, 2.4))
    colors = [SERIES[0], SERIES[4], SERIES[3], SERIES[1], SERIES[2], SERIES[7]]
    hbar_stack(
        ax,
        [(t["pf_ours"], PF_OURS), (t["pf_strata"], PF_STRATA)],
        t["pf_classes"],
        colors,
        "ms",
        60,
    )
    ax.set_xlabel(t["pf_x"], color=INK2)
    ax.legend(
        fontsize=7.5,
        ncol=6,
        loc="upper center",
        bbox_to_anchor=(0.45, -0.35),
        frameon=False,
    )
    save(fig, "fig_prefill_breakdown", lang)


# ------------------------------------------------------------------ same-card engines
def competitor_chart(eng, annot, bold_prefix, xlabel, fname, lang):
    t = T[lang]
    order = sorted(eng, key=lambda k: eng[k]["4096"])
    fig, ax = plt.subplots(figsize=(9.6, 0.62 * len(order) + 1.0))
    h = 0.36
    for i, k in enumerate(order):
        for j, n in enumerate(("4096", "16384")):
            y = i + (0.5 - j) * h
            ax.barh(
                y,
                eng[k][n],
                height=h,
                color=SERIES[j],
                edgecolor="white",
                linewidth=1.5,
                label=(t["4K"] if j == 0 else t["16K"]) if i == 0 else None,
            )
            ax.text(
                eng[k][n] + 3,
                y,
                f"{eng[k][n]:.1f}",
                va="center",
                fontsize=7.5,
                color=INK,
            )
        if annot.get(k):
            top = max(eng[k].values())
            ax.text(top + 42, i, annot[k], va="center", fontsize=7, color=INK2)
    ax.set_yticks(range(len(order)), [engine_label(k, lang) for k in order], fontsize=8)
    for tl, k in zip(ax.get_yticklabels(), order):
        if k.startswith(bold_prefix):
            tl.set_fontweight("bold")
    ax.set_xlim(0, max(max(v.values()) for v in eng.values()) * 1.6)
    ax.set_xlabel(xlabel, color=INK2)
    ax.xaxis.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
    ax.legend(fontsize=8, loc="lower right", frameon=False)
    save(fig, fname, lang)


OLD = list(csv.DictReader(open(DATA / "competitors/old_set.tsv"), delimiter="\t"))
DIV = list(csv.DictReader(open(DATA / "competitors/divset_report.tsv"), delimiter="\t"))


LEAD = {
    r["engine"]: r
    for r in csv.DictReader(open(DATA / "competitors/lead.tsv"), delimiter="\t")
}


def competitors(lang):
    t = T[lang]
    deng, dann = {}, {}
    for r in DIV:
        deng[r["engine"]] = {n: float(r[f"decode_{n}"]) for n in ("4096", "16384")}
        fmt = t["annot"] if r["gb_per_token"] else t["annot_nogb"]
        # tokens/step as a ratio of sums (the other engines' convention) where final_tables.py computed it
        src = LEAD.get(r["engine"])
        t4, t16 = (
            (src["tok_step_ros_4096"], src["tok_step_ros_16384"])
            if src
            else (r["tok_step_4096"], r["tok_step_16384"])
        )
        dann[r["engine"]] = fmt.format(gb=r["gb_per_token"], t4=t4, t16=t16)
    competitor_chart(
        deng, dann, "tokenspeed,", t["comp_div_x"], "fig_competitors", lang
    )
    oeng, oann, gb, ts = {}, {}, {}, {}
    for r in OLD:
        if int(r["requests"]) < 30 or "earlier decode build" in r["engine"]:
            continue  # smoke rows and superseded builds
        key = (
            f"{r['engine']}, {r['quant']}"
            if r["engine"].startswith("Strata-rdna3")
            else r["engine"]
        )
        oeng.setdefault(key, {})[r["n"]] = float(r["decode_mean"])
        gb[key] = r["gb_per_token"]
        ts.setdefault(key, {})[r["n"]] = r["tok_step"]
    for k in oeng:
        fmt = t["annot"] if gb[k] else t["annot_nogb"]
        oann[k] = fmt.format(
            gb=gb[k], t4=ts[k].get("4096", "-"), t16=ts[k].get("16384", "-")
        )
    competitor_chart(
        oeng,
        oann,
        "tokenspeed, decode",
        t["comp_old_x"],
        "fig_competitors_oldset",
        lang,
    )


# ------------------------------------------------------------------ TTFT per build, both sets
def ttft(lang):
    t = T[lang]
    old = {
        r[0]: (float(r[4]), float(r[5]))
        for r in md_table(DATA / "headline.md", "| build | requests per length")
    }
    div = {}
    for r in md_table(DATA / "headline.md", "| build | card |"):
        div[r[0]] = (float(r[7]), float(r[8]))
    strata_old = {
        r["n"]: float(r["ttft_median"])
        for r in OLD
        if r["engine"] == "Strata-rdna3 (community fork)" and r["quant"] == "UD-IQ4_XS"
    }
    strata_div = next(r for r in DIV if r["quant"] == "UD-IQ4_XS")
    builds = [b for b in old if not b.startswith(("w56", "w57"))]
    h = 0.38
    fig, axes = plt.subplots(1, 2, figsize=(9.8, 3.1), sharey=True)
    for col, (ax, n) in enumerate(zip(axes, ("4096", "16384"))):
        names = [t["builds"][b] for b in builds] + [t["strata_ref"]]
        for i, b in enumerate(builds):
            for j, src in enumerate((old, div)):
                if b not in src:
                    continue
                v = src[b][col]
                y = i + (j - 0.5) * h
                ax.barh(
                    y, v, height=h, color=SERIES[j], edgecolor="white", linewidth=1.5
                )
                ax.text(v * 1.02, y, f"{v:.2f}", va="center", fontsize=7.5)
        for j, v in enumerate((strata_old[n], float(strata_div[f"ttft_{n}"]))):
            y = len(builds) + (j - 0.5) * h
            ax.barh(
                y,
                v,
                height=h,
                color="white",
                edgecolor=SERIES[j],
                hatch="////",
                linewidth=1,
            )
            ax.text(v * 1.02, y, f"{v:.2f}", va="center", fontsize=7.5)
        ax.set_yticks(range(len(names)), names)
        ax.set_title(t["4K"] if n == "4096" else t["16K"], fontsize=9.5, loc="left")
        ax.set_xlabel(t["ttft_x"], color=INK2)
        ax.xaxis.grid(True, color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)
        ax.tick_params(axis="y", length=0)
    axes[0].invert_yaxis()
    handles = [
        plt.Rectangle((0, 0), 1, 1, color=SERIES[0]),
        plt.Rectangle((0, 0), 1, 1, color=SERIES[1]),
    ]
    fig.legend(
        handles,
        [t["old_set"], t["div_set"]],
        loc="lower center",
        ncol=2,
        frameon=False,
        fontsize=8.5,
        bbox_to_anchor=(0.5, -0.12),
    )
    save(fig, "fig_ttft", lang)


for lang in ("en", "zh"):
    step_breakdown(lang)
    decode_step(lang)
    step_progress(lang)
    prefill_breakdown(lang)
    competitors(lang)
    ttft(lang)
