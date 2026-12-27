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

# EXPERIMENT: W4 (Q4_1: uint4 q, fp16 d/m per 32) x BF16 activations decode GEMV for gfx1100 using dual-issue
# v_dual_dot2acc_f32_bf16 (VOPD). Lane = weight row (two rows A/B per lane, 64 rows per wave); activations are
# wave-uniform and live in SGPRs (s_load straight from X), so both VOPD halves share one SGPR (the only way the
# dual issue is full rate). Weights dequantize to bf16(128 + q) with one and_or per pair; per group
#   x . w = d * sum(x * (128 + q)) + (m - 128 d) * sum(x).
# Repacked weights: [NB, G, 2(A/B), 32 lanes, 4 dwords], dword i nibble e (bits 4e..4e+3 / 16+4e..) = q[2(4i+e)] /
# q[2(4i+e)+1] so dequantized dword p pairs with activation dword p (x[2p], x[2p+1]).
import os

import torch
import triton
from tokenspeed_kernel_amd._triton import gl, gluon

# Fixed scratch registers used inside the asm block (bank rules: wA[p]/wB[p] differ in bank, accA even, accB odd).
WA, WB, ACC = (
    int(os.environ.get("W4V_WA", "100")),
    int(os.environ.get("W4V_WA", "100")) + 17,
    int(os.environ.get("W4V_WA", "100")) + 34,
)
XT = ACC + 16


def _group_asm(xs_bytes, mode=0, ntok=8):
    # mode bits (ablation): 1 no VOPD, 2 no s_load/waits, 4 no dequant; 8 = tokens 0-3 only (token-count path)
    o = []
    NTK = min(4, ntok) if mode & 8 else ntok
    N1 = min(4, NTK)
    o.append("s_mov_b32 s38, 0x000f000f")
    for t in range(N1):
        if not mode & 2:
            o.append(
                f"s_load_b512 s[{40 + 16 * t}:{55 + 16 * t}], $32, {t * xs_bytes:#x}"
            )
    for r, (wbase, qop) in enumerate(((WA, 34), (WB, 38))):
        for i in range(4):
            for e in range(4):
                p = 4 * i + e
                if mode & 4:
                    continue
                if e == 0:
                    o.append(f"v_and_or_b32 v{wbase + p}, ${qop + i}, s38, 0x43004300")
                else:
                    o.append(f"v_lshrrev_b32 v{wbase + p}, {4 * e}, ${qop + i}")
                    o.append(
                        f"v_and_or_b32 v{wbase + p}, v{wbase + p}, s38, 0x43004300"
                    )
    for t in range(8):
        o.append(
            f"v_dual_mov_b32 v{ACC + 2 * t}, 0 :: v_dual_mov_b32 v{ACC + 2 * t + 1}, 0"
        )
    o.append("s_waitcnt lgkmcnt(0)")

    def toks(ts):
        # 4 independent accumulator chains interleaved per weight pair.
        if mode & 1:
            return
        for p in range(16):
            for j, t in enumerate(ts):
                sg = 40 + 16 * j + p
                o.append(
                    f"v_dual_dot2acc_f32_bf16 v{ACC + 2 * t}, s{sg}, v{WA + p} :: "
                    f"v_dual_dot2acc_f32_bf16 v{ACC + 2 * t + 1}, s{sg}, v{WB + p}"
                )

    toks(tuple(range(N1)))
    if not mode & 2 and NTK > 4:
        for t in range(NTK - 4):
            o.append(
                f"s_load_b512 s[{40 + 16 * t}:{55 + 16 * t}], $32, {(4 + t) * xs_bytes:#x}"
            )
    for t in range(N1):
        o.append(f"v_fmac_f32 ${t}, $42, v{ACC + 2 * t}")
        o.append(f"v_fmac_f32 ${8 + t}, $44, v{ACC + 2 * t + 1}")
    if NTK > 4:
        o.append("s_waitcnt lgkmcnt(0)")
        toks(tuple(range(4, NTK)))
    for t in range(4, NTK):
        o.append(f"v_fmac_f32 ${t}, $42, v{ACC + 2 * t}")
        o.append(f"v_fmac_f32 ${8 + t}, $44, v{ACC + 2 * t + 1}")
    # tot[r][t] ($r*8+t) += d_r * acc + mo_r * xs_t (xs_t = lane g of $46+t).
    # $46: per-lane partial activation sums (lane l: token l%8, quarter l//8 of the group) -> 4-lane sum -> SGPRs.
    o.append(f"v_add_f32_dpp v{XT}, $46, $46 row_ror:8 row_mask:0xf bank_mask:0xf")
    o.append("s_mov_b32 s36, 0x76543210")
    o.append("s_mov_b32 s37, 0xfedcba98")
    o.append("s_nop 1")
    o.append(f"v_permlanex16_b32 v{XT + 1}, v{XT}, s36, s37")
    o.append("s_nop 1")
    o.append(f"v_add_f32 v{XT}, v{XT}, v{XT + 1}")
    o.append("s_nop 1")
    for t in range(NTK):
        o.append(f"v_readlane_b32 s{40 + t}, v{XT}, {t}")
    o.append("s_nop 1")
    for t in range(NTK):
        o.append(f"v_fmac_f32 ${t}, s{40 + t}, $43")
        o.append(f"v_fmac_f32 ${8 + t}, s{40 + t}, $45")
    return "\n".join(o)


def _constraints():
    c = ["=v"] * 16 + [str(i) for i in range(16)] + ["s", "s"] + ["v"] * 13
    clob = [
        f"~{{v{r}}}"
        for r in list(range(WA, WA + 16))
        + list(range(WB, WB + 16))
        + list(range(ACC, ACC + 18))
    ]
    clob += [f"~{{s{r}}}" for r in range(36, 104)]
    return ",".join(c + clob)


@gluon.jit
def _uniform(x):
    return gl.inline_asm_elementwise(
        "v_readfirstlane_b32 $0, $1", "=s,v", [x], dtype=gl.int32, is_pure=True, pack=1
    )


@gluon.jit
def _sum32(X, xrow, base, k0, XM: gl.constexpr, XL: gl.constexpr):
    # sum over 32 bf16 activations of row xrow at k0 (+ per-lane base group offset); XL: [lanes, 32].
    c = gl.arange(0, 32, gl.SliceLayout(0, XL))
    v = gl.load(X + xrow * XM + (base * 32)[:, None] + k0 + c[None, :]).to(gl.float32)
    return gl.sum(v, 1)


@gluon.jit
def _split4(q, NT: gl.constexpr, L1: gl.constexpr):
    # [NT, 4] -> 4 x [NT] (reshape [4] -> [2, 2] then split(last) gives words {0, 2} / {1, 3}).
    q02, q13 = gl.split(gl.reshape(q, [NT, 2, 2]))
    q0, q2 = gl.split(q02)
    q1, q3 = gl.split(q13)
    return (
        gl.convert_layout(q0, L1),
        gl.convert_layout(q1, L1),
        gl.convert_layout(q2, L1),
        gl.convert_layout(q3, L1),
    )


@gluon.jit
def _dm(sw):
    d = sw.to(gl.int16).to(gl.float16, bitcast=True).to(gl.float32)
    m = (sw >> 16).to(gl.int16).to(gl.float16, bitcast=True).to(gl.float32) - 128.0 * d
    return d, m


@gluon.jit
def w4v_kernel(
    X,
    Q,
    S,
    Out,
    N,
    K: gl.constexpr,
    XM: gl.constexpr,
    SPLIT: gl.constexpr,
    GW: gl.constexpr,
    ASM: gl.constexpr,
    CONS: gl.constexpr,
    NOPRO: gl.constexpr = False,
    DEPTH: gl.constexpr = 2,
    LAYOUT: gl.constexpr = 0,
    KC: gl.constexpr = 1,
    P=None,
    CNT=None,
    TM=None,
    ASMH: gl.constexpr = "",
    HAS_TM: gl.constexpr = False,
    MT: gl.constexpr = 8,
    CONV: gl.constexpr = False,
    CW=None,
    CB=None,
    HAS_CB: gl.constexpr = False,
    RING=None,
    rs0=0,
    rs1=0,
    CS=None,
    cs0=0,
    cs1=0,
    cs2=0,
    QSL=None,
    RD=None,
    LV=None,
    SLT=None,
    HD=None,
    pages=0,
    nslots=0,
    CONVC: gl.constexpr = 0,
    RR: gl.constexpr = 11,
    SILU: gl.constexpr = True,
    SWIGLU: gl.constexpr = False,
    GATED_NORM: gl.constexpr = False,
    XR=None,
    xrs=0,
    GT=None,
    gts=0,
    NW=None,
    eps=0.0,
    NHD: gl.constexpr = 128,
    NROWS: gl.constexpr = 0,
    RPC: gl.constexpr = 0,
    BAR=None,
    BAR_P2: gl.constexpr = 1,
    CONV_EPI: gl.constexpr = 0,
):
    # Grid (NB row blocks of 64, KC K chunks); each CTA: SPLIT waves over its K chunk. KC > 1: fp32 partials in P,
    # the last-arriving CTA of a row block (counter CNT[blk], self-resetting) sums them.
    G: gl.constexpr = K // 32
    NT: gl.constexpr = 32 * SPLIT
    L1: gl.constexpr = gl.BlockedLayout([1], [32], [SPLIT], [0])
    L2: gl.constexpr = gl.BlockedLayout([1, 1], [1, 32], [1, SPLIT], [1, 0])
    L4: gl.constexpr = gl.BlockedLayout([1, 4], [32, 1], [SPLIT, 1], [1, 0])
    XL: gl.constexpr = gl.BlockedLayout([1, 32], [32, 1], [SPLIT, 1], [1, 0])
    SH3: gl.constexpr = gl.SwizzledSharedLayout(
        1, 1, 1, [1, 0]
    )  # multibuffer: rank = shape rank - 1
    blk = gl.program_id(0)
    lane = gl.arange(0, NT, L1)
    l = lane % 32
    kc = gl.program_id(1)
    wid = _uniform(lane // 32) + kc * SPLIT
    g0 = wid * GW
    if HAS_TM:
        tt = gl.load(TM)
        for i in gl.static_range(1, 8):
            tt += gl.load(TM + i)
        if tt <= 4:
            _main(
                X,
                Q,
                S,
                Out,
                N,
                K,
                XM,
                SPLIT,
                GW,
                ASMH,
                CONS,
                LAYOUT,
                KC,
                P,
                CNT,
                blk,
                l,
                kc,
                wid,
                g0,
                NT,
                L1,
                L2,
                L4,
                SH3,
                MT,
                CONV,
                CW,
                CB,
                HAS_CB,
                RING,
                rs0,
                rs1,
                CS,
                cs0,
                cs1,
                cs2,
                QSL,
                RD,
                LV,
                SLT,
                HD,
                pages,
                nslots,
                CONVC,
                RR,
                SILU,
                SWIGLU,
                GATED_NORM,
                XR,
                xrs,
                GT,
                gts,
                NW,
                eps,
                NHD,
                NROWS,
                RPC,
                BAR,
                BAR_P2,
                CONV_EPI,
            )
        else:
            _main(
                X,
                Q,
                S,
                Out,
                N,
                K,
                XM,
                SPLIT,
                GW,
                ASM,
                CONS,
                LAYOUT,
                KC,
                P,
                CNT,
                blk,
                l,
                kc,
                wid,
                g0,
                NT,
                L1,
                L2,
                L4,
                SH3,
                MT,
                CONV,
                CW,
                CB,
                HAS_CB,
                RING,
                rs0,
                rs1,
                CS,
                cs0,
                cs1,
                cs2,
                QSL,
                RD,
                LV,
                SLT,
                HD,
                pages,
                nslots,
                CONVC,
                RR,
                SILU,
                SWIGLU,
                GATED_NORM,
                XR,
                xrs,
                GT,
                gts,
                NW,
                eps,
                NHD,
                NROWS,
                RPC,
                BAR,
                BAR_P2,
                CONV_EPI,
            )
    else:
        _main(
            X,
            Q,
            S,
            Out,
            N,
            K,
            XM,
            SPLIT,
            GW,
            ASM,
            CONS,
            LAYOUT,
            KC,
            P,
            CNT,
            blk,
            l,
            kc,
            wid,
            g0,
            NT,
            L1,
            L2,
            L4,
            SH3,
            MT,
            CONV,
            CW,
            CB,
            HAS_CB,
            RING,
            rs0,
            rs1,
            CS,
            cs0,
            cs1,
            cs2,
            QSL,
            RD,
            LV,
            SLT,
            HD,
            pages,
            nslots,
            CONVC,
            RR,
            SILU,
            SWIGLU,
            GATED_NORM,
            XR,
            xrs,
            GT,
            gts,
            NW,
            eps,
            NHD,
            NROWS,
            RPC,
            BAR,
            BAR_P2,
            CONV_EPI,
        )


@gluon.jit
def _main(
    X,
    Q,
    S,
    Out,
    N,
    K: gl.constexpr,
    XM: gl.constexpr,
    SPLIT: gl.constexpr,
    GW: gl.constexpr,
    ASM: gl.constexpr,
    CONS: gl.constexpr,
    LAYOUT: gl.constexpr,
    KC: gl.constexpr,
    P,
    CNT,
    blk,
    l,
    kc,
    wid,
    g0,
    NT: gl.constexpr,
    L1: gl.constexpr,
    L2: gl.constexpr,
    L4: gl.constexpr,
    SH3: gl.constexpr,
    MT: gl.constexpr,
    CONV: gl.constexpr = False,
    CW=None,
    CB=None,
    HAS_CB: gl.constexpr = False,
    RING=None,
    rs0=0,
    rs1=0,
    CS=None,
    cs0=0,
    cs1=0,
    cs2=0,
    QSL=None,
    RD=None,
    LV=None,
    SLT=None,
    HD=None,
    pages=0,
    nslots=0,
    CONVC: gl.constexpr = 0,
    RR: gl.constexpr = 11,
    SILU: gl.constexpr = True,
    SWIGLU: gl.constexpr = False,
    GATED_NORM: gl.constexpr = False,
    XR=None,
    xrs=0,
    GT=None,
    gts=0,
    NW=None,
    eps=0.0,
    NHD: gl.constexpr = 128,
    NROWS: gl.constexpr = 0,
    RPC: gl.constexpr = 0,
    BAR=None,
    BAR_P2: gl.constexpr = 1,
    CONV_EPI: gl.constexpr = 0,
):
    G: gl.constexpr = K // 32
    WT: gl.constexpr = SPLIT * KC
    # First weight tiles issued before the activation-sum prologue.
    v4 = gl.arange(0, 4, gl.SliceLayout(0, L4))
    l4 = gl.convert_layout(l, gl.SliceLayout(1, L4))
    g04 = gl.convert_layout(g0, gl.SliceLayout(1, L4))
    if LAYOUT == 1:
        # step-major: [GW, SPLIT, NB, 2, 32, 4] -> at each step all waves read one contiguous region.
        nb = gl.num_programs(0)
        qbase = Q + blk.to(gl.int64) * 256
        sbase = S + blk.to(gl.int64) * 64
        QST = WT * nb * 256
        SST = WT * nb * 64
    else:
        nb = gl.num_programs(0)
        qbase = Q + blk.to(gl.int64) * (G * 2 * 32 * 4)
        sbase = S + blk.to(gl.int64) * (G * 2 * 32)
        QST = 256
        SST = 64
    z = gl.zeros([NT], gl.float32, L1)
    tA0 = z
    tA1 = z
    tA2 = z
    tA3 = z
    tA4 = z
    tA5 = z
    tA6 = z
    tA7 = z
    tB0 = z
    tB1 = z
    tB2 = z
    tB3 = z
    tB4 = z
    tB5 = z
    tB6 = z
    tB7 = z
    if LAYOUT == 1:
        qoff = (
            g04[:, None] * 0
            + gl.convert_layout(wid, gl.SliceLayout(1, L4))[:, None] * (nb * 256)
            + l4[:, None] * 4
            + v4[None, :]
        )
        soff = wid * (nb * 64) + l
    else:
        qoff = (g04[:, None] * 2 * 32 + l4[:, None]) * 4 + v4[None, :]
        soff = g0 * 2 * 32 + l
    if GATED_NORM:
        # TSW7_GDN_CHAIN: X is written here as rmsnorm_gated_sigmoid(XR, GT, NW) (see _gated_norm_load). The barrier
        # counter is read first and this CTA's norm rows next, both ahead of the weight tiles, so their waits do
        # not cover the weight loads.
        bar0 = gl.load(BAR, volatile=True, cache_modifier=".cv")
        nx, ng, nwn, nc3, nt3, nm3 = _gated_norm_load(
            XR, xrs, GT, gts, NW, SPLIT, NHD, RPC, NROWS, K
        )
    qa = gl.load(qbase + qoff)
    qb = gl.load(qbase + qoff + 128)
    sa = gl.load(sbase + soff)
    sb = gl.load(sbase + soff + 32)
    g1 = gl.minimum(1, GW - 1)
    qa1 = gl.load(qbase + qoff + g1 * QST)
    qb1 = gl.load(qbase + qoff + g1 * QST + 128)
    sa1 = gl.load(sbase + soff + g1 * SST)
    sb1 = gl.load(sbase + soff + g1 * SST + 32)
    if CONV and CONV_EPI == 1:
        # TSW7_CONV_EPI1: the conv's metadata, taps and history rows are loaded here, behind the first weight tiles,
        # so their (dependent) latency hides under the K loop instead of following it.
        cpre = _conv_prefetch(
            blk,
            CONVC,
            SPLIT,
            CW,
            CB,
            HAS_CB,
            RING,
            rs0,
            rs1,
            CS,
            cs0,
            cs1,
            cs2,
            QSL,
            RD,
            LV,
            SLT,
            HD,
            pages,
            nslots,
            RR,
        )
    if GATED_NORM:
        _gated_norm_store(nx, ng, nwn, nc3, nt3, nm3, X, XM, eps, NHD)
        # Every CTA's rows are in X once the grid barrier passes; g0 (all activation addresses) is ordered after it.
        g0 = _grid_barrier(BAR, BAR_P2, g0, wid % SPLIT, bar0)
    # Per group: lane l loads 8 activations (token l%8, k quarter l//8) and sums them (reduced in the asm).
    XL8: gl.constexpr = gl.BlockedLayout([1, 8], [32, 1], [SPLIT, 1], [1, 0])
    l8 = gl.convert_layout(l, gl.SliceLayout(1, XL8))
    g08 = gl.convert_layout(g0, gl.SliceLayout(1, XL8))
    c8 = gl.arange(0, 8, gl.SliceLayout(0, XL8))
    xoff = (l8 % 8)[:, None] * XM + (g08 * 32 + (l8 // 8) * 8)[:, None] + c8[None, :]
    xmask = (l8 % 8)[:, None] < MT
    xv = gl.load(X + xoff, mask=xmask, other=0.0)
    xv1 = gl.load(X + xoff + gl.minimum(1, GW - 1) * 32, mask=xmask, other=0.0)
    # Unrolled by 2 with two static buffers (no loop-carried register rotation -> no vmcnt(0) on pending loads).
    for g in range(0, GW, 2):
        (
            tA0,
            tA1,
            tA2,
            tA3,
            tA4,
            tA5,
            tA6,
            tA7,
            tB0,
            tB1,
            tB2,
            tB3,
            tB4,
            tB5,
            tB6,
            tB7,
        ) = _group(
            ASM,
            CONS,
            X,
            g0,
            g,
            l,
            qa,
            qb,
            sa,
            sb,
            xv,
            NT,
            L1,
            tA0,
            tA1,
            tA2,
            tA3,
            tA4,
            tA5,
            tA6,
            tA7,
            tB0,
            tB1,
            tB2,
            tB3,
            tB4,
            tB5,
            tB6,
            tB7,
        )
        gn = gl.minimum(g + 2, GW - 1)
        xv = gl.load(X + xoff + gn * 32, mask=xmask, other=0.0)
        qa = gl.load(qbase + qoff + gn * QST)
        qb = gl.load(qbase + qoff + gn * QST + 128)
        sa = gl.load(sbase + soff + gn * SST)
        sb = gl.load(sbase + soff + gn * SST + 32)
        (
            tA0,
            tA1,
            tA2,
            tA3,
            tA4,
            tA5,
            tA6,
            tA7,
            tB0,
            tB1,
            tB2,
            tB3,
            tB4,
            tB5,
            tB6,
            tB7,
        ) = _group(
            ASM,
            CONS,
            X,
            g0,
            g + 1,
            l,
            qa1,
            qb1,
            sa1,
            sb1,
            xv1,
            NT,
            L1,
            tA0,
            tA1,
            tA2,
            tA3,
            tA4,
            tA5,
            tA6,
            tA7,
            tB0,
            tB1,
            tB2,
            tB3,
            tB4,
            tB5,
            tB6,
            tB7,
        )
        gn1 = gl.minimum(g + 3, GW - 1)
        xv1 = gl.load(X + xoff + gn1 * 32, mask=xmask, other=0.0)
        qa1 = gl.load(qbase + qoff + gn1 * QST)
        qb1 = gl.load(qbase + qoff + gn1 * QST + 128)
        sa1 = gl.load(sbase + soff + gn1 * SST)
        sb1 = gl.load(sbase + soff + gn1 * SST + 32)
    # K-split reduction across the SPLIT waves via LDS (one barrier), rows blk*64 + {0,32} + l.
    red = gl.allocate_shared_memory(gl.float32, [16, 1, NT], SH3)
    red.index(0).store(_row(tA0, L2))
    red.index(1).store(_row(tA1, L2))
    red.index(2).store(_row(tA2, L2))
    red.index(3).store(_row(tA3, L2))
    red.index(4).store(_row(tA4, L2))
    red.index(5).store(_row(tA5, L2))
    red.index(6).store(_row(tA6, L2))
    red.index(7).store(_row(tA7, L2))
    red.index(8).store(_row(tB0, L2))
    red.index(9).store(_row(tB1, L2))
    red.index(10).store(_row(tB2, L2))
    red.index(11).store(_row(tB3, L2))
    red.index(12).store(_row(tB4, L2))
    red.index(13).store(_row(tB5, L2))
    red.index(14).store(_row(tB6, L2))
    red.index(15).store(_row(tB7, L2))
    gl.barrier()
    RS: gl.constexpr = gl.BlockedLayout([SPLIT, 1], [1, 32], [1, SPLIT], [1, 0])
    ln = gl.arange(0, 32, gl.SliceLayout(0, RS))
    rowA = blk * 64 + ln
    if SWIGLU:
        # TSW7_W4V_SWIGLU: the gate/up rows were interleaved per 64-row block at load (rows 0-31 = gate of columns
        # blk*32 + l, rows 32-63 = up of the same columns), so lane l holds both halves of one SwiGLU column. Rounded
        # to BF16 first, as the separate gate_up output is, then silu(gate) * up as silu_and_mul computes it.
        col = blk * 32 + ln
        for t in gl.static_range(8):
            ga = gl.sum(
                gl.convert_layout(gl.reshape(red.index(t).load(L2), [SPLIT, 32]), RS), 0
            )
            ub = gl.sum(
                gl.convert_layout(
                    gl.reshape(red.index(t + 8).load(L2), [SPLIT, 32]), RS
                ),
                0,
            )
            ga = ga.to(gl.bfloat16).to(gl.float32)
            ub = ub.to(gl.bfloat16).to(gl.float32)
            act = ga * (1.0 / (1.0 + gl.exp(-ga))) * ub
            gl.store(
                Out + t * (N // 2) + col,
                act.to(gl.bfloat16),
                mask=(col < N // 2) & (t < MT),
            )
    if CONV and CONV_EPI == 0:
        # The conv epilogue below rewrites some of these Out elements from the same (replicated) threads, so this
        # store keeps the per-accumulator layout to stay ordered before it.
        for i in gl.static_range(16):
            v = gl.convert_layout(gl.reshape(red.index(i).load(L2), [SPLIT, 32]), RS)
            row = rowA + (i // 8) * 32
            if KC == 1:
                gl.store(
                    Out + (i % 8) * N + row,
                    gl.sum(v, 0).to(gl.bfloat16),
                    mask=(row < N) & (i % 8 < MT),
                )
            else:
                gl.store(P + ((blk * KC + kc) * 16 + i) * 32 + ln, gl.sum(v, 0))
    elif CONV:
        # TSW7_CONV_EPI1: the conv row blocks (blk * 64 < CONVC) store no raw projection, since _conv_window
        # overwrites every one of their Out elements (rows t < MT, all 64 channels; CONVC % 64 == 0); the other row
        # blocks take the single-pass store.
        gl.static_assert(KC == 1)
        if blk * 64 >= CONVC:
            _store16(red, blk, kc, Out, P, N, SPLIT, KC, MT)
    elif not SWIGLU:
        _store16(red, blk, kc, Out, P, N, SPLIT, KC, MT)
    if CONV and CONV_EPI == 1:
        if blk * 64 < CONVC:
            _conv_window(red, Out, N, SPLIT, RING, rs1, cpre, RR, SILU, MT)
    elif CONV:
        if blk * 64 < CONVC:
            _conv_epi(
                red,
                blk,
                ln,
                Out,
                N,
                SPLIT,
                L2,
                RS,
                CW,
                CB,
                HAS_CB,
                RING,
                rs0,
                rs1,
                CS,
                cs0,
                cs1,
                cs2,
                QSL,
                RD,
                LV,
                SLT,
                HD,
                pages,
                nslots,
                RR,
                SILU,
                MT,
            )
    if KC > 1:
        gl.barrier()
        old = gl.atomic_add(CNT + blk, 1, sem="acq_rel", scope="gpu")
        if old == KC - 1:
            for i in gl.static_range(16):
                row = rowA + (i // 8) * 32
                acc = gl.load(P + ((blk * KC) * 16 + i) * 32 + ln, cache_modifier=".cg")
                for cc in gl.static_range(1, KC):
                    acc += gl.load(
                        P + ((blk * KC + cc) * 16 + i) * 32 + ln, cache_modifier=".cg"
                    )
                gl.store(
                    Out + (i % 8) * N + row,
                    acc.to(gl.bfloat16),
                    mask=(row < N) & (i % 8 < MT),
                )
            gl.atomic_xchg(CNT + blk, 0, sem="relaxed", scope="gpu")


@gluon.jit
def _gated_norm_load(
    XR,
    xrs,
    GT,
    gts,
    NW,
    SPLIT: gl.constexpr,
    HD: gl.constexpr,
    RPC: gl.constexpr,
    NROWS: gl.constexpr,
    K: gl.constexpr,
):
    # TSW7_GDN_CHAIN: this CTA's RPC (<= 2 * SPLIT) of the NROWS = M * heads (token, head) rows, numbered
    # token * heads + head as _rmsnorm_gated_rows_kernel numbers them; two rows per wave, each row on 16 lanes x 8
    # values, that kernel's lane layout (HD = 128), so the sums of squares and every output bit match it.
    gl.static_assert(RPC <= 2 * SPLIT)
    NH: gl.constexpr = K // HD
    LN: gl.constexpr = gl.BlockedLayout([1, 1, 8], [1, 2, 16], [SPLIT, 1, 1], [2, 1, 0])
    LW: gl.constexpr = gl.SliceLayout(1, gl.SliceLayout(2, LN))
    LJ: gl.constexpr = gl.SliceLayout(0, gl.SliceLayout(2, LN))
    LD: gl.constexpr = gl.SliceLayout(0, gl.SliceLayout(1, LN))
    pid = gl.program_id(0) * gl.num_programs(1) + gl.program_id(1)
    w3 = gl.arange(0, SPLIT, LW)
    j3 = gl.arange(0, 2, LJ)
    d3 = gl.arange(0, HD, LD)
    lr = w3[:, None] * 2 + j3[None, :]
    row = pid * RPC + lr
    m2 = (lr < RPC) & (row < NROWS)
    m3 = m2[:, :, None] & (d3 >= 0)[None, None, :]
    c3 = ((row % NH) * HD)[:, :, None] + d3[None, None, :]
    t3 = (row // NH)[:, :, None]
    wn = gl.load(NW + d3)
    g = gl.load(GT + t3 * gts + c3, mask=m3, other=0.0)
    x = gl.load(XR + t3 * xrs + c3, mask=m3, other=0.0)
    return x, g, wn, c3, t3, m3


@gluon.jit
def _gated_norm_store(x, g, wn, c3, t3, m3, X, XM: gl.constexpr, eps, HD: gl.constexpr):
    # y = x * rsqrt(mean(x^2) + eps) * w * sigmoid(gate), in _rmsnorm_gated_rows_kernel's operation order. The inputs
    # pass through an opaque move so the compiler cannot hoist their conversions (and the load wait they need) above
    # the weight tiles issued in between.
    x = _opaque(x).to(gl.float32)
    g = _opaque(g).to(gl.float32)
    wn = _opaque(wn).to(gl.float32)
    var = gl.sum(x * x, 2) / HD
    rsig = gl.rsqrt(var + eps)
    y = x * rsig[:, :, None] * wn[None, None, :] * (1 / (1 + gl.exp(-g)))
    gl.store(X + t3 * XM + c3, y.to(X.dtype.element_ty), mask=m3)


@gluon.jit
def _opaque(v):
    return gl.inline_asm_elementwise(
        "v_mov_b32 $0, $1", "=v,v", [v], dtype=v.dtype, is_pure=False, pack=2
    )


@gluon.jit
def _grid_barrier(BAR, P2: gl.constexpr, v, wave, bar0):
    # TSW7_GDN_CHAIN grid barrier over all CTAs (the launch keeps them co-resident: gated_norm_supported). BAR is a
    # monotonic int32 counter used by launches with this P2 only; a launch adds P2 (a power of two >= the CTA count):
    # 1 per CTA plus P2 - P from CTA 0. Every value this launch can see lies in [base, base + P2), base = the counter
    # read at entry rounded down to P2, so the target is base + P2 (int32 wrap-safe: P2 divides 2^32).
    # 1) each wave waits for its own stores, s_barrier (not gl.barrier: its release fence also waits for the in-flight
    #    weight loads); 2) wave 0 arrives with a no-return atomic and spins on K$-bypassing scalar loads, s_barrier
    #    releases the other waves; 3) every wave drops GL0/GL1/K$ (the GEMV reads X through the scalar cache).
    pid = gl.program_id(0) * gl.num_programs(1) + gl.program_id(1)
    v = _store_wait_barrier(v)
    add = gl.where(pid == 0, P2 - gl.num_programs(0) * gl.num_programs(1) + 1, 1)
    c = _arrive_poll(BAR, wave, bar0, add + wave * 0, -P2, P2)
    return _acquire(v + c)


@gluon.jit
def _store_wait_barrier(v):
    return gl.inline_asm_elementwise(
        "s_waitcnt_vscnt null, 0x0\n\ts_barrier\n\ts_mov_b32 $0, $1",
        "=s,s",
        [v],
        dtype=gl.int32,
        is_pure=False,
        pack=1,
    )


@gluon.jit
def _arrive_poll(BAR, wave, bar0, add, negp2, p2):
    # $1 = target, $2 = saved exec, $3/$4 = atomic data/offset; returns 0 in an SGPR.
    c, t, e, va, vo = gl.inline_asm_elementwise(
        "v_readfirstlane_b32 $1, $7\n"
        "\ts_and_b32 $1, $1, $9\n"
        "\ts_add_u32 $1, $1, $10\n"
        "\ts_mov_b32 $0, 0\n"
        "\ts_cmp_lg_u32 $6, 0\n"
        "\ts_cbranch_scc1 .Lgnb_done${:uid}\n"
        "\tv_mov_b32 $4, 0\n"
        "\tv_mov_b32 $3, $8\n"
        "\ts_mov_b32 $2, exec_lo\n"
        "\ts_mov_b32 exec_lo, 1\n"
        "\tglobal_atomic_add_u32 $4, $3, $5\n"
        "\ts_mov_b32 exec_lo, $2\n"
        ".Lgnb_poll${:uid}:\n"
        "\ts_load_b32 $0, $5, 0x0 glc dlc\n"
        "\ts_waitcnt lgkmcnt(0)\n"
        "\ts_sub_i32 $0, $0, $1\n"
        "\ts_cmp_lt_i32 $0, 0\n"
        "\ts_cbranch_scc0 .Lgnb_done${:uid}\n"
        "\ts_sleep 1\n"
        "\ts_branch .Lgnb_poll${:uid}\n"
        ".Lgnb_done${:uid}:\n"
        "\ts_barrier\n"
        "\ts_mov_b32 $0, 0",
        "=&s,=&s,=&s,=&v,=&v,s,s,v,s,s,s,~{scc}",
        [BAR + wave * 0, wave, bar0, add, negp2, p2],
        dtype=(gl.int32, gl.int32, gl.int32, gl.int32, gl.int32),
        is_pure=False,
        pack=1,
    )
    return c


@gluon.jit
def _acquire(v):
    return gl.inline_asm_elementwise(
        "buffer_gl0_inv\n\tbuffer_gl1_inv\n\ts_dcache_inv\n\ts_waitcnt lgkmcnt(0)\n\ts_mov_b32 $0, $1",
        "=s,s",
        [v],
        dtype=gl.int32,
        is_pure=False,
        pack=1,
    )


@gluon.jit
def _xraw(
    red, IDX: gl.constexpr, SPLIT: gl.constexpr, L2: gl.constexpr, RS: gl.constexpr
):
    return (
        gl.sum(
            gl.convert_layout(gl.reshape(red.index(IDX).load(L2), [SPLIT, 32]), RS), 0
        )
        .to(gl.bfloat16)
        .to(gl.float32)
    )


@gluon.jit
def _store16(
    red, blk, kc, Out, P, N, SPLIT: gl.constexpr, KC: gl.constexpr, MT: gl.constexpr
):
    # All 16 accumulators in one pass over red viewed as [accumulator, wave, lane]: each thread sums one
    # accumulator of one lane over the SPLIT waves in-thread (the same per-thread reduction as the per-accumulator
    # layout conversion, so bitwise equal to it) without 16 rounds of LDS layout conversion and barriers.
    R3: gl.constexpr = gl.BlockedLayout(
        [1, SPLIT, 1], [1, 1, 32], [SPLIT, 1, 1], [2, 1, 0]
    )
    red3 = red.reinterpret(
        shape=[16, SPLIT, 32], layout=gl.SwizzledSharedLayout(1, 1, 1, [2, 1, 0])
    )
    acc16 = gl.sum(red3.load(R3), 1)
    i16 = gl.arange(0, 16, gl.SliceLayout(1, gl.SliceLayout(1, R3)))[:, None]
    l16 = gl.arange(0, 32, gl.SliceLayout(0, gl.SliceLayout(1, R3)))[None, :]
    row16 = blk * 64 + (i16 // 8) * 32 + l16
    if KC == 1:
        gl.store(
            Out + (i16 % 8) * N + row16,
            acc16.to(gl.bfloat16),
            mask=(row16 < N) & (i16 % 8 < MT),
        )
    else:
        gl.store(P + ((blk * KC + kc) * 16 + i16) * 32 + l16, acc16)


@gluon.jit
def _conv_layout(SPLIT: gl.constexpr):
    # [hh, t, lane] over the CTA's 64 conv channels (c = blk * 64 + hh * 32 + lane) and 8 window rows: 4 adjacent
    # channels per thread (8-byte bf16 stores), 4 rows per wave, waves over (hh, row halves).
    return gl.BlockedLayout([1, 1, 4], [1, 4, 8], [2, SPLIT // 2, 1], [2, 1, 0])


@gluon.jit
def _conv_prefetch(
    blk,
    CONVC: gl.constexpr,
    SPLIT: gl.constexpr,
    CW,
    CB,
    HAS_CB: gl.constexpr,
    RING,
    rs0,
    rs1,
    CS,
    cs0,
    cs1,
    cs2,
    QSL,
    RD,
    LV,
    SLT,
    HD,
    pages,
    nslots,
    RR: gl.constexpr,
):
    # _conv_epi's loads in _conv_layout, masked off for the row blocks past CONVC (no conv there): taps / bias as
    # [2, 8, 32] (same value on every row) and the 3 history rows as rows 1..3 of a [2, 4, 32] tensor (row 0 unused,
    # zero): conv_state taps when the ring is seeded (head 0), else the ring rows before the window.
    LC: gl.constexpr = _conv_layout(SPLIT)
    on = blk * 64 < CONVC
    begin = gl.load(QSL).to(gl.int64)
    end = gl.load(QSL + 1).to(gl.int64)
    nval = end - begin
    b_read = gl.load(RD).to(gl.int64)
    b_live = gl.load(LV).to(gl.int64)
    slot = gl.load(SLT).to(gl.int64)
    head0 = gl.load(HD).to(gl.int32)
    seed = head0 == 0
    head = gl.where(seed, 3, head0 - 1)
    has_ring = (b_live > 0) & (b_live < pages) & (slot > 0) & (slot < nslots - 1)
    rd_ok = (b_read > 0) & (b_read < pages)
    slot_rows = RING + slot * rs0
    hh = gl.arange(0, 2, gl.SliceLayout(1, gl.SliceLayout(2, LC)))[:, None, None]
    ll = gl.arange(0, 32, gl.SliceLayout(0, gl.SliceLayout(1, LC)))[None, None, :]
    tt = gl.arange(0, 8, gl.SliceLayout(0, gl.SliceLayout(2, LC)))[None, :, None]
    r4 = gl.arange(0, 4, gl.SliceLayout(0, gl.SliceLayout(2, LC)))[None, :, None]
    c = blk * 64 + hh * 32 + ll
    c8 = c + tt * 0
    c4 = c + r4 * 0
    # history row r (1..3) = window position r - 4: ring row head - 4 + r, or conv_state tap r - 1 when seeding.
    pr = head - 4 + r4
    pr = gl.where(pr < 0, pr + RR, pr)
    ring_h = gl.load(
        slot_rows + pr * rs1 + c4,
        mask=on & has_ring & (seed == 0) & (r4 >= 1),
        other=0.0,
    )
    st_h = gl.load(
        CS + b_read * cs0 + c4 * cs1 + (r4 - 1) * cs2,
        mask=on & has_ring & seed & rd_ok & (r4 >= 1),
        other=0.0,
    )
    hist = gl.where(seed, st_h.to(gl.float32), ring_h.to(gl.float32))
    w0 = gl.load(CW + c8 * 4 + 0, mask=on, other=0.0)
    w1 = gl.load(CW + c8 * 4 + 1, mask=on, other=0.0)
    w2 = gl.load(CW + c8 * 4 + 2, mask=on, other=0.0)
    w3 = gl.load(CW + c8 * 4 + 3, mask=on, other=0.0)
    if HAS_CB:
        bias = gl.load(CB + c8, mask=on, other=0.0).to(gl.float32)
    else:
        bias = c8.to(gl.float32) * 0.0
    return nval, head, seed, has_ring, slot_rows, hist, w0, w1, w2, w3, bias


@gluon.jit
def _conv_window(
    red,
    Out,
    N,
    SPLIT: gl.constexpr,
    RING,
    rs1,
    cpre,
    RR: gl.constexpr,
    SILU: gl.constexpr,
    MT: gl.constexpr,
):
    # TSW7_CONV_EPI1: _conv_epi without its ~100 per-accumulator LDS layout conversions and with each output
    # computed once per CTA. The reduced raw rows (one pass over red, bf16-rounded as _xraw) and the history go to
    # one LDS window xs[hh, row, lane]: rows 5..7 = history (window positions -3..-1), rows 8..15 = raw rows
    # t = 0..7, so window position j is row 5 + j and tap w of output row t gathers row t + w + 5. The arithmetic
    # runs in _conv_layout (each output on one thread, 4 adjacent channels per thread, 8-byte stores) with
    # _conv_epi's per-element operations (bias, taps 0..3, SiLU), so every Out and ring element is bitwise equal.
    gl.static_assert(SPLIT >= 2)
    LC: gl.constexpr = _conv_layout(SPLIT)
    nval, head, seed, has_ring, slot_rows, hist, w0, w1, w2, w3, acc = cpre
    blk = gl.program_id(0)
    xs = gl.allocate_shared_memory(
        gl.float32, [2, 16, 32], gl.SwizzledSharedLayout(1, 1, 1, [2, 1, 0])
    )
    xs.slice(4, 4, dim=1).store(hist)
    R3: gl.constexpr = gl.BlockedLayout(
        [1, SPLIT, 1], [1, 1, 32], [SPLIT, 1, 1], [2, 1, 0]
    )
    red3 = red.reinterpret(
        shape=[16, SPLIT, 32], layout=gl.SwizzledSharedLayout(1, 1, 1, [2, 1, 0])
    )
    x16 = gl.sum(red3.load(R3), 1).to(gl.bfloat16).to(gl.float32)
    xs.slice(8, 8, dim=1).store(gl.reshape(x16, [2, 8, 32]))
    gl.barrier()
    hh = gl.arange(0, 2, gl.SliceLayout(1, gl.SliceLayout(2, LC)))[:, None, None]
    ll = gl.arange(0, 32, gl.SliceLayout(0, gl.SliceLayout(1, LC)))[None, None, :]
    tt = gl.arange(0, 8, gl.SliceLayout(0, gl.SliceLayout(2, LC)))[None, :, None]
    r4 = gl.arange(0, 4, gl.SliceLayout(0, gl.SliceLayout(2, LC)))[None, :, None]
    rows = tt + 5 + hh * 0 + ll * 0
    x0 = xs.gather(rows, 1)
    x1 = xs.gather(rows + 1, 1)
    x2 = xs.gather(rows + 2, 1)
    x3 = xs.gather(rows + 3, 1)
    acc = _conv_tap(w0, x0, acc)
    acc = _conv_tap(w1, x1, acc)
    acc = _conv_tap(w2, x2, acc)
    acc = _conv_tap(w3, x3, acc)
    c = blk * 64 + hh * 32 + ll
    if nval > 0:
        if seed & has_ring:
            gl.store(
                slot_rows + (r4 - 1) * rs1 + c,
                hist.to(RING.dtype.element_ty),
                mask=(r4 >= 1) & (c >= 0),
            )
    ik = head + tt
    ik = gl.where(ik >= RR, ik - RR, ik)
    gl.store(
        slot_rows + ik * rs1 + c,
        x3.to(RING.dtype.element_ty),
        mask=(tt < nval) & has_ring & (c >= 0),
    )
    if SILU:
        acc = acc * (1.0 / (1.0 + gl.exp(-acc)))
    gl.store(
        Out + tt * N + c,
        gl.where(tt < nval, acc, 0.0).to(gl.bfloat16),
        mask=(tt < MT) & (c >= 0),
    )


@gluon.jit
def _conv_tap(w, xv, acc):
    return acc + w.to(gl.float32) * xv


@gluon.jit
def _conv_epi(
    red,
    blk,
    ln,
    Out,
    N,
    SPLIT: gl.constexpr,
    L2: gl.constexpr,
    RS: gl.constexpr,
    CW,
    CB,
    HAS_CB: gl.constexpr,
    RING,
    rs0,
    rs1,
    CS,
    cs0,
    cs1,
    cs2,
    QSL,
    RD,
    LV,
    SLT,
    HD,
    pages,
    nslots,
    RR: gl.constexpr,
    SILU: gl.constexpr,
    MT: gl.constexpr,
):
    # TSW7_CONV_FUSE: GDN verify causal conv (width 4) + SiLU on this CTA's 64 q/k/v channels for the 8 window rows,
    # with the retained ring semantics of retained_conv1d_update_kernel (SEED form: head 0 seeds from conv_state).
    # Raw rows go to the slot ring; Out's channels are overwritten with the convolved values (zeros past the window).
    begin = gl.load(QSL).to(gl.int64)
    end = gl.load(QSL + 1).to(gl.int64)
    nval = end - begin
    b_read = gl.load(RD).to(gl.int64)
    b_live = gl.load(LV).to(gl.int64)
    slot = gl.load(SLT).to(gl.int64)
    head0 = gl.load(HD).to(gl.int32)
    seed = head0 == 0
    head = gl.where(seed, 3, head0 - 1)
    has_ring = (b_live > 0) & (b_live < pages) & (slot > 0) & (slot < nslots - 1)
    rd_ok = (b_read > 0) & (b_read < pages)
    slot_rows = RING + slot * rs0
    for hh in gl.static_range(2):
        c = blk * 64 + hh * 32 + ln
        w0 = gl.load(CW + c * 4 + 0).to(gl.float32)
        w1 = gl.load(CW + c * 4 + 1).to(gl.float32)
        w2 = gl.load(CW + c * 4 + 2).to(gl.float32)
        w3 = gl.load(CW + c * 4 + 3).to(gl.float32)
        cst = CS + b_read * cs0 + c * cs1
        s0 = gl.load(cst + 0 * cs2, mask=has_ring & seed & rd_ok, other=0.0).to(
            gl.float32
        )
        s1 = gl.load(cst + 1 * cs2, mask=has_ring & seed & rd_ok, other=0.0).to(
            gl.float32
        )
        s2 = gl.load(cst + 2 * cs2, mask=has_ring & seed & rd_ok, other=0.0).to(
            gl.float32
        )
        p0 = head - 3
        p0 = gl.where(p0 < 0, p0 + RR, p0)
        p1 = head - 2
        p1 = gl.where(p1 < 0, p1 + RR, p1)
        p2 = head - 1
        p2 = gl.where(p2 < 0, p2 + RR, p2)
        r0 = gl.load(
            slot_rows + p0 * rs1 + c, mask=has_ring & (seed == 0), other=0.0
        ).to(gl.float32)
        r1 = gl.load(
            slot_rows + p1 * rs1 + c, mask=has_ring & (seed == 0), other=0.0
        ).to(gl.float32)
        r2 = gl.load(
            slot_rows + p2 * rs1 + c, mask=has_ring & (seed == 0), other=0.0
        ).to(gl.float32)
        hm0 = gl.where(seed, s0, r0)
        hm1 = gl.where(seed, s1, r1)
        hm2 = gl.where(seed, s2, r2)
        if nval > 0:
            if seed & has_ring:
                gl.store(slot_rows + 0 * rs1 + c, s0.to(RING.dtype.element_ty))
                gl.store(slot_rows + 1 * rs1 + c, s1.to(RING.dtype.element_ty))
                gl.store(slot_rows + 2 * rs1 + c, s2.to(RING.dtype.element_ty))
        if HAS_CB:
            bias = gl.load(CB + c).to(gl.float32)
        else:
            bias = c.to(gl.float32) * 0.0
        for t in gl.static_range(8):
            acc = bias
            for w in gl.static_range(4):
                if t + w >= 3:
                    xv = _xraw(red, hh * 8 + t + w - 3, SPLIT, L2, RS)
                elif t + w == 0:
                    xv = hm0
                elif t + w == 1:
                    xv = hm1
                else:
                    xv = hm2
                if w == 0:
                    acc += w0 * xv
                elif w == 1:
                    acc += w1 * xv
                elif w == 2:
                    acc += w2 * xv
                else:
                    acc += w3 * xv
            kept = _xraw(red, hh * 8 + t, SPLIT, L2, RS)
            ik = head + t
            ik = gl.where(ik >= RR, ik - RR, ik)
            gl.store(
                slot_rows + ik * rs1 + c,
                kept.to(RING.dtype.element_ty),
                mask=(t < nval) & has_ring & (c >= 0),
            )
            if SILU:
                acc = acc * (1.0 / (1.0 + gl.exp(-acc)))
            if t < MT:
                gl.store(Out + t * N + c, gl.where(t < nval, acc, 0.0).to(gl.bfloat16))


@gluon.jit
def _group(
    ASM: gl.constexpr,
    CONS: gl.constexpr,
    X,
    g0,
    g,
    l,
    qa,
    qb,
    sa,
    sb,
    xv,
    NT: gl.constexpr,
    L1: gl.constexpr,
    tA0,
    tA1,
    tA2,
    tA3,
    tA4,
    tA5,
    tA6,
    tA7,
    tB0,
    tB1,
    tB2,
    tB3,
    tB4,
    tB5,
    tB6,
    tB7,
):
    a0, a1, a2, a3 = _split4(qa, NT, L1)
    b0, b1, b2, b3 = _split4(qb, NT, L1)
    dA, mA = _dm(sa)
    dB, mB = _dm(sb)
    xp = (X + (g0 + g) * 32).to(gl.int64, bitcast=True)
    gg = g + l * 0
    xsp = gl.convert_layout(gl.sum(xv.to(gl.float32), 1), L1)
    args = [
        tA0,
        tA1,
        tA2,
        tA3,
        tA4,
        tA5,
        tA6,
        tA7,
        tB0,
        tB1,
        tB2,
        tB3,
        tB4,
        tB5,
        tB6,
        tB7,
        xp,
        gg,
        a0,
        a1,
        a2,
        a3,
        b0,
        b1,
        b2,
        b3,
        dA,
        mA,
        dB,
        mB,
        xsp,
    ]
    return gl.inline_asm_elementwise(
        ASM, CONS, args, dtype=(gl.float32,) * 16, is_pure=False, pack=1
    )


@gluon.jit
def _row(v, L2: gl.constexpr):
    return gl.convert_layout(v, gl.SliceLayout(0, L2))[None, :]


def repack(packed, sc):
    """prod (packed uint8 [N, K/2], sc int32 [N, K/32]) -> (Q int32 [NB, G, 2, 32, 4], S int32 [NB, G, 2, 32])."""
    n, k2 = packed.shape
    k = k2 * 2
    G = k // 32
    p = packed.view(n, G, 16).to(torch.int32)
    q = torch.cat([p & 0xF, p >> 4], -1)  # [n, G, 32] codes in k order
    nb = triton.cdiv(n, 64)
    npad = nb * 64
    if npad != n:
        q = torch.cat([q, q.new_zeros(npad - n, G, 32)])
        sc = torch.cat([sc, sc.new_zeros(npad - n, G)])
    # dword i, nibble e: lo half q[2(4i+e)], hi half q[2(4i+e)+1]
    pr = q.view(npad, G, 4, 4, 2)  # [n, G, i, e, 2]
    sh = (4 * torch.arange(4, device=q.device)).view(1, 1, 1, 4)
    w = ((pr[..., 0] << sh) | (pr[..., 1] << (sh + 16))).sum(-1)  # [n, G, 4]
    Q = w.view(nb, 2, 32, G, 4).permute(0, 3, 1, 2, 4).contiguous().to(torch.int32)
    S = sc.view(nb, 2, 32, G).permute(0, 3, 1, 2).contiguous()
    return Q, S


_ASM = {}


def relayout(Q, S, split):
    nb, G = Q.shape[0], Q.shape[1]
    gw = G // split
    Q1 = Q.view(nb, split, gw, 2, 32, 4).permute(2, 1, 0, 3, 4, 5).contiguous()
    S1 = S.view(nb, split, gw, 2, 32).permute(2, 1, 0, 3, 4).contiguous()
    return Q1, S1


_SCR = {}


def _scratch(dev, nb, kc):
    key = (str(dev),)
    p, c = _SCR.get(key, (None, None))
    if p is None or p.numel() < nb * kc * 512 or c.numel() < nb:
        p = torch.empty(max(nb * kc * 512, 1 << 20), dtype=torch.float32, device=dev)
        c = torch.zeros(max(nb, 1 << 14), dtype=torch.int32, device=dev)
        _SCR[key] = (p, c)
    return p, c


def w4v(
    x,
    Q,
    S,
    n,
    out=None,
    split=4,
    mode=0,
    nopro=False,
    depth=2,
    layout=0,
    nb=None,
    kc=1,
    tmask=None,
    conv=None,
    swiglu=False,
    gated_norm=None,
    conv_epi=1,
):
    m, k = x.shape
    assert 1 <= m <= 8 and x.stride(1) == 1
    assert not swiglu or (kc == 1 and conv is None and n % 64 == 0)
    G = k // 32
    assert G % (split * kc) == 0
    if out is None:
        out = torch.empty(
            (m, n // 2 if swiglu else n), dtype=torch.bfloat16, device=x.device
        )
    key = (x.stride(0) * 2, mode, m)
    keyh = (x.stride(0) * 2, mode | 8, m)
    for kk in (key, keyh):
        if kk not in _ASM:
            _ASM[kk] = _group_asm(*kk)
    if nb is None:
        nb = Q.shape[0]
    p, c = _scratch(x.device, nb, kc)
    return w4v_kernel[(nb, kc)](
        x,
        Q,
        S,
        out,
        n,
        k,
        x.stride(0),
        split,
        G // (split * kc),
        _ASM[key],
        _constraints(),
        nopro,
        depth,
        layout,
        kc,
        p,
        c,
        tmask,
        _ASM[keyh] if tmask is not None else "",
        tmask is not None,
        m,
        *_conv_args(conv),
        SWIGLU=swiglu,
        # conv epilogue: 1 = _conv_window (TSW7_CONV_EPI1), 0 = the original 16-round store + _conv_epi (A/B only).
        CONV_EPI=conv_epi if conv is not None else 0,
        **(gated_norm or {}),
        num_warps=split,
    )


def _conv_args(cv):
    if cv is None:
        return ()
    ring, cs = cv["ring"], cv["conv_state"]
    b = cv.get("bias")
    return (
        True,
        cv["weights"],
        b if b is not None else cv["weights"],
        b is not None,
        ring,
        ring.stride(0),
        ring.stride(1),
        cs,
        cs.stride(0),
        cs.stride(1),
        cs.stride(2),
        cv["qsl"],
        cv["read"],
        cv["live"],
        cv["slots"],
        cv["heads"],
        int(cs.shape[0]),
        int(ring.shape[0]),
        int(cv["channels"]),
        int(ring.shape[1]),
        cv.get("silu", True),
    )


# ---- engine integration (TSW7_W4V=1): M=8 verify GEMVs on the shapes where this beats w4a8 (wq8/w4v_tm.py) ----
def w4v_cfg(n, k):
    """(split, layout) or None. Same-process bench vs w4a8f (+token-count path), M=8, W7900D."""
    if k == 2048 and n >= 100000:
        return 2, 1  # LM head 248320: 445-479 -> 434-437 us
    x10 = os.environ.get("TSW7_W4V_10K", "1") == "1"
    if k == 2048 and (n in (12352, 12288) or (x10 and n == 10240)):
        return 4, 1  # 12352: 25.3-28.7 -> 24.6-24.8; 10240: 24.1 -> 20.9
    if k == 2048 and n == 9216:
        return 4, 1  # 20.8-22.5 -> 18.6
    if (k in (4096, 6144) or (x10 and k == 10240)) and n == 2048:
        # Layout 1 (step-major): graph-timed with 40-48 distinct weight sets (cold, from DRAM), M=8, layout 0 -> 1
        # (+ single-pass epilogue): x4096 14.6 -> 12.1 us (gated norm 16.9 -> 13.4), x6144 20.1 -> 16.0,
        # x10240 26.9 -> 23.4. K split (kc 2-5) is slower here: its last-CTA reduction adds ~3 us.
        return 16, 1
    return None


def prepare(packed, sc):
    """w4a8 quantize4 output -> w4v weights (Q, S, split, layout, n), or None if the shape is not routed here."""
    n, k = packed.shape[0], packed.shape[1] * 2
    cfg = w4v_cfg(n, k)
    if cfg is None:
        return None
    sp, lay = cfg
    Q, S = repack(packed, sc)
    if lay:
        Q, S = relayout(Q, S, sp)
    return Q, S, sp, lay, n


def w4v_decode(x, prep, out=None, tmask=None, conv=None, swiglu=False):
    Q, S, sp, lay, n = prep
    nb = (n + 63) // 64
    if x.stride(1) != 1 or x.data_ptr() % 4:
        x = x.clone(memory_format=torch.contiguous_format)
    if out is None:
        out = torch.empty(
            (x.shape[0], n // 2 if swiglu else n), dtype=torch.bfloat16, device=x.device
        )
    w4v(
        x,
        Q,
        S,
        n,
        out=out,
        split=sp,
        layout=lay,
        nb=nb,
        tmask=tmask,
        conv=conv,
        swiglu=swiglu,
    )
    return out


def prepare_swiglu(packed, sc):
    """prepare() for a stacked [gate; up] weight with the rows interleaved per 64-row block (32 gate rows, then the
    32 up rows of the same columns), for w4v_decode(..., swiglu=True); None if the shape is not routed to w4v.
    """
    n = packed.shape[0]
    if n % 64:
        return None
    half = n // 2
    blocks = torch.arange(half // 32, device=packed.device).view(-1, 1) * 32
    lanes = torch.arange(32, device=packed.device).view(1, -1)
    perm = torch.cat([blocks + lanes, half + blocks + lanes], dim=1).reshape(-1)
    return prepare(packed[perm].contiguous(), sc[perm].contiguous())


# ---- TSW7_GDN_CHAIN=1: GDN layer tail rmsnorm_gated_sigmoid -> out_proj in one launch (gdnchain/chain_bench.py) ----
_GN_BARS: dict = {}


def _gn_counter(dev, p2):
    # One monotonic counter per (device, P2) in its own 128-byte line. Allocated on the first (eager, warmup) call.
    bars = _GN_BARS.get(dev)
    if bars is None:
        assert (
            not torch.cuda.is_current_stream_capturing()
        ), "w4v gated norm: first call during graph capture"
        bars = _GN_BARS[dev] = torch.zeros(32 * 32, dtype=torch.int32, device=dev)
    return bars[32 * (p2.bit_length() - 1) :]


def gated_norm_supported(m, k, head_dim, prep, device):
    """Whether w4v_decode_gated_norm takes [m, k] activations with this out_proj prep (head_dim = norm width)."""
    if prep is None:
        return False
    sp, n = prep[2], prep[4]
    nb = (n + 63) // 64
    # Grid barrier: every CTA must be resident at once. One SPLIT(<= 16)-wave CTA fits each reported compute unit
    # (CU or WGP: <= 8 waves per SIMD at the kernel's ~150 VGPRs, 32-34 KB LDS), so allow at most that many CTAs.
    units = torch.cuda.get_device_properties(device).multi_processor_count
    return (
        1 <= m <= 8
        and head_dim == 128
        and k % head_dim == 0
        and k // 32 % sp == 0
        and triton.cdiv(m * (k // head_dim), nb) <= 2 * sp
        and sp <= 16
        and nb <= units
    )


def w4v_decode_gated_norm(x, gate, weight, eps, prep, out=None, tmask=None):
    """out_proj(rmsnorm_gated_sigmoid(x, gate, weight, eps)) in one w4v launch (bitwise equal to the two kernels).

    Args:
        x: [m, heads * head_dim] bf16 GDN core output, unit inner stride.
        gate: [m, heads * head_dim] gate logits, unit inner stride (a column view of the input projection is fine).
        weight: [head_dim] norm weight; eps: norm epsilon.
        prep: the out_proj's w4v prepare() tuple; out / tmask as w4v_decode.

    Returns:
        [m, n] bf16 projection output.
    """
    Q, S, sp, lay, n = prep
    m, k = x.shape
    hd = weight.shape[0]
    assert gated_norm_supported(m, k, hd, prep, x.device), (m, k, hd, prep[2:])
    assert x.stride(1) == 1 and gate.stride(1) == 1 and gate.shape == x.shape
    assert x.dtype == gate.dtype == torch.bfloat16
    nb = (n + 63) // 64
    p2 = triton.next_power_of_2(nb)
    xn = torch.empty((m, k), dtype=torch.bfloat16, device=x.device)
    if out is None:
        out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    w4v(
        xn,
        Q,
        S,
        n,
        out=out,
        split=sp,
        layout=lay,
        nb=nb,
        tmask=tmask,
        gated_norm=dict(
            GATED_NORM=True,
            XR=x,
            xrs=x.stride(0),
            GT=gate,
            gts=gate.stride(0),
            NW=weight,
            eps=eps,
            NHD=hd,
            NROWS=m * (k // hd),
            RPC=triton.cdiv(m * (k // hd), nb),
            BAR=_gn_counter(x.device, p2),
            BAR_P2=p2,
        ),
    )
    return out


PENDING_CONV: dict = {}
CONV_DONE: dict = {}
