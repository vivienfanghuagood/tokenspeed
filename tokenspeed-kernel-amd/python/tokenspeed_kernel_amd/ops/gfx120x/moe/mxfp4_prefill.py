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

# EXPERIMENT (TSW7_MOE_PF=1): routed-MoE prefill for MXFP4 experts on RDNA3 (gfx1100), W4A16.
#
# Modelled on Strata-rdna3's h11p MoE prefill:
#   * activations stay BF16 (no activation quantization); FP32 accumulation;
#   * each MXFP4 weight tile is decoded exactly to BF16 once per CTA (E2M1 x E8M0 folded into the BF16 exponent)
#     and reused by BLOCK_M routed tokens through BF16 WMMA;
#   * routes are grouped by expert on the GPU (no host sync); a persistent grid walks a compact (expert, m-tile)
#     list that is also built on the GPU;
#   * SwiGLU (SiLU(gate) * up, FP32) is fused into the gate/up epilogue; the intermediate is stored BF16 in
#     expert-sorted order so the down projection reads contiguous rows;
#   * the down projection writes each route's BF16 row to its canonical slot (no zero-filled buffer) and one combine
#     pass sums the top-k routes in FP32 in slot order (deterministic, no atomics).
import torch
from tokenspeed_kernel_amd._triton import tl, triton

# Weight decode folds the E8M0 scale into the BF16 exponent with integer adds; that is exact while every
# E2M1 x 2^(s-127) stays a normal BF16, i.e. 2 <= s <= 252 (checked once per weight tensor).
_SCALE_LO, _SCALE_HI = 2, 252


@triton.jit
def _pf_tiles_kernel(
    counts_ptr,
    offs_ptr,
    tiles_ptr,
    ntiles_ptr,
    MAXT,
    E: tl.constexpr,
    BM: tl.constexpr,
    BS: tl.constexpr,
):
    """Expert row offsets (exclusive scan of counts) and the (expert << 16 | m_tile) list of non-empty tiles.
    Program b fills tile slots [b * BS, (b + 1) * BS); program 0 also writes the offsets and the tile count.
    """
    e = tl.arange(0, E)
    c = tl.load(counts_ptr + e)
    nt = (c + BM - 1) // BM
    tend = tl.cumsum(nt, 0)
    if tl.program_id(0) == 0:
        tl.store(offs_ptr + e, tl.cumsum(c, 0) - c)
        tl.store(ntiles_ptr, tl.sum(nt, 0))
    s = tl.program_id(0) * BS + tl.arange(0, BS)
    done = tend[None, :] <= s[:, None]
    ex = tl.sum(done.to(tl.int32), 1)
    j = s - tl.max(tl.where(done, tend[None, :], 0), 1)
    tl.store(tiles_ptr + s, (ex << 16) | j, mask=s < MAXT)


@triton.jit
def _dec_half(nib, sc):
    """E2M1 nibbles (uint16, sign in bit 3) x (sc = (s - 1) << 7) -> BF16 bits (uint16), exact for 2 <= s <= 252."""
    # Branch-free so it maps to packed 16-bit ops: em in {0, 1} -> no mantissa/offset term, em == 0 -> no scale term.
    em = nib & 7
    mag = (em << 6) * tl.minimum(em >> 1, 1) + tl.minimum(em, 1) * sc
    return mag | ((nib & 8) << 12)


@triton.jit
def _dec_mxfp4(packed, scales, KG: tl.constexpr):
    """packed uint8 [N, BK/2] (low nibble first), scales uint8 [N, BK/32] -> BF16 [N, BK]."""
    N: tl.constexpr = packed.shape[0]
    KP: tl.constexpr = packed.shape[1]
    p = packed.to(tl.uint16).reshape((N, KP // 16, 16))
    sc = ((scales.to(tl.uint16) - 1) << 7)[:, :, None]
    lo = _dec_half(p & 15, sc)
    hi = _dec_half(p >> 4, sc)
    v = tl.interleave(lo, hi)
    return v.reshape((N, KP * 2)).to(tl.bfloat16, bitcast=True)


# E2M1 x E8M0 -> BF16 through byte tables (v_perm_b32), 2.25 VALU ops per value plus ~11 per 32-value group.
# For scale s (a = s >> 1, p = s & 1) the BF16 high byte of em = |code| in 0..7 is
#   em 0..3: [0, a - 1 + p, a, a]           (H_lo)       em 4..7: [a + p, a + p, a + 1, a + 1]   (H_hi)
# and the low byte (exponent LSB << 7 | mantissa << 6) is
#   p = 0: em 0..3 [00, 80, 00, 40], em 4..7 [80, C0, 00, 40];  p = 1: [00, 00, 80, C0], [00, 40, 80, C0].
# The asm takes one word of 8 codes (bytes b0..b3, low nibble first) and returns four words, each the BF16 pair
# (b_j low nibble, b_j high nibble); the code sign (bit 3) becomes the BF16 sign. Exact for 2 <= s <= 252.
_DEC_ASM = tl.constexpr("""
v_and_b32 $4, 0x07070707, $8
v_lshrrev_b32 $5, 4, $8
v_and_b32 $5, 0x07070707, $5
v_perm_b32 $0, $10, $9, $4
v_perm_b32 $1, $12, $11, $4
v_perm_b32 $2, $10, $9, $5
v_perm_b32 $3, $12, $11, $5
v_lshlrev_b32 $4, 4, $8
v_and_or_b32 $0, $4, 0x80808080, $0
v_and_or_b32 $2, $8, 0x80808080, $2
v_perm_b32 $4, $0, $1, 0x05010400
v_perm_b32 $5, $0, $1, 0x07030602
v_perm_b32 $6, $2, $3, 0x05010400
v_perm_b32 $7, $2, $3, 0x07030602
v_perm_b32 $0, $6, $4, 0x05040100
v_perm_b32 $1, $6, $4, 0x07060302
v_perm_b32 $2, $7, $5, 0x05040100
v_perm_b32 $3, $7, $5, 0x07060302
""")


@triton.jit
def _dec_mxfp4_words(words, scales):
    """words int32 [N, BK/8] (8 codes each), scales uint8 [N, BK/32] -> BF16 [N, BK]."""
    N: tl.constexpr = words.shape[0]
    KW: tl.constexpr = words.shape[1]
    G: tl.constexpr = scales.shape[1]
    s = scales.to(tl.uint32)
    a = s >> 1
    p = s & 1
    h_lo = (a * 0x01010100 - ((1 - p) << 8))[:, :, None]
    h_hi = (a * 0x01010101 + p * 0x101 + 0x01010000)[:, :, None]
    odd = p[:, :, None] != 0
    l_lo = tl.where(odd, 0xC0800000, 0x40008000).to(tl.uint32)
    l_hi = tl.where(odd, 0xC0804000, 0x4000C080).to(tl.uint32)
    w = words.to(tl.uint32, bitcast=True).reshape((N, G, KW // G))
    o0, o1, o2, o3, _t4, _t5, _t6, _t7 = tl.inline_asm_elementwise(
        _DEC_ASM,
        constraints="=&v,=&v,=&v,=&v,=&v,=&v,=&v,=&v,v,v,v,v,v",
        args=[w, h_lo, h_hi, l_lo, l_hi],
        dtype=(tl.uint32,) * 8,
        is_pure=True,
        pack=1,
    )
    j = tl.join(tl.join(o0, o2), tl.join(o1, o3)).reshape((N, KW * 4))
    lo = (j & 0xFFFF).to(tl.uint16)
    hi = (j >> 16).to(tl.uint16)
    return tl.interleave(lo, hi).to(tl.bfloat16, bitcast=True)


@triton.jit
def _dec_test_kernel(w_ptr, s_ptr, o_ptr, N, BN: tl.constexpr, ASM: tl.constexpr):
    """Unit test: rows of one 32-value group, decoded by either decoder."""
    r = tl.program_id(0) * BN + tl.arange(0, BN)
    m = r < N
    s = tl.load(s_ptr + r, mask=m, other=127)[:, None]
    if ASM:
        wd = tl.load(
            w_ptr + r[:, None] * 4 + tl.arange(0, 4)[None, :], mask=m[:, None], other=0
        )
        v = _dec_mxfp4_words(wd, s)
    else:
        pk = tl.load(
            w_ptr.to(tl.pointer_type(tl.uint8))
            + r[:, None] * 16
            + tl.arange(0, 16)[None, :],
            mask=m[:, None],
            other=0,
        )
        v = _dec_mxfp4(pk, s, 1)
    tl.store(o_ptr + r[:, None] * 32 + tl.arange(0, 32)[None, :], v, mask=m[:, None])


@triton.jit
def _pf_gate_up_kernel(
    x_ptr,
    w13_ptr,
    w13s_ptr,
    inter_ptr,
    route_ids_ptr,
    counts_ptr,
    offs_ptr,
    tiles_ptr,
    ntiles_ptr,
    R,
    H: tl.constexpr,
    I: tl.constexpr,
    TOPK: tl.constexpr,
    NUM_PROGRAMS: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    DEC_ASM: tl.constexpr = True,
):
    NT: tl.constexpr = I // BN
    total = tl.load(ntiles_ptr) * NT
    for w in range(tl.program_id(0), total, NUM_PROGRAMS):
        t = w // NT
        n0 = (w % NT) * BN
        info = tl.load(tiles_ptr + t)
        e = info >> 16
        rows = (info & 0xFFFF) * BM + tl.arange(0, BM)
        cnt = tl.load(counts_ptr + e)
        rmask = rows < cnt
        rid = tl.load(route_ids_ptr + e.to(tl.int64) * R + rows, mask=rmask, other=0)
        tok = (rid // TOPK).to(tl.int64)
        x_rows = x_ptr + tok[:, None] * H
        n = tl.arange(0, BN)
        wexp = e.to(tl.int64) * (2 * I)
        g_rows = (wexp + n0 + n)[:, None]
        u_rows = (wexp + I + n0 + n)[:, None]
        kk = tl.arange(0, BK)
        kp = tl.arange(0, BK // 2)
        kw = tl.arange(0, BK // 8)
        ks = tl.arange(0, BK // 32)
        acc_g = tl.zeros((BM, BN), dtype=tl.float32)
        acc_u = tl.zeros((BM, BN), dtype=tl.float32)
        for k0 in range(0, H, BK):
            xa = tl.load(x_rows + k0 + kk[None, :], mask=rmask[:, None], other=0.0)
            gs = tl.load(w13s_ptr + g_rows * (H // 32) + k0 // 32 + ks[None, :])
            us = tl.load(w13s_ptr + u_rows * (H // 32) + k0 // 32 + ks[None, :])
            if DEC_ASM:
                w13w = w13_ptr.to(tl.pointer_type(tl.int32))
                gw = tl.load(w13w + g_rows * (H // 8) + k0 // 8 + kw[None, :])
                uw = tl.load(w13w + u_rows * (H // 8) + k0 // 8 + kw[None, :])
                acc_g = tl.dot(xa, _dec_mxfp4_words(gw, gs).T, acc_g)
                acc_u = tl.dot(xa, _dec_mxfp4_words(uw, us).T, acc_u)
            else:
                gp = tl.load(w13_ptr + g_rows * (H // 2) + k0 // 2 + kp[None, :])
                up = tl.load(w13_ptr + u_rows * (H // 2) + k0 // 2 + kp[None, :])
                acc_g = tl.dot(xa, _dec_mxfp4(gp, gs, BK // 32).T, acc_g)
                acc_u = tl.dot(xa, _dec_mxfp4(up, us, BK // 32).T, acc_u)
        h = acc_g * tl.sigmoid(acc_g) * acc_u
        orow = (tl.load(offs_ptr + e) + rows).to(tl.int64)
        tl.store(
            inter_ptr + orow[:, None] * I + n0 + n[None, :],
            h.to(tl.bfloat16),
            mask=rmask[:, None],
        )


@triton.jit
def _pf_down_kernel(
    inter_ptr,
    w2_ptr,
    w2s_ptr,
    out_ptr,
    route_ids_ptr,
    counts_ptr,
    offs_ptr,
    tiles_ptr,
    ntiles_ptr,
    R,
    H: tl.constexpr,
    I: tl.constexpr,
    NUM_PROGRAMS: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    DEC_ASM: tl.constexpr = True,
):
    NT: tl.constexpr = H // BN
    total = tl.load(ntiles_ptr) * NT
    for w in range(tl.program_id(0), total, NUM_PROGRAMS):
        t = w // NT
        n0 = (w % NT) * BN
        info = tl.load(tiles_ptr + t)
        e = info >> 16
        rows = (info & 0xFFFF) * BM + tl.arange(0, BM)
        cnt = tl.load(counts_ptr + e)
        rmask = rows < cnt
        irow = (tl.load(offs_ptr + e) + rows).to(tl.int64)
        a_rows = inter_ptr + irow[:, None] * I
        n = tl.arange(0, BN)
        w_rows = (e.to(tl.int64) * H + n0 + n)[:, None]
        kk = tl.arange(0, BK)
        kp = tl.arange(0, BK // 2)
        kw = tl.arange(0, BK // 8)
        ks = tl.arange(0, BK // 32)
        acc = tl.zeros((BM, BN), dtype=tl.float32)
        for k0 in range(0, I, BK):
            a = tl.load(a_rows + k0 + kk[None, :], mask=rmask[:, None], other=0.0)
            ws = tl.load(w2s_ptr + w_rows * (I // 32) + k0 // 32 + ks[None, :])
            if DEC_ASM:
                w2w = w2_ptr.to(tl.pointer_type(tl.int32))
                wd = tl.load(w2w + w_rows * (I // 8) + k0 // 8 + kw[None, :])
                acc = tl.dot(a, _dec_mxfp4_words(wd, ws).T, acc)
            else:
                wp = tl.load(w2_ptr + w_rows * (I // 2) + k0 // 2 + kp[None, :])
                acc = tl.dot(a, _dec_mxfp4(wp, ws, BK // 32).T, acc)
        rid = tl.load(
            route_ids_ptr + e.to(tl.int64) * R + rows, mask=rmask, other=0
        ).to(tl.int64)
        tl.store(
            out_ptr + rid[:, None] * H + n0 + n[None, :],
            acc.to(tl.bfloat16),
            mask=rmask[:, None],
        )


@triton.jit
def _pf_combine_kernel(
    rout_ptr,
    tw_ptr,
    ids_ptr,
    out_ptr,
    E,
    H: tl.constexpr,
    TOPK: tl.constexpr,
    BH: tl.constexpr,
):
    """out[t] = sum_k tw[t, k] * rout[t * TOPK + k] in FP32, slot order fixed; ids outside [0, E) are skipped."""
    t = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1) * BH + tl.arange(0, BH)
    k = tl.arange(0, TOPK)
    ids = tl.load(ids_ptr + t * TOPK + k)
    ok = (ids >= 0) & (ids < E)
    wts = tl.where(ok, tl.load(tw_ptr + t * TOPK + k), 0.0)
    v = tl.load(
        rout_ptr + (t * TOPK + k)[:, None] * H + h[None, :], mask=ok[:, None], other=0.0
    )
    tl.store(
        out_ptr + t * H + h,
        tl.sum(v.to(tl.float32) * wts[:, None], 0).to(out_ptr.dtype.element_ty),
    )


_CFG = {
    # (BM, BN, BK, warps, stages)
    "gu": (64, 64, 64, 4, 2),
    "dn": (64, 64, 32, 4, 3),
    "programs": 768,
}


def scales_ok(*scales: torch.Tensor) -> bool:
    """One-time check (host sync) that the BF16-exponent decode is exact for these E8M0 scale tensors."""
    return all(int(s.min()) >= _SCALE_LO and int(s.max()) <= _SCALE_HI for s in scales)


def moe_mxfp4_prefill(
    x: torch.Tensor,
    w13: torch.Tensor,
    w13_scale: torch.Tensor,
    w2: torch.Tensor,
    w2_scale: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    cfg: dict | None = None,
) -> torch.Tensor:
    """SiLU-gated MXFP4 MoE, W4A16: x BF16 [T, H]; w13 [E, 2I, H/2] (gate rows then up rows); w2 [E, H, I/2];
    scales UE8M0; topk ids/weights [T, K]. Returns BF16 [T, H]. Ids outside [0, E) contribute zero.
    """
    from tokenspeed_kernel.ops.moe._triton.common import _routing

    cfg = cfg or _CFG
    T, H = x.shape
    E, I2, _ = w13.shape
    I = I2 // 2
    K = topk_ids.shape[1]
    R = T * K
    BM1, BN1, BK1, W1, S1 = cfg["gu"]
    BM2, BN2, BK2, W2, S2 = cfg["dn"]
    P1 = cfg.get("programs_gu", cfg["programs"])
    P2 = cfg.get("programs_dn", cfg["programs"])
    dev = x.device
    route_ids, counts = _routing(topk_ids, E, 0)
    offs = torch.empty(E, device=dev, dtype=torch.int32)
    lists = {}
    for bm in (BM1, BM2):
        if bm not in lists:
            maxt = triton.cdiv(R, bm) + E
            tiles = torch.empty(maxt, device=dev, dtype=torch.int32)
            ntiles = torch.empty(1, device=dev, dtype=torch.int32)
            _pf_tiles_kernel[(triton.cdiv(maxt, 32),)](
                counts, offs, tiles, ntiles, maxt, E=E, BM=bm, BS=32, num_warps=4
            )
            lists[bm] = (tiles, ntiles)
    inter = torch.empty((R, I), device=dev, dtype=torch.bfloat16)
    _pf_gate_up_kernel[(P1,)](
        x,
        w13,
        w13_scale,
        inter,
        route_ids,
        counts,
        offs,
        *lists[BM1],
        R,
        H=H,
        I=I,
        TOPK=K,
        NUM_PROGRAMS=P1,
        BM=BM1,
        BN=BN1,
        BK=BK1,
        num_warps=W1,
        num_stages=S1,
    )
    rout = torch.empty((R, H), device=dev, dtype=torch.bfloat16)
    _pf_down_kernel[(P2,)](
        inter,
        w2,
        w2_scale,
        rout,
        route_ids,
        counts,
        offs,
        *lists[BM2],
        R,
        H=H,
        I=I,
        NUM_PROGRAMS=P2,
        BM=BM2,
        BN=BN2,
        BK=BK2,
        num_warps=W2,
        num_stages=S2,
    )
    out = torch.empty_like(x)
    bh = cfg.get("combine_bh", 1024)
    _pf_combine_kernel[(T, H // bh)](
        rout,
        topk_weights.to(torch.float32).contiguous(),
        topk_ids.contiguous(),
        out,
        E,
        H=H,
        TOPK=K,
        BH=bh,
        num_warps=cfg.get("combine_warps", 4),
    )
    return out


# ---------------------------------------------------------------------------------------------------------------
# Dispatch (called from tokenspeed_kernel/ops/moe/gluon.py, gfx120x MXFP4 apply, prefill branch only).
# ---------------------------------------------------------------------------------------------------------------
_SCALES_OK: dict = {}
_DUMP = {"calls": 0, "layers": {}}


def _weights_ok(w) -> bool:
    key = (w.w13_weight_scale.data_ptr(), w.w2_weight_scale.data_ptr())
    ok = _SCALES_OK.get(key)
    if ok is None:
        if torch.cuda.is_current_stream_capturing():
            return False  # the one-time range check syncs; never inside a graph capture
        ok = _SCALES_OK[key] = scales_ok(w.w13_weight_scale, w.w2_weight_scale)
        if not ok:
            import logging

            logging.getLogger(__name__).warning(
                "TSW7_MOE_PF: E8M0 scales outside [%d, %d]; this layer keeps the W4A4 path",
                _SCALE_LO,
                _SCALE_HI,
            )
    return ok


def maybe_run(
    plan: dict, x: torch.Tensor, w, topk_weights, topk_ids, do_finalize: bool
):
    """The W4A16 prefill MoE result, or None when this call is outside what the kernel serves."""
    if (
        not do_finalize
        or topk_weights is None
        or topk_ids is None
        or x.dtype != torch.bfloat16
        or x.ndim != 2
        or not x.is_contiguous()
        or (plan.get("activation") or getattr(w, "activation", "silu")) != "silu"
        or getattr(w, "w13_input_layout", "concatenated") != "concatenated"
        or getattr(w, "w13_weight_bias", None) is not None
        or getattr(w, "w2_weight_bias", None) is not None
        or int(getattr(w, "ep_size", 1)) != 1
        or plan.get("output_scale", 1.0) != 1.0
        or plan.get("precision_policy", "default") != "default"
    ):
        return None
    w13, w13s, w2, w2s = (
        w.w13_weight,
        w.w13_weight_scale,
        w.w2_weight,
        w.w2_weight_scale,
    )
    T, H = x.shape
    E, I2, _ = w13.shape
    I = I2 // 2
    K = topk_ids.shape[1]
    if (
        H % 128
        or I % 128
        or E & (E - 1)
        or E > 1024
        or K & (K - 1)
        or K > 16
        or w13.shape != (E, 2 * I, H // 2)
        or w2.shape != (E, H, I // 2)
        or w13s.shape != (E, 2 * I, H // 32)
        or w2s.shape != (E, H, I // 32)
        or not all(t.is_contiguous() for t in (w13, w13s, w2, w2s))
        or T * K // _CFG["gu"][0] + E >= 1 << 16
        or not _weights_ok(w)
    ):
        return None
    if not _DUMP.get("logged"):
        import logging

        _DUMP["logged"] = True
        logging.getLogger(__name__).warning(
            "TSW7_MOE_PF active: W4A16 prefill MoE, T=%d cfg=%s", T, _CFG
        )
    out = moe_mxfp4_prefill(x, w13, w13s, w2, w2s, topk_ids, topk_weights)
    _maybe_dump(plan, x, w, topk_weights, topk_ids, out)
    return out


def _maybe_dump(plan, x, w, topk_weights, topk_ids, out):
    """EXPERIMENT (TSW7_MOE_PF_DUMP=dir, TSW7_MOE_PF_DUMP_CALLS=i,j,..): while dir/arm exists, count calls with >= 2048
    tokens and record the listed ones (inputs, W4A4 and W4A16 outputs), plus each recorded layer's expert weights once.
    """
    import os

    d = os.environ.get("TSW7_MOE_PF_DUMP")
    if (
        not d
        or x.shape[0] < 2048
        or torch.cuda.is_current_stream_capturing()
        or not os.path.exists(f"{d}/arm")
    ):
        return
    i = _DUMP["calls"]
    _DUMP["calls"] += 1
    want = {int(v) for v in os.environ.get("TSW7_MOE_PF_DUMP_CALLS", "0").split(",")}
    if i not in want:
        return
    from tokenspeed_kernel.ops.moe._triton.mxfp4 import _moe as _w4a4

    key = w.w13_weight.data_ptr()
    lid = _DUMP["layers"].setdefault(key, len(_DUMP["layers"]))
    os.makedirs(d, exist_ok=True)
    wf = f"{d}/w{lid}.pt"
    if not os.path.exists(wf):
        torch.save(
            {
                k: getattr(w, n).cpu()
                for k, n in (
                    ("w13", "w13_weight"),
                    ("w13s", "w13_weight_scale"),
                    ("w2", "w2_weight"),
                    ("w2s", "w2_weight_scale"),
                )
            },
            wf,
        )
    old = _w4a4(
        dict(plan, internal_activation_dtype="mxfp4"),
        x,
        w,
        topk_weights,
        topk_ids,
        True,
    )
    torch.save(
        {
            "call": i,
            "layer": lid,
            "x": x.cpu(),
            "tid": topk_ids.cpu(),
            "tw": topk_weights.cpu(),
            "w4a4": old.cpu(),
            "w4a16": out.cpu(),
        },
        f"{d}/c{i}.pt",
    )
