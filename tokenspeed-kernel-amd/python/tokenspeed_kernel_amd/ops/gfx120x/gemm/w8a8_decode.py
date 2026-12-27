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

# W8A8 decode GEMM for RDNA3 (experimental, TSW7_W8A8=1): BF16 activations are quantized in-kernel
# to int8 + per-32 FP32 scales (Q8_1-style), weights are the W8 int8 + per-32 FP16 copies; v_dot4.
import torch
import triton
from tokenspeed_kernel_amd._triton import gl, gluon


@gluon.jit
def _dot4(a, w):
    return gl.inline_asm_elementwise(
        "v_dot4_i32_iu8 $0, $1, $2, 0 neg_lo:[1,1,0]",
        "=v,v,v",
        [a, w],
        dtype=gl.int32,
        is_pure=True,
        pack=1,
    )


@gluon.jit(do_not_specialize=("M", "XM"))
def w8a8f_kernel(
    X,
    XM,
    Q,
    S,
    Out,
    M,
    N,
    K: gl.constexpr,
    MP: gl.constexpr,
    R: gl.constexpr,
    TK: gl.constexpr,
    WN: gl.constexpr,
    WK: gl.constexpr,
    KGC: gl.constexpr,
):
    # Persistent: each CTA quantizes its MP BF16 activation rows to int8 + FP32 per-32 scales in
    # LDS once (round half away from zero, as Q8_1), then streams weight tiles BLOCK_N rows at a
    # time; the next tile's first weight words are in flight while the current tile finishes.
    G: gl.constexpr = 32
    VW: gl.constexpr = 8
    NW: gl.constexpr = WN * WK
    TR: gl.constexpr = 32 // TK
    L: gl.constexpr = gl.BlockedLayout(
        [MP, R, 1, VW], [1, TR, TK, 1], [1, WN, WK, 1], [3, 2, 1, 0]
    )
    WL: gl.constexpr = gl.SliceLayout(0, L)
    AL: gl.constexpr = gl.SliceLayout(1, L)
    ACL: gl.constexpr = gl.SliceLayout(3, L)
    SAL: gl.constexpr = gl.SliceLayout(1, ACL)
    # One activation group (32 values) per thread per row; warps split the rows.
    QL: gl.constexpr = gl.BlockedLayout(
        [1, 1, 8, 4], [1, 32, 1, 1], [NW, 1, 1, 1], [3, 2, 1, 0]
    )
    BLOCK_N: gl.constexpr = R * TR * WN
    KL: gl.constexpr = TK * WK
    KW: gl.constexpr = K // 4
    KG: gl.constexpr = K // G
    BKW: gl.constexpr = KL * VW
    NIT: gl.constexpr = KW // BKW
    m0 = gl.program_id(1) * MP
    X += m0.to(gl.int64) * XM
    Out += m0.to(gl.int64) * N
    M = M - m0
    pid = gl.program_id(0)
    nprog = gl.num_programs(0)
    ntiles = gl.cdiv(N, BLOCK_N)

    rn = gl.arange(0, BLOCK_N, gl.SliceLayout(1, gl.SliceLayout(2, WL)))
    rl = gl.arange(0, KL, gl.SliceLayout(0, gl.SliceLayout(2, WL)))
    rv = gl.arange(0, VW, gl.SliceLayout(0, gl.SliceLayout(1, WL)))
    qk = rl[None, :, None] * VW + rv[None, None, :]
    sn = gl.arange(0, BLOCK_N, gl.SliceLayout(1, gl.SliceLayout(0, ACL)))
    sl = gl.arange(0, KL, gl.SliceLayout(0, gl.SliceLayout(0, ACL)))
    rows = gl.minimum(pid * BLOCK_N + rn, N - 1).to(gl.int64)
    srows = gl.minimum(pid * BLOCK_N + sn, N - 1).to(gl.int64)
    q = gl.load(Q + rows[:, None, None] * KW + qk)
    s = gl.load(S + srows[:, None] * KG + sl[None, :])

    # Quantize the activations into LDS: [NIT, MP, KL, 8] words, [NIT, MP, KL] scales; one
    # main-loop step's slice per leading index.
    a_smem = gl.allocate_shared_memory(
        gl.int32, [NIT, MP, KL, 8], gl.SwizzledSharedLayout(1, 1, 1, [2, 1, 0])
    )
    sa_smem = gl.allocate_shared_memory(
        gl.float32, [NIT, MP, KL], gl.SwizzledSharedLayout(1, 1, 1, [1, 0])
    )
    xm = gl.arange(0, MP, gl.SliceLayout(1, gl.SliceLayout(2, gl.SliceLayout(3, QL))))
    xg = gl.arange(0, KL, gl.SliceLayout(0, gl.SliceLayout(2, gl.SliceLayout(3, QL))))
    xw = gl.arange(0, 8, gl.SliceLayout(0, gl.SliceLayout(1, gl.SliceLayout(3, QL))))
    xb = gl.arange(0, 4, gl.SliceLayout(0, gl.SliceLayout(1, gl.SliceLayout(2, QL))))
    x_ptr = (
        X
        + gl.minimum(xm, M - 1).to(gl.int64)[:, None, None, None] * XM
        + (
            xg[None, :, None, None] * 32
            + xw[None, None, :, None] * 4
            + xb[None, None, None, :]
        )
    )
    for c in range(NIT):
        x = gl.load(x_ptr + c * KL * 32).to(gl.float32)
        amax = gl.max(gl.max(gl.abs(x), 3), 2)
        inv = gl.where(amax > 0, 127.0 / amax, 0.0)
        v = x * inv[:, :, None, None]
        qv = gl.where(v >= 0, gl.floor(v + 0.5), -gl.floor(0.5 - v)).to(gl.int32)
        words = gl.sum((qv & 0xFF) << (xb * 8)[None, None, None, :], 3)
        a_smem.index(c).store(words)
        sa_smem.index(c).store(amax / 127.0)
    gl.barrier()

    for tile in range(pid, ntiles, nprog):
        nrows = gl.minimum((tile + nprog) * BLOCK_N + rn, N - 1).to(gl.int64)
        nsrows = gl.minimum((tile + nprog) * BLOCK_N + sn, N - 1).to(gl.int64)
        acc = gl.zeros([MP, BLOCK_N, KL], gl.float32, ACL)
        for it in range(NIT):
            # The last step prefetches the next tile's first words.
            last = it + 1 == NIT
            kn = (it + 1) % NIT
            pr = gl.where(last, nrows, rows)
            ps = gl.where(last, nsrows, srows)
            q_next = gl.load(Q + pr[:, None, None] * KW + kn * BKW + qk)
            s_next = gl.load(S + ps[:, None] * KG + kn * KL + sl[None, :])
            a = a_smem.index(it).load(AL)
            sa = sa_smem.index(it).load(SAL)
            a4, w4 = gl.broadcast(a[:, None, :, :], q[None, :, :, :])
            d = gl.sum(_dot4(a4, w4), 3)
            acc += d.to(gl.float32) * (sa[:, None, :] * s.to(gl.float32)[None, :, :])
            q = q_next
            s = s_next
        y = gl.sum(acc, 2).to(gl.bfloat16)
        OL: gl.constexpr = gl.SliceLayout(2, ACL)
        om = gl.arange(0, MP, gl.SliceLayout(1, OL))
        on = tile * BLOCK_N + gl.arange(0, BLOCK_N, gl.SliceLayout(0, OL))
        gl.store(
            Out + om[:, None] * N + on[None, :],
            y,
            mask=(om[:, None] < M) & (on[None, :] < N),
        )
        rows = nrows
        srows = nsrows


def _cfg(m, n, k):
    # (r, tk, wn, wk, mp) from graph-replay sweeps on W7900D (wq8/w8a8_bench.py).
    tk = 32 if k >= 1024 else k // 32
    mp = 8 if k <= 4096 else 4
    if k > 4096:
        return 2, tk, 4, 1, mp
    if tk < 32:
        return 2, tk, 4, 1, mp
    if m <= 8 and n <= 65536:
        return 2, tk, 2, 2, mp
    return 2, tk, 4, 1, mp


_FC8 = __import__("os").environ.get("TSW7_FC8") == "1"


def w8a8_supported(m, n, k):
    if not (1 <= m <= 16) or k % 256 or k > (12288 if _FC8 else 8192):
        return False
    r, tk, wn, wk, mp = _cfg(m, n, k)
    return (k // 4) % (tk * wk * 8) == 0


def w8a8_decode(x, q, s, out=None, ctas=96):
    m, k = x.shape
    n = q.shape[0]
    if out is None:
        out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    if x.stride(1) != 1:
        x = x.contiguous()
    r, tk, wn, wk, mp = _cfg(m, n, k)
    mp = min(mp, triton.next_power_of_2(m))
    if k > 8192 and ctas == 96:
        ctas = 48  # wq8/fc_bench2.py: 2048x10240 M=8 c48 40 us, c96 66 us (mp 4: LDS 4.5*K bytes)
    block_n = r * (32 // tk) * wn
    grid = (min(ctas, triton.cdiv(n, block_n)), triton.cdiv(m, mp))
    w8a8f_kernel[grid](
        x,
        x.stride(0),
        q.view(torch.int32),
        s,
        out,
        m,
        n,
        k,
        mp,
        r,
        tk,
        wn,
        wk,
        tk * wk,
        num_warps=wn * wk,
    )
    return out


# ---- TSW7_DRAFT_NORM_GEMV=1: DFlash2's _conv_add_rmsnorm_kernel (tokenspeed.runtime.tsw7_walk) merged into the
# w8a8f GEMV that consumes its output (the next conv's kernel_projection, 512 x 2048 W8 at M <= 8): one launch less
# per boundary, bitwise equal to conv_add_rmsnorm -> w8a8_decode (draftnorm/dn_bench.py: 9.3 -> 6.4 us per pair).
# CTA r < M computes norm row r exactly as that kernel's program r (same layout and operations) and quantizes it with
# this file's quantizer into a small int8 scratch; a grid barrier; then every CTA copies the quantized rows into LDS
# (no per-CTA re-quantization) and runs the unchanged w8a8f loop. The grid barrier (gdnchain pattern): counter read
# at entry, CTAs without a norm row arrive at entry, row CTAs arrive after their stores with a no-return atomic, one
# wave per CTA polls with K$-bypassing scalar loads. All CTAs must be co-resident (norm_gemv_supported).
@gluon.jit
def _dn_uniform(x):
    return gl.inline_asm_elementwise(
        "v_readfirstlane_b32 $0, $1", "=s,v", [x], dtype=gl.int32, is_pure=True, pack=1
    )


@gluon.jit
def _dn_opaque(v, PACK: gl.constexpr):
    # Side-effecting move: pins its result (and the loads/conversions behind it) in program order.
    return gl.inline_asm_elementwise(
        "v_mov_b32 $0, $1", "=v,v", [v], dtype=v.dtype, is_pure=False, pack=PACK
    )


@gluon.jit
def _dn_store_wait_barrier(v):
    # This wave's stores reached L2, then s_barrier (not gl.barrier: its fence also waits for the weight loads).
    return gl.inline_asm_elementwise(
        "s_waitcnt_vscnt null, 0x0\n\ts_barrier\n\ts_mov_b32 $0, $1",
        "=s,s",
        [v],
        dtype=gl.int32,
        is_pure=False,
        pack=1,
    )


@gluon.jit
def _dn_arrive(BAR, wid, bar0, add):
    # Wave 0, one lane: no-return atomic add (no wait behind the in-flight weight loads). bar0 is an operand so the
    # entry counter read has returned before this CTA arrives.
    c, e, va, vo = gl.inline_asm_elementwise(
        "s_mov_b32 $0, 0\n"
        "\ts_cmp_lg_u32 $5, 0\n"
        "\ts_cbranch_scc1 .Ldna_done${:uid}\n"
        "\tv_mov_b32 $3, 0\n"
        "\tv_mov_b32 $2, $7\n"
        "\ts_mov_b32 $1, exec_lo\n"
        "\ts_mov_b32 exec_lo, 1\n"
        "\tglobal_atomic_add_u32 $3, $2, $4\n"
        "\ts_mov_b32 exec_lo, $1\n"
        ".Ldna_done${:uid}:",
        "=&s,=&s,=&v,=&v,s,s,v,v,~{scc}",
        [BAR + wid * 0, wid, bar0, add],
        dtype=(gl.int32, gl.int32, gl.int32, gl.int32),
        is_pure=False,
        pack=1,
    )
    return c


@gluon.jit
def _dn_poll(BAR, wid, bar0, negp2, p2):
    # Wave 0 spins until counter - ((bar0 & -P2) + P2) >= 0 (int32 wrap-safe), s_barrier releases the other waves.
    # Returns 0 in an SGPR.
    # Watchdog: s_trap after 2^24 polls (a grid that cannot all be resident fails loudly instead of hanging).
    c, t, wd = gl.inline_asm_elementwise(
        "v_readfirstlane_b32 $1, $5\n"
        "\ts_and_b32 $1, $1, $6\n"
        "\ts_add_u32 $1, $1, $7\n"
        "\ts_mov_b32 $0, 0\n"
        "\ts_mov_b32 $2, 0\n"
        "\ts_cmp_lg_u32 $4, 0\n"
        "\ts_cbranch_scc1 .Ldnp_done${:uid}\n"
        ".Ldnp_poll${:uid}:\n"
        "\ts_load_b32 $0, $3, 0x0 glc dlc\n"
        "\ts_waitcnt lgkmcnt(0)\n"
        "\ts_sub_i32 $0, $0, $1\n"
        "\ts_cmp_lt_i32 $0, 0\n"
        "\ts_cbranch_scc0 .Ldnp_done${:uid}\n"
        "\ts_add_u32 $2, $2, 1\n"
        "\ts_bitcmp1_b32 $2, 24\n"
        "\ts_cbranch_scc0 .Ldnwd_ok${:uid}\n"
        "\ts_trap 2\n"
        ".Ldnwd_ok${:uid}:\n"
        "\ts_sleep 1\n"
        "\ts_branch .Ldnp_poll${:uid}\n"
        ".Ldnp_done${:uid}:\n"
        "\ts_barrier\n"
        "\ts_mov_b32 $0, 0",
        "=&s,=&s,=&s,s,s,v,s,s,~{scc}",
        [BAR + wid * 0, wid, bar0, negp2, p2],
        dtype=(gl.int32, gl.int32, gl.int32),
        is_pure=False,
        pack=1,
    )
    return c


@gluon.jit
def _dn_acquire(v):
    # Drop GL0/GL1/K$ so the scratch written by other CTAs is read from L2.
    return gl.inline_asm_elementwise(
        "buffer_gl0_inv\n\tbuffer_gl1_inv\n\ts_dcache_inv\n\ts_waitcnt lgkmcnt(0)\n\ts_mov_b32 $0, $1",
        "=s,s",
        [v],
        dtype=gl.int32,
        is_pure=False,
        pack=1,
    )


@gluon.jit
def _dn_row_load(
    row,
    XR,
    xrs,
    DL,
    dls_row,
    dls_tap,
    BASE,
    bs_tap,
    RES,
    NWT,
    K: gl.constexpr,
    GROUP_SIZE: gl.constexpr,
    NL: gl.constexpr,
):
    # The inputs of _conv_add_rmsnorm_kernel's program `row` (TAPS = 2) in its layout. Unmasked (a scalar mask
    # becomes a branch per load): the caller clamps `row`; the previous row is clamped to >= 0 and dropped by the tap
    # select at block position 0.
    offs = gl.arange(0, K, NL)
    groups = offs // GROUP_SIZE
    drow = DL + row * dls_row
    b0 = gl.load(BASE + offs)
    d0 = gl.load(drow + groups)
    x0 = gl.load(XR + row * xrs + offs)
    b1 = gl.load(BASE + bs_tap + offs)
    d1 = gl.load(drow + dls_tap + groups)
    xp = gl.load(XR + gl.maximum(row - 1, 0) * xrs + offs)
    r = gl.load(RES + row * K + offs)
    w = gl.load(NWT + offs)
    return b0, d0, x0, b1, d1, xp, r, w


@gluon.jit
def _dn_row(
    row,
    b0,
    d0,
    x0,
    b1,
    d1,
    xp,
    r,
    w,
    K: gl.constexpr,
    EPS: gl.constexpr,
    BLOCK_SIZE: gl.constexpr,
):
    # _conv_add_rmsnorm_kernel's operations in its order: (residual_out row, out row) in fp32.
    position = row % BLOCK_SIZE
    acc = (b0.to(gl.float32) + d0.to(gl.float32)) * x0.to(gl.float32)
    acc = gl.where(
        position >= 1,
        acc + (b1.to(gl.float32) + d1.to(gl.float32)) * xp.to(gl.float32),
        acc,
    )
    x = acc.to(gl.bfloat16).to(gl.float32)
    x += r.to(gl.float32)
    variance = gl.sum(x * x, axis=0) / K
    y = x * gl.rsqrt(variance + EPS)
    return x, y * w.to(gl.float32)


@gluon.jit(do_not_specialize=("M",))
def w8a8f_norm_kernel(
    XN,
    Q,
    S,
    Out,
    M,
    N,
    XR,
    xrs,
    DL,
    dls_row,
    dls_tap,
    BASE,
    bs_tap,
    RES,
    NWT,
    ROUT,
    QX,
    QS,
    BAR,
    K: gl.constexpr,
    MP: gl.constexpr,
    R: gl.constexpr,
    TK: gl.constexpr,
    WN: gl.constexpr,
    WK: gl.constexpr,
    EPS: gl.constexpr,
    BLOCK_SIZE: gl.constexpr,
    GROUP_SIZE: gl.constexpr,
    BAR_P2: gl.constexpr,
):
    G: gl.constexpr = 32
    VW: gl.constexpr = 8
    NW: gl.constexpr = WN * WK
    TR: gl.constexpr = 32 // TK
    L: gl.constexpr = gl.BlockedLayout(
        [MP, R, 1, VW], [1, TR, TK, 1], [1, WN, WK, 1], [3, 2, 1, 0]
    )
    WL: gl.constexpr = gl.SliceLayout(0, L)
    AL: gl.constexpr = gl.SliceLayout(1, L)
    ACL: gl.constexpr = gl.SliceLayout(3, L)
    SAL: gl.constexpr = gl.SliceLayout(1, ACL)
    # _conv_add_rmsnorm_kernel's layout (BLOCK = K, 4 warps) and its [K / 32, 8, 4] view (same element placement).
    NL: gl.constexpr = gl.BlockedLayout([8], [32], [NW], [0])
    NL3: gl.constexpr = gl.BlockedLayout([1, 2, 4], [8, 4, 1], [NW, 1, 1], [2, 1, 0])
    QW: gl.constexpr = gl.BlockedLayout([1, 1, 8], [1, 32, 1], [NW, 1, 1], [2, 1, 0])
    L1: gl.constexpr = gl.BlockedLayout([1], [32], [NW], [0])
    gl.static_assert(NW == 4)
    BLOCK_N: gl.constexpr = R * TR * WN
    KL: gl.constexpr = TK * WK
    KW: gl.constexpr = K // 4
    KG: gl.constexpr = K // G
    BKW: gl.constexpr = KL * VW
    NIT: gl.constexpr = KW // BKW
    pid = gl.program_id(0)
    nprog = gl.num_programs(0)
    ntiles = gl.cdiv(N, BLOCK_N)

    # Counter first (caches were invalidated at kernel entry: dispatch acquire or TSW7_SELFINV), then this CTA's norm
    # row (CTAs without one load row M - 1 and drop it), then the weight tiles, so the norm's vmcnt waits do not
    # cover the DRAM weight loads.
    bar0 = gl.load(BAR)
    nok = pid < M
    nrow = gl.minimum(pid, M - 1)
    b0, d0, x0, b1, d1, xp, rr, wn = _dn_row_load(
        nrow, XR, xrs, DL, dls_row, dls_tap, BASE, bs_tap, RES, NWT, K, GROUP_SIZE, NL
    )
    lane = gl.arange(0, 32 * NW, L1)
    wid = _dn_uniform(lane // 32)
    bar0v = bar0 + wid * 0
    # A launch adds BAR_P2 (a power of two >= the CTA count): 1 per CTA plus BAR_P2 - P from CTA 0.
    add = gl.where(pid == 0, BAR_P2 - nprog + 1, 1) + wid * 0
    if not nok:
        _dn_arrive(BAR, wid, bar0v, add)

    rn = gl.arange(0, BLOCK_N, gl.SliceLayout(1, gl.SliceLayout(2, WL)))
    rl = gl.arange(0, KL, gl.SliceLayout(0, gl.SliceLayout(2, WL)))
    rv = gl.arange(0, VW, gl.SliceLayout(0, gl.SliceLayout(1, WL)))
    qk = rl[None, :, None] * VW + rv[None, None, :]
    sn = gl.arange(0, BLOCK_N, gl.SliceLayout(1, gl.SliceLayout(0, ACL)))
    sl = gl.arange(0, KL, gl.SliceLayout(0, gl.SliceLayout(0, ACL)))
    rows = _dn_opaque(gl.minimum(pid * BLOCK_N + rn, N - 1), 1).to(gl.int64)
    srows = _dn_opaque(gl.minimum(pid * BLOCK_N + sn, N - 1), 1).to(gl.int64)
    q = gl.load(Q + rows[:, None, None] * KW + qk)
    s = gl.load(S + srows[:, None] * KG + sl[None, :])

    if nok:
        xres, y = _dn_row(
            nrow,
            _dn_opaque(b0, 2),
            _dn_opaque(d0, 2),
            _dn_opaque(x0, 2),
            _dn_opaque(b1, 2),
            _dn_opaque(d1, 2),
            _dn_opaque(xp, 2),
            _dn_opaque(rr, 2),
            _dn_opaque(wn, 2),
            K,
            EPS,
            BLOCK_SIZE,
        )
        yb = y.to(gl.bfloat16)
        # w8a8f_kernel's quantizer on this row (same operations): int8 words + per-32 scales into the scratch.
        x3 = gl.convert_layout(gl.reshape(yb, [KG, 8, 4]), NL3).to(gl.float32)
        amax = gl.max(gl.max(gl.abs(x3), 2), 1)
        inv = gl.where(amax > 0, 127.0 / amax, 0.0)
        vq = x3 * inv[:, None, None]
        qv = gl.where(vq >= 0, gl.floor(vq + 0.5), -gl.floor(0.5 - vq)).to(gl.int32)
        b3 = gl.arange(0, 4, gl.SliceLayout(0, gl.SliceLayout(1, NL3)))
        words = gl.sum((qv & 0xFF) << (b3 * 8)[None, None, :], 2)
        g3 = gl.arange(0, KG, gl.SliceLayout(1, gl.SliceLayout(2, NL3)))
        w3 = gl.arange(0, 8, gl.SliceLayout(0, gl.SliceLayout(2, NL3)))
        gl.store(QX + nrow * (KG * 8) + g3[:, None] * 8 + w3[None, :], words)
        gl.store(QS + nrow * KG + g3, amax / 127.0)
        offs = gl.arange(0, K, NL)
        gl.store(ROUT + nrow * K + offs, xres.to(gl.bfloat16))
        gl.store(XN + nrow * K + offs, yb)
    v = _dn_store_wait_barrier(wid)
    if nok:
        _dn_arrive(BAR, wid, bar0v, add)
    v = _dn_acquire(v + _dn_poll(BAR, wid, bar0v, -BAR_P2, BAR_P2))

    a_smem = gl.allocate_shared_memory(
        gl.int32, [NIT, MP, KL, 8], gl.SwizzledSharedLayout(1, 1, 1, [2, 1, 0])
    )
    sa_smem = gl.allocate_shared_memory(
        gl.float32, [NIT, MP, KL], gl.SwizzledSharedLayout(1, 1, 1, [1, 0])
    )
    # Rows >= M repeat row M - 1, as w8a8f_kernel's clamped activation rows do.
    qm = gl.minimum(gl.arange(0, MP, gl.SliceLayout(1, gl.SliceLayout(2, QW))), M - 1)
    qg = gl.arange(0, KL, gl.SliceLayout(0, gl.SliceLayout(2, QW)))
    qw = gl.arange(0, 8, gl.SliceLayout(0, gl.SliceLayout(1, QW)))
    SWL: gl.constexpr = gl.SliceLayout(2, QW)
    sm = gl.minimum(gl.arange(0, MP, gl.SliceLayout(1, SWL)), M - 1)
    sg = gl.arange(0, KL, gl.SliceLayout(0, SWL))
    for c in gl.static_range(NIT):
        a_smem.index(c).store(
            gl.load(
                QX
                + qm[:, None, None] * (KG * 8)
                + (c * KL + qg)[None, :, None] * 8
                + qw[None, None, :]
            )
        )
        sa_smem.index(c).store(gl.load(QS + sm[:, None] * KG + (c * KL + sg)[None, :]))
    gl.barrier()

    for tile in range(pid, ntiles, nprog):
        nrows = gl.minimum((tile + nprog) * BLOCK_N + rn, N - 1).to(gl.int64)
        nsrows = gl.minimum((tile + nprog) * BLOCK_N + sn, N - 1).to(gl.int64)
        acc = gl.zeros([MP, BLOCK_N, KL], gl.float32, ACL)
        for it in range(NIT):
            last = it + 1 == NIT
            kn = (it + 1) % NIT
            pr = gl.where(last, nrows, rows)
            ps = gl.where(last, nsrows, srows)
            q_next = gl.load(Q + pr[:, None, None] * KW + kn * BKW + qk)
            s_next = gl.load(S + ps[:, None] * KG + kn * KL + sl[None, :])
            a = a_smem.index(it).load(AL)
            sa = sa_smem.index(it).load(SAL)
            a4, w4 = gl.broadcast(a[:, None, :, :], q[None, :, :, :])
            d = gl.sum(_dot4(a4, w4), 3)
            acc += d.to(gl.float32) * (sa[:, None, :] * s.to(gl.float32)[None, :, :])
            q = q_next
            s = s_next
        y = gl.sum(acc, 2).to(gl.bfloat16)
        OL: gl.constexpr = gl.SliceLayout(2, ACL)
        om = gl.arange(0, MP, gl.SliceLayout(1, OL))
        on = tile * BLOCK_N + gl.arange(0, BLOCK_N, gl.SliceLayout(0, OL))
        gl.store(
            Out + om[:, None] * N + on[None, :],
            y,
            mask=(om[:, None] < M) & (on[None, :] < N),
        )
        rows = nrows
        srows = nsrows


_DN_STATE: dict = {}


def _dn_state(dev):
    # (counters, word scratch, scale scratch) per device: one monotonic int32 counter per P2 in its own 128-byte line;
    # scratch for M <= 8 rows of K <= 4096. Allocated on the first (eager, warmup) call.
    st = _DN_STATE.get(dev)
    if st is None:
        st = _DN_STATE[dev] = (
            torch.zeros(32 * 32, dtype=torch.int32, device=dev),
            torch.empty(8 * 4096 // 4, dtype=torch.int32, device=dev),
            torch.empty(8 * 4096 // 32, dtype=torch.float32, device=dev),
        )
    return st


def norm_gemv_supported(m, n, k, taps, device):
    """Whether conv_add_rmsnorm_w8a8 takes M = m rows, a [n, k] W8 (group 32) projection and `taps` conv taps."""
    if not (
        1 <= m <= 8 and taps == 2 and k in (2048, 4096) and w8a8_supported(m, n, k)
    ):
        return False
    r, tk, wn, wk, mp = _cfg(m, n, k)
    if wn * wk != 4 or mp != 8:
        return False
    nprog = min(96, triton.cdiv(n, r * (32 // tk) * wn))
    if nprog < m:
        return False
    dev = torch.device(device)
    if dev not in _DN_STATE and torch.cuda.is_current_stream_capturing():
        return False  # state is allocated eagerly; a first call inside a capture keeps the separate kernels
    # Grid barrier: every CTA resident at once. <= 2 of these CTAs (4 waves, <= 192 VGPRs, ~18 KB LDS) per reported
    # unit (WGP on gfx11) always fit.
    return nprog <= 2 * torch.cuda.get_device_properties(dev).multi_processor_count


def conv_add_rmsnorm_w8a8(
    x, delta, base, block_size, group_size, residual, weight, eps, q, s
):
    """tsw7_walk.conv_add_rmsnorm followed by w8a8_decode(out, q, s), in one launch, bitwise equal to the two.

    Args:
        x, delta, base, block_size, group_size, residual, weight, eps: as tsw7_walk.conv_add_rmsnorm (taps = 2,
            delta [m, 2, k / group_size] with unit inner stride, contiguous residual / weight).
        q, s: W8 int8 weights [n, k] and FP16 per-32 scales.

    Returns:
        (projection [m, n] bf16, normed [m, k], conv(x) + residual [m, k]).
    """
    m, k = x.shape
    n = q.shape[0]
    assert norm_gemv_supported(m, n, k, base.shape[0], x.device), (m, n, k)
    assert x.stride(1) == 1 and base.stride(1) == 1 and delta.stride(2) == 1
    assert residual.is_contiguous() and residual.shape == x.shape
    assert delta.shape == (m, 2, k // group_size) and weight.is_contiguous()
    r, tk, wn, wk, mp = _cfg(m, n, k)
    mp = min(mp, triton.next_power_of_2(m))
    nprog = min(96, triton.cdiv(n, r * (32 // tk) * wn))
    p2 = triton.next_power_of_2(nprog)
    bars, qx, qs = _dn_state(x.device)
    xn = torch.empty_like(x)
    rout = torch.empty_like(x)
    out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    w8a8f_norm_kernel[(nprog,)](
        xn,
        q.view(torch.int32),
        s,
        out,
        m,
        n,
        x,
        x.stride(0),
        delta,
        delta.stride(0),
        delta.stride(1),
        base,
        base.stride(0),
        residual,
        weight,
        rout,
        qx,
        qs,
        bars[32 * (p2.bit_length() - 1) :],
        k,
        mp,
        r,
        tk,
        wn,
        wk,
        float(eps),
        block_size,
        group_size,
        p2,
        num_warps=wn * wk,
    )
    return out, xn, rout
