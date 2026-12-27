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

# EXPERIMENT (TSW7_HC3=1; copy of runs/wq8/hc3.py): hyper-connection decode in ONE launch: combine + split-K projection (phase A), grid barrier,
# hc_mix (phase B). See hc2.py for the two-launch form and the math (P = sum_s rs_s * (x~_s . W_s)).
import os

import torch
from tokenspeed_kernel_amd._triton import gl, gluon, triton
from tokenspeed_kernel_amd.ops.gfx120x.moe.route_decode import (
    _dot2,
    _quant_unit,
    _softmax_topk,
)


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


# TSW7_HC3_GS=2: generation counter on its own cache line (SYNC[32]) and s_sleep 1 in the spin, so waiting CTAs stop
# hammering the line the arrival atomics hit (-0.6 us/call at T=8, bitwise identical).
# TSW7_HC3_GS=4: the CTAs past the phase-B tiles (160 of 288) arrive at the barrier and exit instead of waiting
# (bench T=8: 23.3 -> 21.9 us/call, bitwise identical).
_GS = int(os.environ.get("TSW7_HC3_GS", "0"))
# TSW7_HC3_CKRB=512:16: phase-A K chunk x projection rows per CTA. 512:16 halves the PACC atomics (272 CTAs, each
# projection partial gets 4 adds instead of 8) at the same VGPR count (bench T=8 with GS=4: 21.9 -> 21.0 us/call).
_CK, _RB = (int(v) for v in os.environ.get("TSW7_HC3_CKRB", "256:32").split(":"))
# TSW7_HC3_WN: warps per CTA (= phase-B warps along the hidden columns; 2 -> 8-column tiles, twice as many tiles).
_WN = int(os.environ.get("TSW7_HC3_WN", "4"))


@gluon.jit
def _sleep(dep):
    return gl.inline_asm_elementwise(
        "s_sleep 1\n\tv_mov_b32 $0, $1",
        "=v,v",
        [dep],
        dtype=gl.int32,
        is_pure=False,
        pack=1,
    )


@gluon.jit
def _trap(dep):
    return gl.inline_asm_elementwise(
        "s_trap 2\n\tv_mov_b32 $0, $1",
        "=v,v",
        [dep],
        dtype=gl.int32,
        is_pure=False,
        pack=1,
    )


@gluon.jit
def _grid_arrive(SYNC, P):
    # Arrival half of _grid_sync (generation at SYNC[1]): this CTA's stores are in L2 before it counts itself; the last
    # arriver resets the count and releases the waiting CTAs.
    gl.barrier()
    old = gl.atomic_add(SYNC, 1, sem="acq_rel", scope="gpu")
    if old == P - 1:
        gl.atomic_xchg(SYNC, 0, sem="relaxed", scope="gpu")
        gl.atomic_add(SYNC + 1, 1, sem="release", scope="gpu")


@gluon.jit
def _grid_sync(SYNC, P, GOFF: gl.constexpr = 1, SLP: gl.constexpr = False):
    # SYNC[0] = arrival count, SYNC[GOFF] = generation. gl.barrier() is a workgroup acq_rel fence + s_barrier, so every
    # wave's stores are complete (vscnt 0, L2 is the agent coherence point) before thread 0 arrives.
    gl.barrier()
    g0 = gl.atomic_add(SYNC + GOFF, 0, sem="acquire", scope="gpu")
    old = gl.atomic_add(SYNC, 1, sem="acq_rel", scope="gpu")
    if old == P - 1:
        gl.atomic_xchg(SYNC, 0, sem="relaxed", scope="gpu")
        gl.atomic_add(SYNC + GOFF, 1, sem="release", scope="gpu")
    else:
        g = gl.atomic_add(SYNC + GOFF, 0, sem="acquire", scope="gpu")
        ZL: gl.constexpr = gl.BlockedLayout([1], [32], [gl.num_warps()], [0])
        z = gl.zeros([1], gl.int32, ZL)
        it = 0
        while g == g0:
            if SLP:
                z = _sleep(z)
            g = gl.atomic_add(SYNC + GOFF, 0, sem="acquire", scope="gpu")
            # Watchdog (see _wait_count): trap after 2^23 polls instead of hanging.
            it += 1
            if it == 1 << 23:
                z = _trap(z)
    gl.barrier()


@gluon.jit
def _bar_lds(dep):
    # LDS-only workgroup barrier: waits for this wave's LDS ops (not its outstanding global loads), then s_barrier.
    return gl.inline_asm_elementwise(
        "s_waitcnt lgkmcnt(0)\n\ts_barrier\n\tv_mov_b32 $0, $1",
        "=v,v",
        [dep],
        dtype=gl.int32,
        is_pure=False,
        pack=1,
    )


@gluon.jit
def _bar_st(dep):
    # Barrier after this wave's global stores/atomics are acknowledged by L2 (vscnt 0); loads may stay in flight.
    return gl.inline_asm_elementwise(
        "s_waitcnt_vscnt null, 0x0\n\ts_barrier\n\tv_mov_b32 $0, $1",
        "=v,v",
        [dep],
        dtype=gl.int32,
        is_pure=False,
        pack=1,
    )


@gluon.jit
def _inv_l01(dep):
    return gl.inline_asm_elementwise(
        "buffer_gl1_inv\n\tbuffer_gl0_inv\n\tv_mov_b32 $0, $1",
        "=v,v",
        [dep],
        dtype=gl.int32,
        is_pure=False,
        pack=1,
    )


@gluon.jit
def _fadd(ptr, val, mask, base):
    # Native global_atomic_add_f32 (no return) instead of the CAS loop; masked lanes add 0.0 at base.
    p = gl.where(mask, ptr, base).to(gl.int64, bitcast=True)
    v = gl.where(mask, val, 0.0)
    return gl.inline_asm_elementwise(
        "global_atomic_add_f32 $1, $2, off\n\tv_mov_b32 $0, 0",
        "=&v,v,v",
        [p, v],
        dtype=gl.int32,
        is_pure=False,
        pack=1,
    )


@gluon.jit
def _grid_sync2(SYNC, P, g0):
    # Arrival after stores are in L2 (vscnt 0) without waiting for in-flight loads; poll with volatile loads (no
    # atomic-unit serialization); then invalidate L0/GL1 so later loads see other CTAs' L2 data.
    ZL: gl.constexpr = gl.BlockedLayout([1], [32], [gl.num_warps()], [0])
    _bar_st(gl.zeros([1], gl.int32, ZL))
    old = gl.atomic_add(SYNC, 1, sem="relaxed", scope="gpu")
    if old == P - 1:
        gl.atomic_xchg(SYNC, 0, sem="relaxed", scope="gpu")
        gl.atomic_add(SYNC + 1, 1, sem="relaxed", scope="gpu")
    else:
        g = gl.atomic_add(SYNC + 1, 0, sem="relaxed", scope="gpu")
        while g == g0:
            g = gl.atomic_add(SYNC + 1, 0, sem="relaxed", scope="gpu")
    _inv_l01(gl.zeros([1], gl.int32, ZL))


@gluon.jit
def _rcp(x):
    return gl.inline_asm_elementwise(
        "v_rcp_f32 $0, $1", "=v,v", [x], dtype=gl.float32, is_pure=True, pack=1
    )


@gluon.jit
def _exp2(x):
    return gl.inline_asm_elementwise(
        "v_exp_f32 $0, $1", "=v,v", [x], dtype=gl.float32, is_pure=True, pack=1
    )


@gluon.jit
def _sigmoid_fast(z):
    # 1 / (1 + 2^(-z log2 e)) with the hardware approximations (v_exp_f32, v_rcp_f32: ~1 ulp).
    return _rcp(1.0 + _exp2(z * -1.4426950408889634))


@gluon.jit
def _rtc(dummy):
    return gl.inline_asm_elementwise(
        "s_sendmsg_rtn_b64 $0, sendmsg(MSG_RTN_GET_REALTIME)\n\ts_waitcnt lgkmcnt(0)",
        "=s,s",
        [dummy],
        dtype=gl.int64,
        is_pure=False,
        pack=1,
    )


@gluon.jit
def _ts(TSB, pid, k: gl.constexpr, dep):
    # Store the realtime clock (10 ns ticks) at TSB[pid * 8 + k]; dep (int32 [1]) orders it after a value.
    ZL: gl.constexpr = gl.BlockedLayout([1], [32], [gl.num_warps()], [0])
    z = gl.zeros([1], gl.int32, ZL) + dep
    gl.store(TSB + pid * 16 + k + gl.arange(0, 1, ZL), _rtc(z))


@gluon.jit
def _ld_norm3(
    COMB,
    NM,
    SS,
    eps,
    NWT,
    WGS,
    gs,
    gj,
    rows,
    toff,
    H: gl.constexpr,
    HC: gl.constexpr,
    ABL: gl.constexpr = 0,
):
    off = (gs[:, None] * H + gj[None, :])[None, :, :] + rows[:, None, None] * NM + toff
    if ABL == 5:
        return (off.to(gl.float32) * 0.001).to(gl.bfloat16)
    v = gl.load(COMB + off)
    rs = gl.rsqrt(
        gl.load(SS + rows[:, None, None] * HC + gs[:, None][None, :, :]) * (1.0 / H)
        + eps
    )
    w = gl.load(
        NWT + gs[:, None][None, :, :] * WGS + toff + gj[None, :][None, :, :]
    ).to(gl.float32)
    return (v.to(gl.float32) * rs * (1.0 + w)).to(gl.bfloat16)


@gluon.jit
def _uniform(x):
    return gl.inline_asm_elementwise(
        "v_readfirstlane_b32 $0, $1", "=s,v", [x], dtype=gl.int32, is_pure=True, pack=1
    )


@gluon.jit
def _wait_count(CNT, target, wid):
    # Wave 0 of the CTA spins (s_sleep backoff) on K$-bypassing scalar loads until CNT[0] - target >= 0; s_barrier
    # then releases the CTA's other waves. Returns 0 (fold it into a later value to order work after the wait).
    # Watchdog: after 2^24 polls (seconds) the wave executes s_trap, so a grid that cannot all be resident (another
    # queue's kernels holding the slots) fails loudly instead of hanging.
    c = gl.inline_asm_elementwise(
        "v_readfirstlane_b32 $1, $5\n"
        "\ts_mov_b32 $0, 0\n"
        "\ts_mov_b32 $2, 0\n"
        "\ts_cmp_lg_u32 $4, 0\n"
        "\ts_cbranch_scc1 .Lwcdone${:uid}\n"
        ".Lwcpoll${:uid}:\n"
        "\ts_load_b32 $0, $3, 0x0 glc dlc\n"
        "\ts_waitcnt lgkmcnt(0)\n"
        "\ts_sub_i32 $0, $0, $1\n"
        "\ts_cmp_lt_i32 $0, 0\n"
        "\ts_cbranch_scc0 .Lwcdone${:uid}\n"
        "\ts_add_u32 $2, $2, 1\n"
        "\ts_bitcmp1_b32 $2, 24\n"
        "\ts_cbranch_scc0 .Lwcwd_ok${:uid}\n"
        "\ts_trap 2\n"
        ".Lwcwd_ok${:uid}:\n"
        "\ts_sleep 1\n"
        "\ts_branch .Lwcpoll${:uid}\n"
        ".Lwcdone${:uid}:\n"
        "\ts_barrier\n"
        "\ts_mov_b32 $0, 0",
        "=&s,=&s,=&s,s,s,v,~{scc}",
        [CNT + wid * 0, wid, target + wid * 0],
        dtype=(gl.int32, gl.int32, gl.int32),
        is_pure=False,
        pack=1,
    )
    return c[0]


@gluon.jit
def _hc3_route(
    X,
    XB,
    W,
    Out,
    M,
    XW,
    XS,
    CNT,
    IDS,
    WTS,
    rid,
    NPB: gl.constexpr,
    K: gl.constexpr,
    N: gl.constexpr,
    TOPK: gl.constexpr,
    BE: gl.constexpr,
    RENORM: gl.constexpr,
    SCALE: gl.constexpr,
    K32: gl.constexpr,
):
    # TSW7_HC3_ROUTE: route_decode.route() on the hc3 CTAs without a phase-B tile (rid = pid - ntiles). CTA rid < N/4
    # computes the logits of experts 4 rid .. 4 rid + 3, the next M * NU CTAs quantize x (`mixed`) to the A8 MoE
    # layout. Both wait until the NPB phase-B CTAs counted their `mixed` stores in CNT[0]; the last of them to arrive
    # at CNT[32] resets both counters and runs the softmax top-k. Logits are bitwise those of route_kernel: the K
    # split (TK lanes x WK warps, VW words per lane per step, the same 4 steps) and so every per-logit sum and its
    # reduction tree are route_kernel's; only the other 2 warps split the 8 rows instead of the experts, so each x
    # value is read once per CTA (route_kernel's layout reads x twice: ~0.7 us more here, where x comes from L2).
    # The router CTAs do no work while phase B runs: they only prefetch the router weights, then wait. An earlier
    # version first ran the body once masked (instruction-cache warm-up, ~0.5 us/layer faster). With that pass
    # computing beside phase B, one phase-B CTA in about 17k-43k launches read wrong activations for its first row
    # chunk from LDS (16 `mixed` columns wrong, one row NaN; tools/w7900d/bench/hc3_route_stress.py with FLUSH=192).
    # The mechanism is not explained; idle router CTAs only avoid it (0 in 2.4M launches of the same test).
    MP: gl.constexpr = 8
    R: gl.constexpr = 4
    VW: gl.constexpr = 4
    TK: gl.constexpr = 32
    WK: gl.constexpr = 2
    WM: gl.constexpr = 2
    NW: gl.constexpr = WM * WK
    gl.static_assert(gl.num_warps() == NW)
    L: gl.constexpr = gl.BlockedLayout(
        [MP // WM, R, 1, VW], [1, 1, TK, 1], [WM, 1, WK, 1], [3, 2, 1, 0]
    )
    WL: gl.constexpr = gl.SliceLayout(0, L)
    AL: gl.constexpr = gl.SliceLayout(1, L)
    ACL: gl.constexpr = gl.SliceLayout(3, L)
    OL: gl.constexpr = gl.SliceLayout(2, ACL)
    BLOCK_N: gl.constexpr = R
    KL: gl.constexpr = TK * WK
    KW: gl.constexpr = K // 2
    BKW: gl.constexpr = KL * VW
    gl.static_assert(KW == 4 * BKW)
    NRT: gl.constexpr = N // BLOCK_N
    NU: gl.constexpr = (K // 32 + 31) // 32
    ZL: gl.constexpr = gl.BlockedLayout([1], [32], [NW], [0])
    wid = _uniform(gl.arange(0, 32 * NW, ZL) // 32)
    nq = M * NU
    if rid < NRT + nq:
        isg = rid < NRT
        # Router weights first: they stream from DRAM while phase B runs (quantization CTAs load none).
        rn = gl.arange(0, BLOCK_N, gl.SliceLayout(1, gl.SliceLayout(2, WL)))
        rl = gl.arange(0, KL, gl.SliceLayout(0, gl.SliceLayout(2, WL)))
        rv = gl.arange(0, VW, gl.SliceLayout(0, gl.SliceLayout(1, WL)))
        wr = gl.minimum(rid * BLOCK_N + rn, N - 1)
        wp = W + wr[:, None, None] * KW + rl[None, :, None] * VW + rv[None, None, :]
        wm = (rn < BLOCK_N)[:, None, None] & isg
        w0 = gl.load(wp, mask=wm, other=0)
        w1 = gl.load(wp + BKW, mask=wm, other=0)
        w2 = gl.load(wp + 2 * BKW, mask=wm, other=0)
        w3 = gl.load(wp + 3 * BKW, mask=wm, other=0)
        am = gl.minimum(
            gl.arange(0, MP, gl.SliceLayout(1, gl.SliceLayout(2, AL))), M - 1
        )
        al = gl.arange(0, KL, gl.SliceLayout(0, gl.SliceLayout(2, AL)))
        av = gl.arange(0, VW, gl.SliceLayout(0, gl.SliceLayout(1, AL)))
        xoff = am[:, None, None] * KW + al[None, :, None] * VW + av[None, None, :]
        # One pass (the opaque trip count keeps the code as validated; see above for why there is no warm pass).
        npass = 1 + (rid >> 30)
        for ps in range(npass):
            live = ps + 1 == npass
            if live:
                c = _wait_count(CNT, NPB, wid)
                _inv_l01(gl.zeros([1], gl.int32, ZL) + c)
            if isg:
                xo = xoff * live.to(gl.int32)
                acc = gl.zeros([MP, BLOCK_N, KL], gl.float32, ACL)
                a0 = gl.load(X + xo)
                a1 = gl.load(X + xo + BKW)
                a4, w4 = gl.broadcast(a0[:, None, :, :], w0[None, :, :, :])
                acc += gl.sum(_dot2(a4, w4), 3)
                a2 = gl.load(X + xo + 2 * BKW)
                a4, w4 = gl.broadcast(a1[:, None, :, :], w1[None, :, :, :])
                acc += gl.sum(_dot2(a4, w4), 3)
                a3 = gl.load(X + xo + 3 * BKW)
                a4, w4 = gl.broadcast(a2[:, None, :, :], w2[None, :, :, :])
                acc += gl.sum(_dot2(a4, w4), 3)
                a4, w4 = gl.broadcast(a3[:, None, :, :], w3[None, :, :, :])
                acc += gl.sum(_dot2(a4, w4), 3)
                y = gl.sum(acc, 2).to(gl.bfloat16)
                om = gl.arange(0, MP, gl.SliceLayout(1, OL))
                on = rid * BLOCK_N + gl.arange(0, BLOCK_N, gl.SliceLayout(0, OL))
                gl.store(
                    Out + om[:, None] * N + on[None, :],
                    y,
                    mask=(om[:, None] < M) & (on[None, :] < N) & live,
                )
            else:
                if live:
                    u = rid - NRT
                    _quant_unit(
                        XB, K, XW, K // 4, XS, K // 32, u // NU, (u % NU) * 32, K
                    )
            last = True
            if live:
                gl.barrier()
                old = gl.atomic_add(CNT + 32, 1, sem="acq_rel", scope="gpu")
                last = old == NRT + nq - 1
                if last:
                    gl.atomic_xchg(CNT + 32, 0, sem="relaxed", scope="gpu")
                    gl.atomic_xchg(CNT, 0, sem="relaxed", scope="gpu")
                    _inv_l01(gl.zeros([1], gl.int32, ZL))
            if last:
                _softmax_topk(
                    Out, M, N, IDS, WTS, live, MP, TOPK, BE, RENORM, SCALE, 0, K32
                )


@gluon.jit
def hc3_kernel(
    RES,
    BO,
    INJ,
    NWT,
    WGS,
    PQ,
    PS,
    UQ,
    US,
    COMB,
    PACC,
    SS,
    ZBUF,
    NZ,
    SYNC,
    OUT,
    INJO,
    T,
    eps,
    scale,
    NP: gl.constexpr,
    H: gl.constexpr,
    HC: gl.constexpr,
    CK: gl.constexpr,
    RB: gl.constexpr,
    MP: gl.constexpr,
    NKC: gl.constexpr,
    LOWRANK: gl.constexpr,
    MC: gl.constexpr,
    R: gl.constexpr,
    WN: gl.constexpr,
    ZB: gl.constexpr,
    ABL: gl.constexpr = 0,
    FAST: gl.constexpr = False,
    TSB=None,
    TSE: gl.constexpr = False,
    BLATE: gl.constexpr = False,
    LB: gl.constexpr = 0,
    DP: gl.constexpr = False,
    GS: gl.constexpr = 0,
    TMK=None,
    HAS_TMK: gl.constexpr = False,
    OUT2=None,
    O2S=0,
    HAS_OUT2: gl.constexpr = False,
    RT: gl.constexpr = False,
    RX=None,
    RW=None,
    RLG=None,
    RXW=None,
    RXS=None,
    RCNT=None,
    RIDS=None,
    RWTS=None,
    RN: gl.constexpr = 256,
    RTOPK: gl.constexpr = 8,
    RBE: gl.constexpr = 256,
    RRENORM: gl.constexpr = True,
    RSCALE: gl.constexpr = 1.0,
    RK32: gl.constexpr = True,
):
    # One launch: phase A (combine + split-K projection partials, atomics into PACC/SS of this call's buffer; zero the
    # other parity's buffer ZBUF), grid barrier, phase B (hc_mix tile pid with P = bf16(sum_s rs_s PACC_s) and
    # normalized recomputed from COMB). B's up weights are loaded before phase A so their DRAM latency overlaps it.
    # RT (TSW7_HC3_ROUTE, GS=4 only): the CTAs without a phase-B tile then run the MoE router on `mixed` (_hc3_route).
    pid = gl.program_id(0)
    nprog = gl.num_programs(0)
    TALL = T  # the router covers every row, like route() on the whole `mixed`
    if HAS_TMK:
        # TSW7_HC3_TM: rows past the kept prefix (TSW7_DCONF) are never accepted -> both phases skip them.
        kt = gl.load(TMK)
        for _i in gl.static_range(1, 8):
            kt += gl.load(TMK + _i)
        T = gl.maximum(gl.minimum(kt, T), 1)
    if TSE:
        _ts(TSB, pid, 0, 0)
    if ((LB & 4) != 0) | DP:
        g0 = gl.load(SYNC + (32 if GS == 2 else 1), volatile=True)
    if DP:
        # Device parity: PACC is the base of [2, NZ]; this launch accumulates into half g0 & 1, zeroes the other.
        par = g0 & 1
        BASE = PACC
        PACC = BASE + par * NZ
        SS = PACC + 8 * HC * NP
        ZBUF = BASE + (1 - par) * NZ
    M = T
    NM = HC * H
    HAS_INJ: gl.constexpr = True
    PF: gl.constexpr = True
    VW: gl.constexpr = 8
    TK: gl.constexpr = LOWRANK // 32  # one 32-value group per lane
    TR: gl.constexpr = 32 // TK
    KW: gl.constexpr = LOWRANK // 4
    KG: gl.constexpr = LOWRANK // 32
    L: gl.constexpr = gl.BlockedLayout(
        [MC, HC, R, 1, VW], [1, 1, TR, TK, 1], [1, 1, WN, 1, 1], [4, 3, 2, 1, 0]
    )
    WL: gl.constexpr = gl.SliceLayout(0, L)  # [HC, HB, TK, VW]
    AL: gl.constexpr = gl.SliceLayout(1, gl.SliceLayout(2, L))  # [MP, TK, VW]
    ACL: gl.constexpr = gl.SliceLayout(4, L)  # [MP, HC, HB, TK]
    SWL: gl.constexpr = gl.SliceLayout(0, ACL)  # [HC, HB, TK]
    SAL: gl.constexpr = gl.SliceLayout(1, gl.SliceLayout(2, ACL))  # [MP, TK]
    GL: gl.constexpr = gl.SliceLayout(3, ACL)  # [MP, HC, HB]
    HB: gl.constexpr = R * TR * WN
    ntiles: gl.constexpr = H // HB

    # Weight rows of tile t: s * H + t * HB + j.
    ws_ = gl.arange(0, HC, gl.SliceLayout(1, gl.SliceLayout(2, gl.SliceLayout(3, WL))))
    wj = gl.arange(0, HB, gl.SliceLayout(0, gl.SliceLayout(2, gl.SliceLayout(3, WL))))
    wk = gl.arange(0, TK, gl.SliceLayout(0, gl.SliceLayout(1, gl.SliceLayout(3, WL))))
    wv = gl.arange(0, VW, gl.SliceLayout(0, gl.SliceLayout(1, gl.SliceLayout(2, WL))))
    wrow = ws_[:, None] * H + wj[None, :]  # [HC, HB]
    woff = (
        (wrow * KW)[:, :, None, None]
        + wk[None, None, :, None] * VW
        + wv[None, None, None, :]
    )
    ss_ = gl.arange(0, HC, gl.SliceLayout(1, gl.SliceLayout(2, SWL)))
    sj = gl.arange(0, HB, gl.SliceLayout(0, gl.SliceLayout(2, SWL)))
    sk = gl.arange(0, TK, gl.SliceLayout(0, gl.SliceLayout(1, SWL)))
    soff = ((ss_[:, None] * H + sj[None, :]) * KG)[:, :, None] + sk[None, None, :]

    if not BLATE:
        q = gl.load(UQ + gl.minimum(pid, ntiles - 1) * HB * KW + woff)
        s = gl.load(US + gl.minimum(pid, ntiles - 1) * HB * KG + soff)
    # ================= phase A =================
    NWA: gl.constexpr = gl.num_warps()
    KA: gl.constexpr = HC * H
    KWA: gl.constexpr = KA // 4
    KGA: gl.constexpr = KA // 32
    GA: gl.constexpr = CK // 32  # groups per chunk (one lane each)
    RLA: gl.constexpr = 32 // GA  # lanes along rows
    RA: gl.constexpr = RB // (RLA * NWA)
    akc = pid % NKC
    anb = pid // NKC
    sa_ = akc // (H // CK)
    ah0 = (akc % (H // CK)) * CK
    # ---- weights first (DRAM latency): rows anb*RB + [0, RB), KA awords akc*CK/4 + [0, CK/4)
    LA: gl.constexpr = gl.BlockedLayout(
        [MP, RA, 1, 8], [1, RLA, GA, 1], [1, NWA, 1, 1], [3, 2, 1, 0]
    )
    WLA: gl.constexpr = gl.SliceLayout(0, LA)
    ALA: gl.constexpr = gl.SliceLayout(1, LA)
    ACLA: gl.constexpr = gl.SliceLayout(3, LA)
    SWLA: gl.constexpr = gl.SliceLayout(0, ACLA)
    SALA: gl.constexpr = gl.SliceLayout(1, ACLA)
    arn = gl.arange(0, RB, gl.SliceLayout(1, gl.SliceLayout(2, WLA)))
    arg = gl.arange(0, GA, gl.SliceLayout(0, gl.SliceLayout(2, WLA)))
    arv = gl.arange(0, 8, gl.SliceLayout(0, gl.SliceLayout(1, WLA)))
    awrow = gl.minimum(anb * RB + arn, NP - 1)
    aq = gl.load(
        PQ
        + (awrow * KWA + akc * (CK // 4))[:, None, None]
        + arg[None, :, None] * 8
        + arv[None, None, :]
    )
    asn = gl.arange(0, RB, gl.SliceLayout(1, SWLA))
    asg = gl.arange(0, GA, gl.SliceLayout(0, SWLA))
    asrow = gl.minimum(anb * RB + asn, NP - 1)
    asw = gl.load(PS + (asrow * KGA + akc * GA)[:, None] + asg[None, :]).to(gl.float32)
    # ---- combine + per-32 int8 quantization of ax~ = combined * (1 + w): one (row, group) per thread
    QLA: gl.constexpr = gl.BlockedLayout(
        [1, 1, 8, 4], [32 // GA, GA, 1, 1], [NWA, 1, 1, 1], [3, 2, 1, 0]
    )
    axm = gl.arange(0, MP, gl.SliceLayout(1, gl.SliceLayout(2, gl.SliceLayout(3, QLA))))
    axg = gl.arange(0, GA, gl.SliceLayout(0, gl.SliceLayout(2, gl.SliceLayout(3, QLA))))
    axw = gl.arange(0, 8, gl.SliceLayout(0, gl.SliceLayout(1, gl.SliceLayout(3, QLA))))
    axb = gl.arange(0, 4, gl.SliceLayout(0, gl.SliceLayout(1, gl.SliceLayout(2, QLA))))
    atm = gl.minimum(axm, T - 1)
    acol = (
        ah0
        + axg[None, :, None, None] * 32
        + axw[None, None, :, None] * 4
        + axb[None, None, None, :]
    )
    ares = gl.load(RES + atm[:, None, None, None] * KA + sa_ * H + acol).to(gl.float32)
    abo = gl.load(BO + atm[:, None, None, None] * H + acol).to(gl.float32)
    alg = gl.load(INJ + atm * HC + sa_).to(gl.float32)
    awv = gl.load(NWT + sa_ * WGS + acol).to(gl.float32)
    if BLATE:
        q = gl.load(UQ + gl.minimum(pid, ntiles - 1) * HB * KW + woff)
        s = gl.load(US + gl.minimum(pid, ntiles - 1) * HB * KG + soff)
    agate2 = 2.0 / (1.0 + gl.exp(-alg))
    ac = (ares + abo * agate2[:, None, None, None]).to(gl.bfloat16)
    acf = ac.to(gl.float32)
    if TSE:
        _ts(TSB, pid, 8, gl.sum(gl.sum(gl.sum(gl.sum(acf, 3), 2), 1), 0).to(gl.int32))
    armask = (axm < T)[:, None, None, None] & (acol >= 0)
    if anb == 0:
        gl.store(COMB + atm[:, None, None, None] * KA + sa_ * H + acol, ac, mask=armask)
        asq = gl.sum(gl.sum(gl.sum(acf * acf, 3), 2), 1)  # [MP]
        SQLA: gl.constexpr = gl.BlockedLayout([1], [32], [NWA], [0])
        asq1 = gl.convert_layout(asq, SQLA)
        at1 = gl.arange(0, MP, SQLA)
        if (
            True
        ):  # SQLA replicates the 8 values over 128 threads: only the masked atomic is duplicate-safe
            gl.atomic_add(
                SS + at1 * HC + sa_, asq1, mask=at1 < T, sem="relaxed", scope="gpu"
            )
    ax = acf * (1.0 + awv)
    aamax = gl.max(gl.max(gl.abs(ax), 3), 2)
    ainv = gl.where(aamax > 0, gl.fdiv(gl.full_like(aamax, 127.0), aamax), 0.0)
    av = ax * ainv[:, :, None, None]
    aqv = gl.where(av >= 0, gl.floor(av + 0.5), -gl.floor(0.5 - av)).to(gl.int32)
    awords = gl.sum((aqv & 0xFF) << (axb * 8)[None, None, None, :], 3)
    aa_smem = gl.allocate_shared_memory(
        gl.int32, [MP, GA, 8], gl.SwizzledSharedLayout(1, 1, 1, [2, 1, 0])
    )
    asa_smem = gl.allocate_shared_memory(
        gl.float32, [MP, GA], gl.SwizzledSharedLayout(1, 1, 1, [1, 0])
    )
    aa_smem.store(awords)
    asa_smem.store(aamax * (1.0 / 127.0))
    if (LB & 2) != 0:
        _bar_lds(gl.zeros([1], gl.int32, gl.BlockedLayout([1], [32], [NWA], [0])))
    else:
        gl.barrier()
    aa = aa_smem.load(ALA)
    asa = asa_smem.load(SALA)
    if TSE:
        _ts(TSB, pid, 9, gl.sum(gl.sum(gl.sum(aa, 2), 1), 0))
    aa4, aw4 = gl.broadcast(aa[:, None, :, :], aq[None, :, :, :])
    ad = gl.sum(_dot4(aa4, aw4), 3).to(gl.float32)  # [MP, RB, GA]
    apart = gl.sum(ad * (asa[:, None, :] * asw[None, :, :]), 2)  # [MP, RB]
    if TSE:
        _ts(TSB, pid, 10, gl.sum(gl.sum(apart, 1), 0).to(gl.int32))
    PLA: gl.constexpr = gl.BlockedLayout(
        [1, (MP * RB) // (32 * NWA)],
        [MP // NWA if MP >= NWA else 1, 32 // (MP // NWA if MP >= NWA else 1)],
        [NWA if MP >= NWA else 1, 1 if MP >= NWA else NWA],
        [1, 0],
    )
    ap1 = gl.convert_layout(apart, PLA)
    apm = gl.arange(0, MP, gl.SliceLayout(1, PLA))
    apn = anb * RB + gl.arange(0, RB, gl.SliceLayout(0, PLA))
    if (LB & 1) != 0:
        _fadd(
            PACC + (apm[:, None] * HC + sa_) * NP + apn[None, :],
            ap1,
            (apm[:, None] < T) & (apn[None, :] < NP),
            PACC,
        )
    else:
        gl.atomic_add(
            PACC + (apm[:, None] * HC + sa_) * NP + apn[None, :],
            ap1,
            mask=(apm[:, None] < T) & (apn[None, :] < NP),
            sem="relaxed",
            scope="gpu",
        )
    # zero the other parity's PACC/SS (flat, NZ floats)
    ZL: gl.constexpr = gl.BlockedLayout([1], [32], [gl.num_warps()], [0])
    zi = pid * ZB + gl.arange(0, ZB, ZL)
    gl.store(ZBUF + zi, gl.zeros([ZB], gl.float32, ZL), mask=zi < NZ)
    if TSE:
        _ts(TSB, pid, 1, gl.sum(gl.sum(ap1, 1), 0).to(gl.int32))
    if ABL != 3:
        if (LB & 4) != 0:
            _grid_sync2(SYNC, nprog, g0)
        elif (GS == 4) & (pid >= ntiles):
            # TSW7_HC3_GS=4: a CTA without a phase-B tile only arrives; it does not wait for the others.
            _grid_arrive(SYNC, nprog)
            if RT:
                _hc3_route(
                    RX,
                    OUT,
                    RW,
                    RLG,
                    TALL,
                    RXW,
                    RXS,
                    RCNT,
                    RIDS,
                    RWTS,
                    pid - ntiles,
                    ntiles,
                    H,
                    RN,
                    RTOPK,
                    RBE,
                    RRENORM,
                    RSCALE,
                    RK32,
                )
            return
        else:
            _grid_sync(SYNC, nprog, 32 if GS == 2 else 1, GS == 2)
    if TSE:
        _ts(TSB, pid, 2, 0)
    # ================= phase B =================
    if (pid < ntiles) & (ABL != 1):
        # Activations: silu(scale * projected) rounded to BF16, quantized per 32 into LDS (one group per lane),
        # in chunks of MC rows so the GEMM below keeps only one chunk of activations in registers.
        NMC: gl.constexpr = MP // MC
        QL: gl.constexpr = gl.BlockedLayout(
            [1, 1, 8, 4], [32 // TK, TK, 1, 1], [WN, 1, 1, 1], [3, 2, 1, 0]
        )
        xm = gl.arange(
            0, MP, gl.SliceLayout(1, gl.SliceLayout(2, gl.SliceLayout(3, QL)))
        )
        xg = gl.arange(
            0, KG, gl.SliceLayout(0, gl.SliceLayout(2, gl.SliceLayout(3, QL)))
        )
        xw = gl.arange(
            0, 8, gl.SliceLayout(0, gl.SliceLayout(1, gl.SliceLayout(3, QL)))
        )
        xb = gl.arange(
            0, 4, gl.SliceLayout(0, gl.SliceLayout(1, gl.SliceLayout(2, QL)))
        )
        a_flat = gl.allocate_shared_memory(
            gl.int32, [MP, KG, 8], gl.SwizzledSharedLayout(1, 1, 1, [2, 1, 0])
        )
        sa_flat = gl.allocate_shared_memory(
            gl.float32, [MP, KG], gl.SwizzledSharedLayout(1, 1, 1, [1, 0])
        )
        nmc = (M + MC - 1) // MC
        mrow = gl.minimum(xm, M - 1)
        xj = (
            xg[None, :, None, None] * 32
            + xw[None, None, :, None] * 4
            + xb[None, None, None, :]
        )
        xacc = gl.zeros([MP, KG, 8, 4], gl.float32, QL)
        if ABL != 4:
            for s_ in gl.static_range(HC):
                rss = gl.rsqrt(gl.load(SS + mrow * HC + s_) * (1.0 / H) + eps)
                xacc += (
                    gl.load(PACC + (mrow * HC + s_)[:, None, None, None] * NP + xj)
                    * rss[:, None, None, None]
                )
        else:
            xacc += xj.to(gl.float32) * 0.01
        x = xacc.to(gl.bfloat16).to(gl.float32) * scale
        if FAST:
            x = (x * _sigmoid_fast(x)).to(gl.bfloat16).to(gl.float32)
        else:
            x = gl.fdiv(x, 1.0 + gl.exp(-x)).to(gl.bfloat16).to(gl.float32)
        amax = gl.max(gl.max(gl.abs(x), 3), 2)
        inv = gl.where(amax > 0, gl.fdiv(gl.full_like(amax, 127.0), amax), 0.0)
        v = x * inv[:, :, None, None]
        qv = gl.where(v >= 0, gl.floor(v + 0.5), -gl.floor(0.5 - v)).to(gl.int32)
        words = gl.sum((qv & 0xFF) << (xb * 8)[None, None, None, :], 3)
        a_flat.store(words)
        sa_flat.store(amax * (1.0 / 127.0))
        a_smem = a_flat.reinterpret(
            gl.int32, [NMC, MC, KG, 8], gl.SwizzledSharedLayout(1, 1, 1, [2, 1, 0])
        )
        sa_smem = sa_flat.reinterpret(
            gl.float32, [NMC, MC, KG], gl.SwizzledSharedLayout(1, 1, 1, [1, 0])
        )
        if HAS_INJ:
            if pid == 0:
                IL: gl.constexpr = gl.BlockedLayout(
                    [1, 1], [32 // HC, HC], [WN, 1], [1, 0]
                )
                im = gl.arange(0, MP, gl.SliceLayout(1, IL))
                ic = gl.arange(0, HC, gl.SliceLayout(0, IL))
                imr = gl.minimum(im, M - 1)
                iacc = gl.zeros([MP, HC], gl.float32, IL)
                for s_ in gl.static_range(HC):
                    rsi = gl.rsqrt(gl.load(SS + imr * HC + s_) * (1.0 / H) + eps)
                    iacc += (
                        gl.load(
                            PACC + (imr * HC + s_)[:, None] * NP + LOWRANK + ic[None, :]
                        )
                        * rsi[:, None]
                    )
                inj = iacc.to(gl.bfloat16).to(gl.float32)
                gl.store(
                    INJO + im[:, None] * HC + ic[None, :],
                    (inj * scale).to(gl.bfloat16),
                    mask=im[:, None] < M,
                )
        gl.barrier()
        if TSE:
            _ts(TSB, pid, 3, 0)

        # Normalized stream values and outputs of a tile: [MC, HC, HB] at s * H + t * HB + j.
        gm = gl.arange(0, MC, gl.SliceLayout(1, gl.SliceLayout(2, GL)))
        gs = gl.arange(0, HC, gl.SliceLayout(1, gl.SliceLayout(0, GL)))
        gj = gl.arange(0, HB, gl.SliceLayout(0, gl.SliceLayout(0, GL)))
        OL: gl.constexpr = gl.SliceLayout(1, GL)
        om = gl.arange(0, MC, gl.SliceLayout(1, OL))
        oj = gl.arange(0, HB, gl.SliceLayout(0, OL))
        norm = _ld_norm3(
            COMB,
            NM,
            SS,
            eps,
            NWT,
            WGS,
            gs,
            gj,
            gl.minimum(gm, M - 1),
            pid * HB,
            H,
            HC,
            ABL,
        )
        for tile in range(pid, ntiles, nprog):
            nt = gl.minimum(tile + nprog, ntiles - 1)
            if not PF:
                q = gl.load(UQ + tile * HB * KW + woff)
                s = gl.load(US + tile * HB * KG + soff)
            sw = s.to(gl.float32)[None, :, :, :]
            if NMC == 1:
                # Next tile's normalized values first, then its weights: loads retire in order.
                norm_next = _ld_norm3(
                    COMB,
                    NM,
                    SS,
                    eps,
                    NWT,
                    WGS,
                    gs,
                    gj,
                    gl.minimum(gm, M - 1),
                    nt * HB,
                    H,
                    HC,
                )
                a = a_smem.index(0).load(AL)
                sa = sa_smem.index(0).load(SAL)
                a5, w5 = gl.broadcast(a[:, None, None, :, :], q[None, :, :, :, :])
                d = gl.sum(_dot4(a5, w5), 4).to(gl.float32)
                gate = (
                    gl.sum(d * (sa[:, None, None, :] * sw), 3)
                    .to(gl.bfloat16)
                    .to(gl.float32)
                )
                if FAST:
                    mixed = gl.sum(norm.to(gl.float32) * _sigmoid_fast(gate), 1) * (
                        1.0 / HC
                    )
                else:
                    mixed = gl.sum(
                        gl.fdiv(norm.to(gl.float32), 1.0 + gl.exp(-gate)), 1
                    ) * (1.0 / HC)
                gl.store(
                    OUT + om[:, None] * H + tile * HB + oj[None, :],
                    mixed.to(gl.bfloat16),
                    mask=om[:, None] < M,
                )
                if HAS_OUT2:
                    # TSW7_TAP_HC3: the same rows into the drafter's tap block (row stride O2S).
                    gl.store(
                        OUT2 + om[:, None] * O2S + tile * HB + oj[None, :],
                        mixed.to(gl.bfloat16),
                        mask=om[:, None] < M,
                    )
                norm = norm_next
            else:
                for c in range(0, nmc):
                    m0 = c * MC
                    # Prefetch the next chunk's (or next tile's first chunk's) normalized values.
                    last = c + 1 == nmc
                    pm = gl.where(last, 0, m0 + MC)
                    pt = gl.where(last, nt, tile)
                    norm_next = _ld_norm3(
                        COMB,
                        NM,
                        SS,
                        eps,
                        NWT,
                        WGS,
                        gs,
                        gj,
                        gl.minimum(pm + gm, M - 1),
                        pt * HB,
                        H,
                        HC,
                        ABL,
                    )
                    a = a_smem.index(c).load(AL)
                    sa = sa_smem.index(c).load(SAL)
                    a5, w5 = gl.broadcast(a[:, None, None, :, :], q[None, :, :, :, :])
                    d = gl.sum(_dot4(a5, w5), 4).to(gl.float32)  # [MC, HC, HB, TK]
                    gate = (
                        gl.sum(d * (sa[:, None, None, :] * sw), 3)
                        .to(gl.bfloat16)
                        .to(gl.float32)
                    )  # [MC, HC, HB]
                    if FAST:
                        mixed = gl.sum(norm.to(gl.float32) * _sigmoid_fast(gate), 1) * (
                            1.0 / HC
                        )
                    else:
                        mixed = gl.sum(
                            gl.fdiv(norm.to(gl.float32), 1.0 + gl.exp(-gate)), 1
                        ) * (
                            1.0 / HC
                        )  # [MC, HB]
                    orow = m0 + om
                    gl.store(
                        OUT + orow[:, None] * H + tile * HB + oj[None, :],
                        mixed.to(gl.bfloat16),
                        mask=orow[:, None] < M,
                    )
                    if HAS_OUT2:
                        gl.store(
                            OUT2 + orow[:, None] * O2S + tile * HB + oj[None, :],
                            mixed.to(gl.bfloat16),
                            mask=orow[:, None] < M,
                        )
                    norm = norm_next
                    if TSE:
                        _ts(TSB, pid, 4 + c, gl.sum(gl.sum(mixed, 1), 0).to(gl.int32))
        if RT:
            # This CTA's `mixed` stores are in L2 (vscnt 0 in every wave), then it counts itself (no-return atomic).
            _bar_st(gl.zeros([1], gl.int32, gl.BlockedLayout([1], [32], [WN], [0])))
            gl.atomic_add(RCNT, 1, sem="relaxed", scope="gpu")


_BUF = {}
_GSOK = {}
# Every hc3 launch compiles in CU mode (a workgroup's waves stay on one CU). In WGP mode a phase-B CTA rarely reads
# wrong first-chunk activations (about 2 in 30M launches under tools/w7900d/bench/hc3_route_stress.py with a 192 MiB
# flush between launches; ~100x more often with co-resident router CTAs computing beside phase B); CU mode removed
# it in the amplified test. Mechanism not explained. TSW7_HC3_WGP=1 restores WGP mode.
_MODE = {} if os.environ.get("TSW7_HC3_WGP") == "1" else {"wgp_cu_mode": "cu"}
_PAR = [0]


def hc3_reset_parity():
    _PAR[0] = 0


def _bufs(device, hc, np_):
    key = (str(device), hc, np_)
    b = _BUF.get(key)
    if b is None:
        n = 8 * hc * np_ + 8 * hc
        b = (
            torch.zeros((2, n), dtype=torch.float32, device=device),
            torch.zeros((64,), dtype=torch.int32, device=device),
            n,
        )
        _BUF[key] = b
    return b


def hc3(
    block_output,
    residual,
    inject_logits,
    norm_w,
    eps,
    proj_q,
    proj_s,
    up_q,
    up_s,
    scale,
    lowrank,
    hc,
    hidden,
    ck=None,
    rb=None,
    parity=None,
    abl=0,
    fast=False,
    tsb=None,
    blate=False,
    lb=0,
    dp=False,
    gs=None,
    tm=None,
    outs=None,
    out2=None,
    route=None,
):
    """Fused combine + projection + mix. Returns (mixed [T, hidden], combined [T, hc*hidden], inject [T, hc]).
    Buffer parity alternates per call; both parity buffers must be zero at the start of a call sequence.
    route (TSW7_HC3_ROUTE): (router weight [E, hidden] bf16, top_k, renormalize, scale); the same launch then also
    runs moe/route_decode.route() on `mixed` and the call returns (mixed, combined, inject, routed) with routed =
    (logits, weights, ids, (xw, xs)) as route() returns them, or None when the merged launch does not apply (the
    caller then runs route() itself).
    """
    t = residual.shape[0]
    np_ = proj_q.shape[0]
    assert t <= 8
    ck = _CK if ck is None else ck
    rb = _RB if rb is None else rb
    buf, sync, n = _bufs(residual.device, hc, np_)
    par = _PAR[0] if parity is None else parity
    _PAR[0] ^= 1
    pacc = buf if dp else buf[par]
    ss = pacc[8 * hc * np_ :] if not dp else buf
    zbuf = buf[par ^ 1] if not dp else buf
    if outs is not None:
        # Persistent, zero-initialised outputs: rows past the kept prefix (tm) are never written and must stay
        # finite for later kernels that mix rows (e.g. GDN verify WMMA tiles over all window rows).
        mixed, comb, inj = outs
    else:
        comb = torch.empty_like(residual)
        mixed = torch.empty((t, hidden), dtype=residual.dtype, device=residual.device)
        inj = torch.empty((t, hc), dtype=residual.dtype, device=residual.device)
    wgs = hidden if norm_w.numel() == hc * hidden else 0
    nkc = hc * hidden // ck
    nprog = nkc * triton.cdiv(np_, rb)
    zb = triton.next_power_of_2(triton.cdiv(n, nprog))
    gs = (
        0 if lb & 4 else (_GS if gs is None else gs)
    )  # _grid_sync2 keeps the generation at SYNC[1]
    args = (
        residual,
        block_output,
        inject_logits,
        norm_w,
        wgs,
        proj_q.view(torch.int32),
        proj_s,
        up_q.view(torch.int32),
        up_s,
        comb,
        pacc,
        ss,
        zbuf,
        n,
        sync,
        mixed,
        inj,
        t,
        eps,
        scale,
        np_,
        hidden,
        hc,
        ck,
        rb,
        8,
        nkc,
        lowrank,
        4,
        1,
        _WN,
        zb,
        abl,
        fast,
        tsb,
        tsb is not None,
        blate,
        lb,
        dp,
    )
    if gs:
        # The grid barrier needs every program resident: only use the variant if it still fits 6 waves/SIMD.
        key = (
            str(residual.device),
            t,
            gs,
            abl,
            fast,
            blate,
            lb,
            dp,
            tsb is not None,
            ck,
            rb,
            np_,
            hidden,
            hc,
        )
        ok = _GSOK.get(key)
        if ok is None:
            kc = hc3_kernel.warmup(*args, gs, grid=(nprog,), num_warps=_WN, **_MODE)
            kc._init_handles()
            ok = _GSOK[key] = kc.n_regs <= 240 and not kc.n_spills
        if not ok:
            gs = 0
    if tm is not None:
        key = (
            "tm",
            str(residual.device),
            t,
            gs,
            abl,
            fast,
            blate,
            lb,
            dp,
            tsb is not None,
            ck,
            rb,
            np_,
            hidden,
            hc,
        )
        ok = _GSOK.get(key)
        if ok is None:
            kc = hc3_kernel.warmup(
                *args, gs, tm, True, grid=(nprog,), num_warps=_WN, **_MODE
            )
            kc._init_handles()
            ok = _GSOK[key] = kc.n_regs <= 240 and not kc.n_spills
            print(
                f"TSW7_HC3_TM regs {kc.n_regs} spills {kc.n_spills} -> {'on' if ok else 'off'}",
                flush=True,
            )
        if not ok:
            tm = None
    if route is not None:
        assert out2 is None
        routed = _hc3_route_launch(args, gs, tm, nprog, route, mixed, hidden)
        if routed is None:
            hc3.last = hc3_kernel[(nprog,)](
                *args, gs, tm, tm is not None, num_warps=_WN, **_MODE
            )
        return mixed, comb, inj, routed
    if out2 is not None:
        # TSW7_TAP_HC3: a second store of the mixed rows; check the register budget once per variant.
        assert out2.shape == mixed.shape and out2.stride(1) == 1
        key = (
            "out2",
            str(residual.device),
            t,
            gs,
            tm is not None,
            ck,
            rb,
            np_,
            hidden,
            hc,
        )
        ok = _GSOK.get(key)
        if ok is None:
            kc = hc3_kernel.warmup(
                *args,
                gs,
                tm,
                tm is not None,
                out2,
                out2.stride(0),
                True,
                grid=(nprog,),
                num_warps=_WN,
                **_MODE,
            )
            kc._init_handles()
            ok = _GSOK[key] = kc.n_regs <= 240 and not kc.n_spills
            print(
                f"TSW7_TAP_HC3 regs {kc.n_regs} spills {kc.n_spills} -> {'on' if ok else 'off'}",
                flush=True,
            )
        if ok:
            k = hc3_kernel[(nprog,)](
                *args,
                gs,
                tm,
                tm is not None,
                out2,
                out2.stride(0),
                True,
                num_warps=_WN,
                **_MODE,
            )
            hc3.last = k
            return mixed, comb, inj, True
    k = hc3_kernel[(nprog,)](*args, gs, tm, tm is not None, num_warps=_WN, **_MODE)
    hc3.last = k
    if out2 is not None:
        return mixed, comb, inj, False
    return mixed, comb, inj


_RCNT = {}


def _hc3_route_launch(args, gs, tm, nprog, route, mixed, hidden):
    # TSW7_HC3_ROUTE: launch hc3 with the router phase (see _hc3_route); None if it does not apply here.
    w, topk, renormalize, scale = route
    t = mixed.shape[0]
    n, k = w.shape
    ntiles = hidden // (4 * _WN)  # phase-B tiles (HB = R * TR * WN with R = 1, TR = 4)
    nu = (k // 32 + 31) // 32
    if not (
        gs == 4  # the router CTAs are the ones GS=4 lets exit after phase A
        and _WN == 4
        and k == hidden
        and k % 512 == 0
        and n % 4 == 0
        and 32 <= n <= 1024
        and topk <= 8
        and w.dtype == torch.bfloat16
        and w.is_contiguous()
        and mixed.is_contiguous()
        and nprog >= ntiles + n // 4 + t * nu
        and args[32] == 0  # abl
        and args[34] is None  # tsb
        and args[37] == 0  # lb
    ):
        return None
    dev = mixed.device
    cnt = _RCNT.get(str(dev))
    if cnt is None:
        # [0]: phase-B CTAs done, [32]: router CTAs done (own 128-byte lines); the last router CTA resets both.
        cnt = _RCNT[str(dev)] = torch.zeros(64, dtype=torch.int32, device=dev)
    logits = torch.empty((t, n), dtype=torch.bfloat16, device=dev)
    ids = torch.empty((t, topk), dtype=torch.int32, device=dev)
    weights = torch.empty((t, topk), dtype=torch.float32, device=dev)
    xw = torch.empty((t, k // 4), dtype=torch.int32, device=dev)
    xs = torch.empty((t, k // 32), dtype=torch.uint8, device=dev)
    kw = dict(
        RT=True,
        RX=mixed.view(torch.int32),
        RW=w.view(torch.int32),
        RLG=logits,
        RXW=xw,
        RXS=xs,
        RCNT=cnt,
        RIDS=ids,
        RWTS=weights,
        RN=n,
        RTOPK=topk,
        RBE=triton.next_power_of_2(n),
        RRENORM=bool(renormalize),
        RSCALE=float(scale),
        RK32=os.environ.get("TSW7_ROUTE_K32", "1") == "1" and n < 65536,
    )
    # The grid barrier needs every program resident: the same 240-register budget as the GS check above.
    key = (
        "route",
        str(dev),
        t,
        gs,
        tm is not None,
        args[33],  # fast
        args[36],  # blate
        args[38],  # dp
        args[23],  # ck
        args[24],  # rb
        args[20],  # np
        hidden,
        args[22],  # hc
        n,
        topk,
        bool(renormalize),
        float(scale),
    )
    ok = _GSOK.get(key)
    if ok is None:
        kc = hc3_kernel.warmup(
            *args, gs, tm, tm is not None, grid=(nprog,), num_warps=_WN, **kw, **_MODE
        )
        kc._init_handles()
        ok = _GSOK[key] = kc.n_regs <= 240 and not kc.n_spills
        print(
            f"TSW7_HC3_ROUTE regs {kc.n_regs} spills {kc.n_spills} -> {'on' if ok else 'off'}",
            flush=True,
        )
    if not ok:
        return None
    hc3.last = hc3_kernel[(nprog,)](
        *args, gs, tm, tm is not None, num_warps=_WN, **kw, **_MODE
    )
    return logits, weights, ids, (xw, xs)
