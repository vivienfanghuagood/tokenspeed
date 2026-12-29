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

# TSW7_GDN_PF=1: fused gated-delta-net chunked prefill for RDNA3 (gfx1100), three Triton kernels per layer.
#
# Replaces the FLA chain (l2norm q, l2norm k, chunk_local_cumsum, chunk_scaled_dot_kkt, solve_tril 16x16, merge
# 16->64, recompute_w_u, chunk_h, chunk_o: 9 launches, with w/u, fp32 A and the per-chunk states h [NT, H, K, V]
# materialized) by
#   1. _gdnpf_l2norm_kernel: q and k rows -> FLA l2norm (one launch for both).
#   2. _gdnpf_prep_kernel, a program per (64-token chunk, key head) and both of its value heads: k k^T and q k^T
#      (WMMA, shared by the two value heads), the gate's in-chunk cumsum, T = (I + A)^-1 with
#      A = beta k k^T e^(g_i - g_j) (two 32x32 diagonal blocks by block doubling, then FLA's merge; FP16 WMMA, FP32
#      accumulation), P = (q k^T) e^(g_i - g_j) (causal).  Writes T (fp16), P (bf16) and the cumsum (fp32) only.
#   3. _gdnpf_scan_kernel, a program per (sequence, value head, 32 value columns), the recurrent state S [128, 32]
#      FP32 in registers across all chunks of the sequence.  Per chunk (Strata's form of the WY update):
#      X = k S, Y = beta (v - e^g X), D = T Y (= FLA's v_new), o = scale (e^g (q S) + P D),
#      S = e^(g_last) S + k^T (e^(g_last - g) D).  The per-chunk state is never written.
# Inputs/outputs are those of triton_gdn_chunk_prefill (K-last initial/final state, FP32 final state).  Not bitwise
# equal to FLA (fp16 T and Y instead of bf16 T, w, u; summation orders); see docs/w7900d-optimization-report.md.
from __future__ import annotations

import os
import sys

import torch
from tokenspeed_kernel._triton import tl, triton
from tokenspeed_kernel.ops.attention.gdn._triton.index import prepare_chunk_indices

BT = 64
_LAST = {}  # the last launched compiled kernels (ISA / register inspection)
_BV = int(os.environ.get("TSW7_GDN_PF_BV", "32"))
_SCAN_WARPS = int(os.environ.get("TSW7_GDN_PF_SW", "8"))
_SCAN_STAGES = int(os.environ.get("TSW7_GDN_PF_SS", "1"))
_INV = int(
    os.environ.get("TSW7_GDN_PF_INV", "1")
)  # 0: bf16x3 FP32-accurate inverse, 1: FP16 inverse
_HPP = int(
    os.environ.get("TSW7_GDN_PF_HPP", "2")
)  # value heads a prep program (1 or HV / Hg)
_PREP64 = int(os.environ.get("TSW7_GDN_PF_P64", "0"))  # 1: the whole-64 prep variant
_PREP_WARPS = int(os.environ.get("TSW7_GDN_PF_PW", "4"))


@triton.jit
def _dot32(a, b, MODE: tl.constexpr):
    if MODE == 0:
        # FP32-accurate on the matrix cores: a = ah + al, b = bh + bl (bf16 parts), al bh + ah bl + ah bh
        ah = a.to(tl.bfloat16)
        al = (a - ah.to(tl.float32)).to(tl.bfloat16)
        bh = b.to(tl.bfloat16)
        bl = (b - bh.to(tl.float32)).to(tl.bfloat16)
        acc = tl.dot(al, bh)
        acc = tl.dot(ah, bl, acc)
        return tl.dot(ah, bh, acc)
    else:
        # one FP16 product, FP32 accumulation (|T|, |A| stay O(1): beta <= 1, unit keys, decays <= 1)
        return tl.dot(a.to(tl.float16), b.to(tl.float16))


@triton.jit
def _inv32(A, eye, MODE: tl.constexpr):
    # (I + A)^-1 for strictly lower 32x32 A by block doubling: T starts at I (blocks of 1); each level turns the
    # block-diagonal inverse of b-blocks into that of 2b-blocks, T <- T - T E T with E the (lower b, upper b)
    # sub-blocks of every 2b-block (FLA's merge formula, applied to all blocks at once; stable, unlike the Neumann
    # product form, which cancels catastrophically on heads with little decay)
    r = tl.arange(0, 32)
    x = (
        r[:, None] ^ r[None, :]
    )  # same 2b-block, different b-blocks  <=>  b <= i ^ j < 2b
    T = eye
    for s in tl.static_range(5):
        E = tl.where((x >= (1 << s)) & (x < (2 << s)), A, 0.0)
        T = T - _dot32(_dot32(T, E, MODE), T, MODE)
    return T


@triton.jit
def _gate_a(Akk, gi, gj, bi, STRICT: tl.constexpr):
    # beta_i k_i.k_j e^(g_i - g_j) (FLA safe_exp), strictly lower on a diagonal block
    d = gi[:, None] - gj[None, :]
    r = tl.arange(0, 32)
    m = d <= 0
    if STRICT:
        m = m & (r[:, None] > r[None, :])
    return tl.where(m, Akk * tl.exp(tl.where(m, d, 0.0)), 0.0) * bi[:, None]


@triton.jit
def _gate_p(Aqk, gi, gj, DIAG: tl.constexpr):
    d = gi[:, None] - gj[None, :]
    r = tl.arange(0, 32)
    m = d <= 0
    if DIAG:
        m = m & (r[:, None] >= r[None, :])
    return tl.where(m, Aqk * tl.exp(tl.where(m, d, 0.0)), 0.0)


@triton.jit(do_not_specialize=["n_rows"])
def _gdnpf_l2norm_kernel(
    q, k, qn, kn, n_rows, sq, sk, Hg: tl.constexpr, K: tl.constexpr, BR: tl.constexpr
):
    # rows (token, key head) of q and k -> FLA l2norm_fwd (x / sqrt(sum x^2 + 1e-6), FP32) into [T, Hg, K]
    r = tl.program_id(0).to(tl.int64) * BR + tl.arange(0, BR)
    m = r < n_rows
    t = r // Hg
    h = r % Hg
    c = tl.arange(0, K)
    x = tl.load(
        q + (t * sq + h * K)[:, None] + c[None, :], mask=m[:, None], other=0.0
    ).to(tl.float32)
    x = x / tl.sqrt(tl.sum(x * x, axis=1) + 1e-6)[:, None]
    tl.store(
        qn + r[:, None] * K + c[None, :], x.to(qn.dtype.element_ty), mask=m[:, None]
    )
    x = tl.load(
        k + (t * sk + h * K)[:, None] + c[None, :], mask=m[:, None], other=0.0
    ).to(tl.float32)
    x = x / tl.sqrt(tl.sum(x * x, axis=1) + 1e-6)[:, None]
    tl.store(
        kn + r[:, None] * K + c[None, :], x.to(kn.dtype.element_ty), mask=m[:, None]
    )


@triton.jit
def _cat32(a, b):
    # [32, 32] x 2 -> [32, 64] (a in columns 0..31)
    return tl.reshape(tl.permute(tl.join(a, b), (0, 2, 1)), (32, 64))


@triton.jit(do_not_specialize=["n_hpp"])
def _gdnpf_prep_kernel(
    qn,
    kn,
    g,
    beta,
    Tm,
    P,
    gc,
    cu_seqlens,
    chunk_indices,
    sq,
    sk,
    n_hpp,
    HV: tl.constexpr,
    Hg: tl.constexpr,
    K: tl.constexpr,
    INV: tl.constexpr,
    HPP: tl.constexpr,
):
    # a program per (64-token chunk, key head), both value heads of the key head; the chunk as two 32-row halves
    # (lo, hi).  Writes the gate's in-chunk cumsum gc, T = (I + A)^-1 (FP16) and P = (q k^T) e^(dg) (bf16, causal).
    i_c = tl.program_id(0)
    i_h0 = (
        tl.program_id(1) * HPP
    )  # first value head of this program (HPP value heads, one key head)
    i_hk = i_h0 // (HV // Hg)
    i_n = tl.load(chunk_indices + i_c * 2).to(tl.int64)
    i_t = tl.load(chunk_indices + i_c * 2 + 1).to(tl.int64)
    bos = tl.load(cu_seqlens + i_n).to(tl.int64)
    eos = tl.load(cu_seqlens + i_n + 1).to(tl.int64)
    t0 = bos + i_t * 64
    r32 = tl.arange(0, 32)
    eye = tl.where(r32[:, None] == r32[None, :], 1.0, 0.0)
    rl = t0 + r32
    rh = t0 + 32 + r32
    ml = rl < eos
    mh = rh < eos

    # k k^T and q k^T: blocks (lo, lo), (hi, lo), (hi, hi), K in 32-wide steps
    K00 = tl.zeros([32, 32], dtype=tl.float32)
    K10 = tl.zeros([32, 32], dtype=tl.float32)
    K11 = tl.zeros([32, 32], dtype=tl.float32)
    Q00 = tl.zeros([32, 32], dtype=tl.float32)
    Q10 = tl.zeros([32, 32], dtype=tl.float32)
    Q11 = tl.zeros([32, 32], dtype=tl.float32)
    for kc in tl.range(0, K, 32, num_stages=1, loop_unroll_factor=1):
        c = kc + r32
        kb = kn + i_hk * K + c[None, :]
        qb = qn + i_hk * K + c[None, :]
        klo = tl.load(kb + rl[:, None] * sk, mask=ml[:, None], other=0.0)
        khi = tl.load(kb + rh[:, None] * sk, mask=mh[:, None], other=0.0)
        qlo = tl.load(qb + rl[:, None] * sq, mask=ml[:, None], other=0.0)
        qhi = tl.load(qb + rh[:, None] * sq, mask=mh[:, None], other=0.0)
        klt = tl.trans(klo)
        kht = tl.trans(khi)
        K00 = tl.dot(klo, klt, K00)
        K10 = tl.dot(khi, klt, K10)
        K11 = tl.dot(khi, kht, K11)
        Q00 = tl.dot(qlo, klt, Q00)
        Q10 = tl.dot(qhi, klt, Q10)
        Q11 = tl.dot(qhi, kht, Q11)

    pt = P.dtype.element_ty
    tt = Tm.dtype.element_ty
    # P = q k^T e^(dg), causal with the diagonal; the (lo, hi) block is zero.  (A loop of its own: the q k^T
    # blocks are dead before the inverses below.)
    for j in tl.range(0, n_hpp, num_stages=1, loop_unroll_factor=1):
        i_h = i_h0 + j
        gl = tl.cumsum(
            tl.load(g + rl * HV + i_h, mask=ml, other=0.0).to(tl.float32), axis=0
        )
        gh = tl.cumsum(
            tl.load(g + rh * HV + i_h, mask=mh, other=0.0).to(tl.float32), axis=0
        )
        gh = gh + tl.sum(tl.where(r32 == 31, gl, 0.0), axis=0)
        # whole 128-byte rows a store: half-row stores cost a read-modify-write once T / P leave the MALL
        # (prep 0.93 -> 0.52 ms per 8K chunk)
        pr = P + i_h * 64 + tl.arange(0, 64)[None, :]
        tl.store(
            pr + rl[:, None] * (HV * 64),
            _cat32(_gate_p(Q00, gl, gl, True), tl.zeros([32, 32], dtype=tl.float32)).to(
                pt
            ),
            mask=ml[:, None],
        )
        tl.store(
            pr + rh[:, None] * (HV * 64),
            _cat32(_gate_p(Q10, gh, gl, False), _gate_p(Q11, gh, gh, True)).to(pt),
            mask=mh[:, None],
        )
    for j in tl.range(0, n_hpp, num_stages=1, loop_unroll_factor=1):
        i_h = i_h0 + j
        # the gate's cumsum within the chunk (FP32)
        gl = tl.cumsum(
            tl.load(g + rl * HV + i_h, mask=ml, other=0.0).to(tl.float32), axis=0
        )
        gh = tl.cumsum(
            tl.load(g + rh * HV + i_h, mask=mh, other=0.0).to(tl.float32), axis=0
        )
        gh = gh + tl.sum(tl.where(r32 == 31, gl, 0.0), axis=0)
        tl.store(gc + rl * HV + i_h, gl, mask=ml)
        tl.store(gc + rh * HV + i_h, gh, mask=mh)
        bl = tl.load(beta + rl * HV + i_h, mask=ml, other=0.0).to(tl.float32)
        bh = tl.load(beta + rh * HV + i_h, mask=mh, other=0.0).to(tl.float32)
        # T = (I + A)^-1, A = beta k k^T e^(dg) strictly lower
        T00 = _inv32(_gate_a(K00, gl, gl, bl, True), eye, INV)
        tr = Tm + i_h * 64 + tl.arange(0, 64)[None, :]
        tl.store(
            tr + rl[:, None] * (HV * 64),
            _cat32(T00, tl.zeros([32, 32], dtype=tl.float32)).to(tt),
            mask=ml[:, None],
        )
        T11 = _inv32(_gate_a(K11, gh, gh, bh, True), eye, INV)
        T10 = -_dot32(_dot32(T11, _gate_a(K10, gh, gl, bh, False), INV), T00, INV)
        tl.store(
            tr + rh[:, None] * (HV * 64), _cat32(T10, T11).to(tt), mask=mh[:, None]
        )


@triton.jit
def _inv64(A, MODE: tl.constexpr):
    # (I + A)^-1 for a strictly lower 64x64 A, block doubling over levels b = 1 .. 32 (see _inv32)
    r = tl.arange(0, 64)
    i = r[:, None]
    j = r[None, :]
    T = tl.where(i == j, 1.0, 0.0)
    for s in tl.static_range(6):
        b = 1 << s
        E = tl.where(
            ((i // (2 * b)) == (j // (2 * b))) & ((i // b) != (j // b)), A, 0.0
        )
        T = T - _dot32(_dot32(T, E, MODE), T, MODE)
    return T


@triton.jit
def _gdnpf_prep64_kernel(
    qn,
    kn,
    g,
    beta,
    Tm,
    P,
    gc,
    cu_seqlens,
    chunk_indices,
    sq,
    sk,
    HV: tl.constexpr,
    Hg: tl.constexpr,
    K: tl.constexpr,
    INV: tl.constexpr,
    HPP: tl.constexpr,
):
    # as _gdnpf_prep_kernel, on whole 64x64 tiles
    i_c = tl.program_id(0)
    i_h0 = tl.program_id(1) * HPP
    i_hk = i_h0 // (HV // Hg)
    i_n = tl.load(chunk_indices + i_c * 2).to(tl.int64)
    i_t = tl.load(chunk_indices + i_c * 2 + 1).to(tl.int64)
    bos = tl.load(cu_seqlens + i_n).to(tl.int64)
    eos = tl.load(cu_seqlens + i_n + 1).to(tl.int64)
    t0 = bos + i_t * 64
    r = tl.arange(0, 64)
    rows = t0 + r
    rm = rows < eos
    r32 = tl.arange(0, 32)
    Kk = tl.zeros([64, 64], dtype=tl.float32)
    Qk = tl.zeros([64, 64], dtype=tl.float32)
    for kc in tl.range(0, K, 32, loop_unroll_factor=1):
        c = kc + r32
        kt = tl.load(
            kn + i_hk * K + c[None, :] + rows[:, None] * sk, mask=rm[:, None], other=0.0
        )
        qt = tl.load(
            qn + i_hk * K + c[None, :] + rows[:, None] * sq, mask=rm[:, None], other=0.0
        )
        ktt = tl.trans(kt)
        Kk = tl.dot(kt, ktt, Kk)
        Qk = tl.dot(qt, ktt, Qk)
    pt = P.dtype.element_ty
    tt = Tm.dtype.element_ty
    for j in tl.range(0, HPP, loop_unroll_factor=1):
        i_h = i_h0 + j
        gg = tl.cumsum(
            tl.load(g + rows * HV + i_h, mask=rm, other=0.0).to(tl.float32), axis=0
        )
        tl.store(gc + rows * HV + i_h, gg, mask=rm)
        bb = tl.load(beta + rows * HV + i_h, mask=rm, other=0.0).to(tl.float32)
        d = gg[:, None] - gg[None, :]
        m = d <= 0
        e = tl.exp(tl.where(m, d, 0.0))
        A = tl.where(m & (r[:, None] > r[None, :]), Kk * e, 0.0) * bb[:, None]
        T = _inv64(A, INV)
        tl.store(
            Tm + rows[:, None] * (HV * 64) + i_h * 64 + r[None, :],
            T.to(tt),
            mask=rm[:, None],
        )
        Pm = tl.where(m & (r[:, None] >= r[None, :]), Qk * e, 0.0)
        tl.store(
            P + rows[:, None] * (HV * 64) + i_h * 64 + r[None, :],
            Pm.to(pt),
            mask=rm[:, None],
        )


@triton.jit
def _scan_ld(base, rows, rm, stride, col0, NC: tl.constexpr):
    c = col0 + tl.arange(0, NC)
    return tl.load(
        base + rows[:, None] * stride + c[None, :], mask=rm[:, None], other=0.0
    )


@triton.jit
def _scan_ldt(base, rows, rm, stride, col0, NC: tl.constexpr):
    c = col0 + tl.arange(0, NC)
    return tl.load(
        base + rows[None, :] * stride + c[:, None], mask=rm[None, :], other=0.0
    )


@triton.jit
def _gdnpf_scan_kernel(
    qn,
    kn,
    v,
    beta,
    Tm,
    P,
    gc,
    h0,
    ht,
    o,
    cu_seqlens,
    scale,
    sq,
    sk,
    sv,
    HV: tl.constexpr,
    Hg: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BV: tl.constexpr,
    NS: tl.constexpr,
):
    # a program per (sequence, value head, BV value columns); the state S[k, v] as four 32-row blocks S0..S3
    # (K = 128) in registers.  Per chunk:  X = k S, Y = beta (v - e^g X), D = T Y (the chunk's new values),
    # o = scale (e^g (q S) + P D),  S = e^(g_last) S + k^T (e^(g_last - g) D).
    i_v = tl.program_id(0)
    i_nh = tl.program_id(1)
    i_n = i_nh // HV
    i_h = i_nh % HV
    i_hk = i_h // (HV // Hg)
    bos = tl.load(cu_seqlens + i_n).to(tl.int64)
    eos = tl.load(cu_seqlens + i_n + 1).to(tl.int64)
    NT = tl.cdiv((eos - bos).to(tl.int32), 64)

    r32 = tl.arange(0, 32)
    ov = i_v * BV + tl.arange(0, BV)
    ot = tl.arange(0, 64)
    hb = (i_n * HV + i_h).to(tl.int64) * V * K
    # S[k, v] from the K-last h0[n, h, v, k]
    S0 = tl.load(h0 + hb + ov[None, :] * K + r32[:, None]).to(tl.float32)
    S1 = tl.load(h0 + hb + ov[None, :] * K + 32 + r32[:, None]).to(tl.float32)
    S2 = tl.load(h0 + hb + ov[None, :] * K + 64 + r32[:, None]).to(tl.float32)
    S3 = tl.load(h0 + hb + ov[None, :] * K + 96 + r32[:, None]).to(tl.float32)
    qb = qn + i_hk * K
    kb = kn + i_hk * K

    for i_t in tl.range(0, NT, num_stages=NS):
        t0 = bos + i_t * 64
        rows = t0 + ot
        rm = rows < eos
        last = tl.minimum(t0 + 64, eos) - 1
        b_g = tl.load(gc + rows * HV + i_h, mask=rm, other=0.0)
        g_last = tl.load(gc + last * HV + i_h)
        b_b = tl.load(beta + rows * HV + i_h, mask=rm, other=0.0).to(tl.float32)
        b_v = tl.load(
            v + rows[:, None] * sv + i_h * V + ov[None, :], mask=rm[:, None], other=0.0
        )
        b_t = tl.load(
            Tm + rows[:, None] * (HV * 64) + i_h * 64 + ot[None, :],
            mask=rm[:, None],
            other=0.0,
        )
        b_p = tl.load(
            P + rows[:, None] * (HV * 64) + i_h * 64 + ot[None, :],
            mask=rm[:, None],
            other=0.0,
        )
        dt = b_p.dtype

        S0b = S0.to(dt)
        S1b = S1.to(dt)
        S2b = S2.to(dt)
        S3b = S3.to(dt)
        x = tl.dot(_scan_ld(kb, rows, rm, sk, 0, 32), S0b)
        x = tl.dot(_scan_ld(kb, rows, rm, sk, 32, 32), S1b, x)
        x = tl.dot(_scan_ld(kb, rows, rm, sk, 64, 32), S2b, x)
        x = tl.dot(_scan_ld(kb, rows, rm, sk, 96, 32), S3b, x)
        qs = tl.dot(_scan_ld(qb, rows, rm, sq, 0, 32), S0b)
        qs = tl.dot(_scan_ld(qb, rows, rm, sq, 32, 32), S1b, qs)
        qs = tl.dot(_scan_ld(qb, rows, rm, sq, 64, 32), S2b, qs)
        qs = tl.dot(_scan_ld(qb, rows, rm, sq, 96, 32), S3b, qs)
        eg = tl.exp(b_g)
        y = (b_b[:, None] * (b_v.to(tl.float32) - eg[:, None] * x)).to(b_t.dtype)
        dd = tl.dot(b_t, y)
        b_o = qs * (eg * scale)[:, None] + tl.dot(b_p, dd.to(dt)) * scale
        tl.store(
            o + rows[:, None] * (HV * V) + i_h * V + ov[None, :],
            b_o.to(o.dtype.element_ty),
            mask=rm[:, None],
        )
        dg = g_last - b_g
        v_s = (dd * tl.exp(tl.where(dg <= 0, dg, float("-inf")))[:, None]).to(dt)
        egl = tl.exp(g_last)
        S0 = S0 * egl + tl.dot(_scan_ldt(kb, rows, rm, sk, 0, 32), v_s)
        S1 = S1 * egl + tl.dot(_scan_ldt(kb, rows, rm, sk, 32, 32), v_s)
        S2 = S2 * egl + tl.dot(_scan_ldt(kb, rows, rm, sk, 64, 32), v_s)
        S3 = S3 * egl + tl.dot(_scan_ldt(kb, rows, rm, sk, 96, 32), v_s)

    tl.store(ht + hb + ov[None, :] * K + r32[:, None], S0)
    tl.store(ht + hb + ov[None, :] * K + 32 + r32[:, None], S1)
    tl.store(ht + hb + ov[None, :] * K + 64 + r32[:, None], S2)
    tl.store(ht + hb + ov[None, :] * K + 96 + r32[:, None], S3)


def supported(q, k, v, g, beta, initial_state, cu_seqlens, state_checkpoints) -> bool:
    if (
        state_checkpoints is not None
        or cu_seqlens is None
        or not isinstance(initial_state, torch.Tensor)
    ):
        return False
    if (
        q.dim() != 4
        or q.shape[0] != 1
        or q.dtype not in (torch.bfloat16, torch.float16)
    ):
        return False
    Hg, K = q.shape[-2:]
    HV, V = v.shape[-2:]
    if K != 128 or V != 128 or HV % Hg or V % _BV:
        return False
    for t, hk in ((q, K), (k, K), (v, V)):
        if t.stride(-1) != 1 or t.stride(-2) != hk:
            return False
    if not (g.is_contiguous() and beta.is_contiguous()):
        return False
    if g.shape[-1] != HV or beta.shape[-1] != HV:
        return False
    return (
        tuple(initial_state.shape[1:]) == (HV, V, K) and initial_state.is_contiguous()
    )


def gdn_prefill(q, k, v, g, beta, *, scale, initial_state, cu_seqlens, qk_l2norm):
    """[1, T, Hg, K] q/k, [1, T, HV, V] v, [1, T, HV] g (log decay) / beta, K-last [N, HV, V, K] initial
    state -> (o [1, T, HV, V], final state FP32 K-last [N, HV, V, K])."""
    _, T, Hg, K = q.shape
    HV, V = v.shape[-2:]
    N = cu_seqlens.numel() - 1
    if not _LAST:
        print(
            f"[tsw7_gdnpf] TSW7_GDN_PF fused GDN prefill active (first call T={T} N={N})",
            file=sys.stderr,
            flush=True,
        )
    if scale is None:
        scale = K**-0.5
    dev = q.device
    chunk_indices = prepare_chunk_indices(cu_seqlens, BT)
    NT = chunk_indices.shape[0]
    dt = q.dtype
    if qk_l2norm:
        qn = torch.empty((T, Hg, K), dtype=dt, device=dev)
        kn = torch.empty((T, Hg, K), dtype=dt, device=dev)
        _LAST["l2"] = _gdnpf_l2norm_kernel[(triton.cdiv(T * Hg, 32),)](
            q,
            k,
            qn,
            kn,
            T * Hg,
            q.stride(1),
            k.stride(1),
            Hg=Hg,
            K=K,
            BR=32,
            num_warps=4,
        )
        sqn, skn = Hg * K, Hg * K
    else:
        qn, kn = q, k
        sqn, skn = q.stride(1), k.stride(1)
    Tm = torch.empty((T, HV, BT), dtype=torch.float16 if _INV else dt, device=dev)
    P = torch.empty((T, HV, BT), dtype=dt, device=dev)
    gc = torch.empty((T, HV), dtype=torch.float32, device=dev)
    hpp = min(_HPP, HV // Hg)
    _LAST["prep"] = (_gdnpf_prep64_kernel if _PREP64 else _gdnpf_prep_kernel)[
        (NT, HV // hpp)
    ](
        qn,
        kn,
        g,
        beta,
        Tm,
        P,
        gc,
        cu_seqlens,
        chunk_indices,
        sqn,
        skn,
        *(() if _PREP64 else (hpp,)),
        HV=HV,
        Hg=Hg,
        K=K,
        INV=_INV,
        HPP=hpp,
        num_warps=_PREP_WARPS,
    )
    o = torch.empty((1, T, HV, V), dtype=dt, device=dev)
    ht = torch.empty((N, HV, V, K), dtype=torch.float32, device=dev)
    _LAST["scan"] = _gdnpf_scan_kernel[(V // _BV, N * HV)](
        qn,
        kn,
        v,
        beta,
        Tm,
        P,
        gc,
        initial_state,
        ht,
        o,
        cu_seqlens,
        float(scale),
        sqn,
        skn,
        v.stride(1),
        HV=HV,
        Hg=Hg,
        K=K,
        V=V,
        BV=_BV,
        NS=_SCAN_STAGES,
        num_warps=_SCAN_WARPS,
    )
    return o, ht
