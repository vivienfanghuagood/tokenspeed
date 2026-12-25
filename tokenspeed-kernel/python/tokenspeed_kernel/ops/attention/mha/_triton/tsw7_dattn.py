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

# EXPERIMENT (TSW7_DATTN=1): single-launch folded decode attention for gfx11 (DFlash drafter: 8 query rows x 8 heads
# per KV head, sliding window 2048). Programs = (request, KV head, block of BM folded rows, key split); each writes an
# unnormalized partial (acc, max, sum) to a persistent scratch and bumps a per-(request, KV head, row block) counter;
# the last arriving program merges the S partials and writes the bf16 output, then resets the counter.
# Replaces stage1 + stage2 + the num_kv_splits fill (3 graph nodes, ~45 us in model) of decode_attention_fwd_folded.
import torch
import triton
import triton.language as tl


@triton.jit
def _dattn_kernel(
    Q,
    K,
    V,
    O,
    PT,
    SL,
    PO,
    PML,
    CNT,
    sm_scale_log2,
    stride_qt,
    stride_qh,
    stride_kt,
    stride_kh,
    stride_kp,
    stride_vt,
    stride_vh,
    stride_vp,
    stride_ot,
    stride_oh,
    stride_pt,
    PS: tl.constexpr,
    QN: tl.constexpr,
    G: tl.constexpr,
    HK: tl.constexpr,
    RB: tl.constexpr,
    S: tl.constexpr,
    WL: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    D: tl.constexpr,
):
    b = tl.program_id(0)
    kvh = tl.program_id(1) // RB
    rb = tl.program_id(1) % RB
    sp = tl.program_id(2)
    rows = rb * BM + tl.arange(0, BM)
    row_ok = rows < QN * G
    q_pos = rows // G
    head = kvh * G + rows % G
    token = b.to(tl.int64) * QN + q_pos
    offs_d = tl.arange(0, D)
    seq_len = tl.load(SL + b)
    row_end = tl.maximum(seq_len - (QN - 1 - q_pos), 0)
    first_end = tl.maximum(seq_len - (QN - 1), 0)
    if WL >= 0:
        row_start = tl.maximum(row_end - (WL + 1), 0)
        kv_lo = tl.maximum(first_end - (WL + 1), 0)
    else:
        row_start = tl.zeros([BM], dtype=tl.int32)
        kv_lo = 0
    vis = seq_len - kv_lo
    per = tl.cdiv(tl.cdiv(vis, S), BN) * BN
    s0 = kv_lo + per * sp
    s1 = tl.minimum(s0 + per, seq_len)
    q = tl.load(
        Q + token[:, None] * stride_qt + head[:, None] * stride_qh + offs_d[None, :],
        mask=row_ok[:, None],
        other=0.0,
    )
    m_i = tl.zeros([BM], dtype=tl.float32) - float("inf")
    l_i = tl.zeros([BM], dtype=tl.float32)
    acc = tl.zeros([BM, D], dtype=tl.float32)
    # Software pipeline: K/V of block i+1 (and the page id of block i+2) are in flight while block i computes.
    offs_n = s0 + tl.arange(0, BN)
    key_ok = offs_n < s1
    page = tl.load(PT + b * stride_pt + offs_n // PS, mask=key_ok, other=0).to(tl.int64)
    k = tl.load(
        K
        + (page * stride_kp + (offs_n % PS) * stride_kt + kvh * stride_kh)[:, None]
        + offs_d[None, :],
        mask=key_ok[:, None],
        other=0.0,
    )
    v = tl.load(
        V
        + (page * stride_vp + (offs_n % PS) * stride_vt + kvh * stride_vh)[:, None]
        + offs_d[None, :],
        mask=key_ok[:, None],
        other=0.0,
    )
    offs_p = offs_n + BN
    page_n = tl.load(PT + b * stride_pt + offs_p // PS, mask=offs_p < s1, other=0).to(
        tl.int64
    )
    for n0 in range(s0, s1, BN):
        offs_n = n0 + tl.arange(0, BN)
        key_ok = offs_n < s1
        offs_x = offs_n + BN
        x_ok = offs_x < s1
        k_n = tl.load(
            K
            + (page_n * stride_kp + (offs_x % PS) * stride_kt + kvh * stride_kh)[
                :, None
            ]
            + offs_d[None, :],
            mask=x_ok[:, None],
            other=0.0,
        )
        v_n = tl.load(
            V
            + (page_n * stride_vp + (offs_x % PS) * stride_vt + kvh * stride_vh)[
                :, None
            ]
            + offs_d[None, :],
            mask=x_ok[:, None],
            other=0.0,
        )
        offs_y = offs_x + BN
        page_n = tl.load(
            PT + b * stride_pt + offs_y // PS, mask=offs_y < s1, other=0
        ).to(tl.int64)
        qk = tl.dot(q, tl.trans(k)) * sm_scale_log2
        visible = (
            row_ok[:, None]
            & key_ok[None, :]
            & (offs_n[None, :] >= row_start[:, None])
            & (offs_n[None, :] < row_end[:, None])
        )
        qk = tl.where(visible, qk, float("-inf"))
        m_new = tl.maximum(tl.max(qk, 1), m_i)
        safe = tl.where(m_new == float("-inf"), 0.0, m_new)
        alpha = tl.exp2(m_i - safe)
        p = tl.exp2(qk - safe[:, None])
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        l_i = l_i * alpha + tl.sum(p, 1)
        m_i = m_new
        k = k_n
        v = v_n
    grp = (b * HK + kvh) * RB + rb
    pbase = (grp * S + sp).to(tl.int64) * BM
    tl.store(PO + (pbase + tl.arange(0, BM))[:, None] * D + offs_d[None, :], acc)
    tl.store(PML + (pbase + tl.arange(0, BM)) * 2, m_i)
    tl.store(PML + (pbase + tl.arange(0, BM)) * 2 + 1, l_i)
    tl.debug_barrier()
    old = tl.atomic_add(CNT + grp, 1, sem="acq_rel", scope="gpu")
    if old == S - 1:
        tl.debug_barrier()
        gbase = (grp * S).to(tl.int64) * BM
        mm = tl.zeros([BM], dtype=tl.float32) - float("inf")
        for s in tl.static_range(S):
            ms = tl.load(
                PML + (gbase + s * BM + tl.arange(0, BM)) * 2, cache_modifier=".cg"
            )
            mm = tl.maximum(mm, ms)
        safe = tl.where(mm == float("-inf"), 0.0, mm)
        o = tl.zeros([BM, D], dtype=tl.float32)
        ll = tl.zeros([BM], dtype=tl.float32)
        for s in tl.static_range(S):
            r = gbase + s * BM + tl.arange(0, BM)
            ms = tl.load(PML + r * 2, cache_modifier=".cg")
            ls = tl.load(PML + r * 2 + 1, cache_modifier=".cg")
            w = tl.exp2(ms - safe)
            o += (
                tl.load(PO + r[:, None] * D + offs_d[None, :], cache_modifier=".cg")
                * w[:, None]
            )
            ll += ls * w
        has = ll > 0.0
        out = tl.where(has[:, None], o / tl.where(has, ll, 1.0)[:, None], 0.0)
        tl.store(
            O
            + token[:, None] * stride_ot
            + head[:, None] * stride_oh
            + offs_d[None, :],
            out.to(O.dtype.element_ty),
            mask=row_ok[:, None],
        )
        tl.atomic_xchg(CNT + grp, 0, sem="relaxed", scope="gpu")


_BUF = {}


def _bufs(device, ngrp, s, bm, d):
    key = (str(device), ngrp, s, bm, d)
    b = _BUF.get(key)
    if b is None:
        b = (
            torch.empty((ngrp * s * bm, d), dtype=torch.float32, device=device),
            torch.empty((ngrp * s * bm, 2), dtype=torch.float32, device=device),
            torch.zeros((ngrp,), dtype=torch.int32, device=device),
        )
        _BUF[key] = b
    return b


def supported(q, k_buffer, sinks, lse_out, logit_cap, window_sink):
    return (
        sinks is None
        and lse_out is None
        and logit_cap == 0
        and window_sink == 0
        and k_buffer.ndim == 4
        and q.shape[-1] in (64, 128)
        and q.dtype in (torch.bfloat16, torch.float16)
    )


def dattn(
    q,
    k_buffer,
    v_buffer,
    o,
    page_table,
    cache_seqlens,
    max_seqlen_q,
    page_size,
    window_left,
    sm_scale,
    bm=16,
    bn=32,
    s=None,
    num_warps=4,
):
    bs = cache_seqlens.shape[0]
    _, hq, d = q.shape
    hk = k_buffer.shape[-2]
    g = hq // hk
    rb = triton.cdiv(max_seqlen_q * g, bm)
    if s is None:
        s = max(4, min(32, 128 // max(1, bs * hk * rb)))
    if bs == 0:
        return o
    po, pml, cnt = _bufs(q.device, bs * hk * rb, s, bm, d)
    _dattn_kernel[(bs, hk * rb, s)](
        q,
        k_buffer,
        v_buffer,
        o,
        page_table,
        cache_seqlens,
        po,
        pml,
        cnt,
        sm_scale * 1.4426950408889634,
        q.stride(0),
        q.stride(1),
        k_buffer.stride(1),
        k_buffer.stride(2),
        k_buffer.stride(0),
        v_buffer.stride(1),
        v_buffer.stride(2),
        v_buffer.stride(0),
        o.stride(0),
        o.stride(1),
        page_table.stride(0),
        PS=page_size,
        QN=max_seqlen_q,
        G=g,
        HK=hk,
        RB=rb,
        S=s,
        WL=window_left,
        BM=bm,
        BN=bn,
        D=d,
        num_warps=num_warps,
    )
    return o
