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

# EXPERIMENT (TSW7_DSA_SEL3=1, copy of runs/wq8/dsa_sel3.py): DSA top-k select for decode-sized rows with 3 radix passes
# (11/11/10 bits) on L2 atomic histograms (self-cleaning per-row scratch; pass 0 spread over NC copies) instead of
# 8 x 4-bit tl.histogram passes, and one packed (gt | eq << 16) scan in the compaction. Output bitwise identical to
# topk_select.dsa_topk_select (value desc, ties -> lower index, -1 invalid). Bench 8 rows x topk 512:
# 4K cols 21.1 -> 17.2 us, 8K 28.2 -> 20.3, 16K 43.3 -> 29.3.
import torch
from tokenspeed_kernel.ops.attention.dsa._triton.topk import (
    _fp32_to_ordered_key,
    _ordered_key_to_fp32,
    _topk_row_length,
    tl,
    triton,
)


@triton.jit
def _wait_mem(dep):
    return tl.inline_asm_elementwise(
        "s_waitcnt vmcnt(0)\n\ts_waitcnt_vscnt null, 0x0\n\tv_mov_b32 $0, $1",
        "=v,v",
        [dep],
        dtype=tl.int32,
        is_pure=False,
        pack=1,
    )


@triton.jit
def _rtc(dep):
    return tl.inline_asm_elementwise(
        "s_sendmsg_rtn_b64 $0, sendmsg(MSG_RTN_GET_REALTIME)\n\ts_waitcnt lgkmcnt(0)",
        "=s,s",
        [dep],
        dtype=tl.int64,
        is_pure=False,
        pack=1,
    )


@triton.jit
def _mark(TSB, row, k: tl.constexpr, dep):
    z = tl.zeros([1], tl.int32) + dep
    tl.store(TSB + row * 8 + k + tl.arange(0, 1), _rtc(z))


@triton.jit
def _pass(
    base,
    logits_col_stride,
    hp,
    row_cols,
    prefix,
    pmask,
    remaining,
    found,
    ar,
    bins,
    NT: tl.constexpr,
    BLOCK: tl.constexpr,
    SH: tl.constexpr,
    NBW: tl.constexpr,
    NC: tl.constexpr = 1,
):
    for t in range(NT):
        if t * BLOCK < row_cols:
            offs = t * BLOCK + ar
            ok = offs < row_cols
            v = tl.load(base + offs * logits_col_stride, mask=ok, other=0.0)
            key = _fp32_to_ordered_key(v)
            sel = ok & ((key & pmask) == prefix)
            tl.atomic_add(
                hp + ((key >> SH) & (NBW - 1)).to(tl.int32) + (offs % NC) * 2048,
                1,
                mask=sel,
                sem="relaxed",
                scope="gpu",
            )
    w = _wait_mem(tl.zeros([BLOCK], tl.int32))
    tl.debug_barrier()
    h = tl.zeros([2048], tl.int32)
    for c in tl.static_range(NC):
        h += tl.load(
            hp + c * 2048 + bins + tl.sum(w, 0) * 0,
            mask=bins < NBW,
            other=0,
            volatile=True,
        )
    tl.debug_barrier()
    for c in tl.static_range(NC):
        tl.store(
            hp + c * 2048 + bins, tl.zeros([2048], tl.int32), mask=bins < NBW
        )  # self-clean for the next call
    cum_ge = tl.sum(h, 0) - tl.cumsum(h, 0) + h
    d = tl.max(tl.where((cum_ge >= remaining) & (bins < NBW), bins, -1), 0)
    found = found & (d >= 0).to(tl.int32)
    dd = tl.maximum(d, 0)
    greater = tl.sum(tl.where(bins == dd, cum_ge - h, 0), 0)
    remaining = tl.where(d >= 0, remaining - greater, remaining)
    prefix = tl.where(d >= 0, prefix | (dd.to(tl.uint32) << SH), prefix)
    pmask = tl.where(d >= 0, pmask | (tl.full([], NBW - 1, tl.uint32) << SH), pmask)
    return prefix, pmask, remaining, found


@triton.jit(
    do_not_specialize=[
        "logits_stride",
        "logits_col_stride",
        "out_stride",
        "seq_lens_stride",
        "n_cols",
    ]
)
def _sel3_kernel(
    logits,
    out,
    scratch,
    hist,
    seq_lens,
    logits_stride,
    logits_col_stride,
    out_stride,
    seq_lens_stride,
    n_cols,
    n_cols_padded: tl.constexpr,
    topk: tl.constexpr,
    BLOCK: tl.constexpr,
    NOSORT: tl.constexpr,
    TSB=None,
    TSE: tl.constexpr = False,
    FUSE: tl.constexpr = False,
    NC: tl.constexpr = 1,
    SLOTS: tl.constexpr = False,
    CB=None,
    LP=None,
    RI=None,
    PT=None,
    stride_pt=0,
    SO=None,
    stride_so=0,
    RATIO: tl.constexpr = 1,
    RATIO_P2: tl.constexpr = 1,
    PAGE_SIZE: tl.constexpr = 1,
    TTOPK: tl.constexpr = 1,
    SUF_P2: tl.constexpr = 1,
):
    row = tl.program_id(0)
    row_cols = _topk_row_length(seq_lens, row, seq_lens_stride, n_cols)
    base = logits + row.to(tl.int64) * logits_stride
    sbase = scratch + row.to(tl.int64) * topk
    hbase = hist + row.to(tl.int64) * ((NC + 2) * 2048)
    NT: tl.constexpr = (n_cols_padded + BLOCK - 1) // BLOCK
    ar = tl.arange(0, BLOCK)
    bins = tl.arange(0, 2048)
    prefix = tl.zeros([], tl.uint32)
    pmask = tl.zeros([], tl.uint32)
    remaining = tl.full([], topk, tl.int32)
    found = tl.full([], 1, tl.int32)
    if TSE:
        _mark(TSB, row, 0, 0)
    prefix, pmask, remaining, found = _pass(
        base,
        logits_col_stride,
        hbase,
        row_cols,
        prefix,
        pmask,
        remaining,
        found,
        ar,
        bins,
        NT,
        BLOCK,
        21,
        2048,
        NC,
    )
    if TSE:
        _mark(TSB, row, 1, remaining)
    prefix, pmask, remaining, found = _pass(
        base,
        logits_col_stride,
        hbase + NC * 2048,
        row_cols,
        prefix,
        pmask,
        remaining,
        found,
        ar,
        bins,
        NT,
        BLOCK,
        10,
        2048,
    )
    if TSE:
        _mark(TSB, row, 2, remaining)
    prefix, pmask, remaining, found = _pass(
        base,
        logits_col_stride,
        hbase + (NC + 1) * 2048,
        row_cols,
        prefix,
        pmask,
        remaining,
        found,
        ar,
        bins,
        NT,
        BLOCK,
        0,
        1024,
    )
    if TSE:
        _mark(TSB, row, 3, remaining)
    thr = tl.where(found != 0, prefix, 0)
    take_eq = tl.where(found != 0, remaining, 0)
    ko = tl.arange(0, topk)
    tl.store(sbase + ko, tl.zeros([topk], tl.uint64))
    tl.debug_barrier()
    n_gt = tl.zeros([], tl.int32)
    n_eq = tl.zeros([], tl.int32)
    n_hi = topk - take_eq
    for t in range(NT):
        if t * BLOCK < row_cols:
            offs = t * BLOCK + ar
            ok = offs < row_cols
            v = tl.load(base + offs * logits_col_stride, mask=ok, other=0.0)
            key = _fp32_to_ordered_key(v)
            gt = ok & ((key > thr) | (found == 0))
            eq = ok & (key == thr) & (found != 0)
            if FUSE:
                cc = tl.cumsum(gt.to(tl.int32) | (eq.to(tl.int32) << 16), 0)
                cg = cc & 0xFFFF
                ce = cc >> 16
            else:
                cg = tl.cumsum(gt.to(tl.int32), 0)
                ce = tl.cumsum(eq.to(tl.int32), 0)
            packed = (key.to(tl.uint64) << 32) | (n_cols_padded - offs).to(tl.uint64)
            tl.store(sbase + n_gt + cg - 1, packed, mask=gt)
            pe = n_eq + ce
            tl.store(sbase + n_hi + pe - 1, packed, mask=eq & (pe <= take_eq))
            if FUSE:
                tot = tl.sum(gt.to(tl.int32) | (eq.to(tl.int32) << 16), 0)
                n_gt += tot & 0xFFFF
                n_eq += tot >> 16
            else:
                n_gt += tl.sum(gt.to(tl.int32), 0)
                n_eq += tl.sum(eq.to(tl.int32), 0)
    tl.debug_barrier()
    if TSE:
        _mark(TSB, row, 4, n_gt)
    if NOSORT:
        packed_top = tl.load(sbase + ko)
    else:
        acc = tl.sort(tl.load(sbase + ko)[None, :], dim=1, descending=True)
        packed_top = tl.reshape(acc, (topk,))
    indices = n_cols_padded - (packed_top & 0xFFFFFFFF).to(tl.int32)
    values = _ordered_key_to_fp32((packed_top >> 32).to(tl.uint32))
    valid = (
        (ko < row_cols)
        & (indices >= 0)
        & (indices < row_cols)
        & (values != -float("inf"))
    )
    valid = valid & ((packed_top & 0xFFFFFFFF) != 0)
    tl.store(out + row * out_stride + ko, tl.where(valid, indices, -1))
    if SLOTS:
        # TSW7_SEL3_SLOTS: also expand the selected blocks into physical KV slots, exactly as
        # _qwen4_exp_qsa_selected_slots_kernel does (column k * RATIO + j = token blk[k] * RATIO + j; then the
        # RATIO - 1 suffix columns of the in-progress block), so that launch is skipped.
        blk = tl.where(valid, indices, -1).to(tl.int64)
        complete = tl.load(CB + row).to(tl.int64)
        position = tl.load(LP + row).to(tl.int64)
        request = tl.load(RI + row).to(tl.int64)
        jr = tl.arange(0, RATIO_P2)
        tok_ok = ((blk >= 0) & (blk < complete))[:, None] & (jr < RATIO)[None, :]
        logical = tl.where(tok_ok, blk[:, None] * RATIO + jr[None, :], -1)
        ok = (logical >= 0) & (logical <= position)
        safe = tl.maximum(logical, 0)
        pages = tl.load(
            PT + request * stride_pt + safe // PAGE_SIZE, mask=ok, other=0
        ).to(tl.int64)
        slots = pages * PAGE_SIZE + safe % PAGE_SIZE
        tl.store(
            SO + row * stride_so + ko[:, None] * RATIO + jr[None, :],
            tl.where(ok & (pages > 0), slots, -1).to(tl.int32),
            mask=(jr < RATIO)[None, :],
        )
        js = tl.arange(0, SUF_P2)
        suf = complete * RATIO + js
        sok = (js < RATIO - 1) & (suf <= position)
        ssafe = tl.where(sok, suf, 0)
        spages = tl.load(
            PT + request * stride_pt + ssafe // PAGE_SIZE, mask=sok, other=0
        ).to(tl.int64)
        sslots = spages * PAGE_SIZE + ssafe % PAGE_SIZE
        tl.store(
            SO + row * stride_so + TTOPK + js,
            tl.where(sok & (spages > 0), sslots, -1).to(tl.int32),
            mask=js < RATIO - 1,
        )
    if TSE:
        _mark(TSB, row, 5, tl.sum(indices, 0))


_HIST = {}
# EXPERIMENT side channel (TSW7_SEL3_SLOTS): the QSA indexer puts its slot-expansion inputs under "args" before the
# block top-k; dsa_topk_select3 consumes them and leaves the expanded slots under "done".
TSW7_SEL3_SLOTS: dict = {}


def dsa_topk_select3(
    logits,
    topk,
    seq_lens=None,
    block=4096,
    num_warps=16,
    nosort=False,
    tsb=None,
    fuse=True,
    nc=4,
):
    rows, cols = logits.shape
    n_cols_padded = triton.next_power_of_2(max(cols, topk))
    out = torch.empty((rows, topk), dtype=torch.int32, device=logits.device)
    scratch = torch.empty((rows, topk), dtype=torch.uint64, device=logits.device)
    key = (str(logits.device), rows, nc)
    h = _HIST.get(key)
    if h is None:
        if torch.cuda.is_current_stream_capturing():
            # The scratch must be zeroed eagerly (a zeros kernel recorded in a graph does not run at capture time).
            return None
        h = _HIST[key] = torch.zeros(
            (rows, (nc + 2) * 2048), dtype=torch.int32, device=logits.device
        )
    sl = TSW7_SEL3_SLOTS.pop("args", None)
    so = None
    if sl is not None:
        cb, lp, ri, pt, page_size, ratio, token_topk = sl
        if (
            cb.shape == (rows,)
            and lp.shape == (rows,)
            and ri.shape == (rows,)
            and topk * ratio == token_topk
            and ratio > 1
        ):
            so = torch.empty(
                (rows, token_topk + ratio - 1), dtype=torch.int32, device=logits.device
            )
    _sel3_kernel[(rows,)](
        logits,
        out,
        scratch,
        h,
        seq_lens,
        logits.stride(0),
        logits.stride(1),
        out.stride(0),
        0 if seq_lens is None else seq_lens.stride(0),
        cols,
        n_cols_padded=n_cols_padded,
        topk=topk,
        BLOCK=min(block, n_cols_padded),
        NOSORT=nosort,
        TSB=tsb,
        TSE=tsb is not None,
        FUSE=fuse,
        NC=nc,
        SLOTS=so is not None,
        CB=cb if so is not None else None,
        LP=lp if so is not None else None,
        RI=ri if so is not None else None,
        PT=pt if so is not None else None,
        stride_pt=pt.stride(0) if so is not None else 0,
        SO=so,
        stride_so=so.stride(0) if so is not None else 0,
        RATIO=ratio if so is not None else 1,
        RATIO_P2=triton.next_power_of_2(ratio) if so is not None else 1,
        PAGE_SIZE=page_size if so is not None else 1,
        TTOPK=token_topk if so is not None else 1,
        SUF_P2=max(triton.next_power_of_2(ratio - 1), 2) if so is not None else 1,
        num_warps=num_warps,
    )
    if so is not None:
        TSW7_SEL3_SLOTS["done"] = so
    return out
