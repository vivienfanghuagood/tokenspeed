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

# EXPERIMENT (TSW7_DSA_SELECT=1): one-kernel DSA top-k for decode-sized rows on RDNA3.
# Same output as _dsa_logits_topk_kernel (top-k by value desc, ties -> lower index, -1 for invalid), but instead of
# merging bitonic top-k over every 2048-column tile it radix-selects the k-th key (4 x 8-bit histogram passes over
# the L2-resident row), compacts the k winners into a per-row scratch, and sorts only those k candidates.
import torch
from tokenspeed_kernel.ops.attention.dsa._triton.topk import (
    _fp32_to_ordered_key,
    _ordered_key_to_fp32,
    _topk_row_length,
    tl,
    triton,
)


@triton.jit(
    do_not_specialize=[
        "logits_stride",
        "logits_col_stride",
        "out_stride",
        "seq_lens_stride",
        "n_cols",
    ]
)
def _dsa_topk_select_kernel(
    logits,
    out,
    scratch,
    seq_lens,
    logits_stride,
    logits_col_stride,
    out_stride,
    seq_lens_stride,
    n_cols,
    n_cols_padded: tl.constexpr,
    topk: tl.constexpr,
    BLOCK: tl.constexpr,
    RB: tl.constexpr = 8,
):
    row = tl.program_id(0)
    row_cols = _topk_row_length(seq_lens, row, seq_lens_stride, n_cols)
    base = logits + row.to(tl.int64) * logits_stride
    sbase = scratch + row.to(tl.int64) * topk
    NT: tl.constexpr = (n_cols_padded + BLOCK - 1) // BLOCK
    ar = tl.arange(0, BLOCK)
    NB: tl.constexpr = 1 << RB
    bins = tl.arange(0, NB)
    prefix = tl.zeros([], tl.uint32)
    pmask = tl.zeros([], tl.uint32)
    remaining = tl.full([], topk, tl.int32)
    found = tl.full([], 1, tl.int32)
    for shift in tl.static_range(32 - RB, -1, -RB):
        hist = tl.zeros([NB], tl.int32)
        for t in range(NT):
            if t * BLOCK < row_cols:
                offs = t * BLOCK + ar
                ok = offs < row_cols
                v = tl.load(base + offs * logits_col_stride, mask=ok, other=0.0)
                key = _fp32_to_ordered_key(v)
                sel = ok & ((key & pmask) == prefix)
                hist += tl.histogram(
                    ((key >> shift) & (NB - 1)).to(tl.int32), NB, mask=sel
                )
        # cum_ge[d] = number of matching keys with digit >= d.
        cum_ge = tl.sum(hist) - tl.cumsum(hist, 0) + hist
        d = tl.max(tl.where(cum_ge >= remaining, bins, -1), 0)
        found = found & (d >= 0).to(tl.int32)
        dd = tl.maximum(d, 0)
        greater = tl.sum(tl.where(bins == dd, cum_ge - hist, 0), 0)
        remaining = tl.where(d >= 0, remaining - greater, remaining)
        prefix = tl.where(d >= 0, prefix | (dd.to(tl.uint32) << shift), prefix)
        pmask = tl.where(
            d >= 0, pmask | (tl.full([], NB - 1, tl.uint32) << shift), pmask
        )
    # Fewer than topk valid columns: take every valid column (threshold below all keys).
    thr = tl.where(found != 0, prefix, 0)
    take_eq = tl.where(found != 0, remaining, 0)
    ko = tl.arange(0, topk)
    tl.store(sbase + ko, tl.zeros([topk], tl.uint64))
    tl.debug_barrier()
    n_gt = tl.zeros([], tl.int32)
    n_eq = tl.zeros([], tl.int32)
    n_hi = topk - take_eq  # slots for keys strictly above the threshold
    for t in range(NT):
        if t * BLOCK < row_cols:
            offs = t * BLOCK + ar
            ok = offs < row_cols
            v = tl.load(base + offs * logits_col_stride, mask=ok, other=0.0)
            key = _fp32_to_ordered_key(v)
            gt = ok & ((key > thr) | (found == 0))
            eq = ok & (key == thr) & (found != 0)
            cg = tl.cumsum(gt.to(tl.int32), 0)
            ce = tl.cumsum(eq.to(tl.int32), 0)
            packed = (key.to(tl.uint64) << 32) | (n_cols_padded - offs).to(tl.uint64)
            tl.store(sbase + n_gt + cg - 1, packed, mask=gt)
            pe = n_eq + ce
            tl.store(sbase + n_hi + pe - 1, packed, mask=eq & (pe <= take_eq))
            n_gt += tl.sum(gt.to(tl.int32), 0)
            n_eq += tl.sum(eq.to(tl.int32), 0)
    tl.debug_barrier()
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


def dsa_topk_select(logits, topk, seq_lens=None, block=4096, rb=4, num_warps=16):
    rows, cols = logits.shape
    n_cols_padded = triton.next_power_of_2(max(cols, topk))
    out = torch.empty((rows, topk), dtype=torch.int32, device=logits.device)
    scratch = torch.empty((rows, topk), dtype=torch.uint64, device=logits.device)
    _dsa_topk_select_kernel[(rows,)](
        logits,
        out,
        scratch,
        seq_lens,
        logits.stride(0),
        logits.stride(1),
        out.stride(0),
        0 if seq_lens is None else seq_lens.stride(0),
        cols,
        n_cols_padded=n_cols_padded,
        topk=topk,
        BLOCK=min(block, n_cols_padded),
        RB=rb,
        num_warps=num_warps,
    )
    return out
