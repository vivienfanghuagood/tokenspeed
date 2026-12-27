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


# EXPERIMENT (TSW7_WALK_FUSE=1): the DFlash2 walk's torch tail in one launch. After dflash2_sample_path, the walk sets
# the proposal slots of greedy rows to their step index and records the drafted target ids; as torch ops that is
# arange + index_select + eq + gather + where + two index_put launches per step.
import os

import torch
import triton
import triton.language as tl

ON = os.environ.get("TSW7_WALK_FUSE") == "1"


@triton.jit
def _walk_tail_kernel(
    OUT,
    OUT_STRIDE,
    TABLE_ROWS,
    POOL_INDICES,
    TOP_K,
    SLOT,
    SLOT_STRIDE,
    IDS,
    IDS_STRIDE,
    STEPS: tl.constexpr,
    SP: tl.constexpr,
):
    b = tl.program_id(0)
    row = tl.load(TABLE_ROWS + b).to(tl.int64)
    pool = tl.load(POOL_INDICES + b).to(tl.int64)
    j = tl.arange(0, SP)
    m = j < STEPS
    tok = tl.load(OUT + b * OUT_STRIDE + 1 + j, mask=m, other=0)
    tl.store(IDS + row * IDS_STRIDE + j, tok.to(tl.int32), mask=m)
    if tl.load(TOP_K + pool) == 1:
        # A greedy selector reports -1 slots but writes one-hot q: its slot for step j + 1 is j.
        tl.store(SLOT + row * SLOT_STRIDE + 1 + j, j.to(tl.int32), mask=m)


def walk_tail(
    out: torch.Tensor,
    table_rows: torch.Tensor,
    pool_indices: torch.Tensor,
    top_k: torch.Tensor,
    slot: torch.Tensor,
    sample_ids: torch.Tensor,
    steps: int,
) -> None:
    """out [bs, steps + 1] drafted ids (column 0 is the anchor); writes sample_ids[table_rows, :steps] = out[:, 1:] and,
    for rows whose pool top_k is 1, slot[table_rows, 1:steps + 1] = 0..steps-1."""
    bs = out.shape[0]
    if bs == 0:
        return
    assert (
        slot.dtype == torch.int32
        and sample_ids.dtype == torch.int32
        and out.stride(1) == 1
    )
    _walk_tail_kernel[(bs,)](
        out,
        out.stride(0),
        table_rows,
        pool_indices,
        top_k,
        slot,
        slot.stride(0),
        sample_ids,
        sample_ids.stride(0),
        steps,
        triton.next_power_of_2(max(steps, 2)),
        num_warps=1,
    )


# EXPERIMENT (TSW7_SCORE2=1): DFlash2's _score_edges in one launch (two codebook gathers, cat, mul, einsum, add).
# score[b, l, p, c] = unary[b, l, c] + bf16(sum_r bf16(pred[b, l, p, r] * hidden[b, l, r]) * succ[b, l, c, r]), with
# pred rows from the anchor (l = 0) or the previous step's candidates, as the torch spelling rounds them.
SCORE_ON = os.environ.get("TSW7_SCORE2") == "1"


@triton.jit
def _score_edges_kernel(
    PRED_TAB,
    SUCC_TAB,
    CAND,
    UNARY,
    HIDDEN,
    ANCHOR,
    OUT,
    L,
    TAB_STRIDE,
    HID_STRIDE,
    K: tl.constexpr,
    R: tl.constexpr,
):
    pid = tl.program_id(0)
    b = pid // L
    l = pid % L
    k = tl.arange(0, K)
    r = tl.arange(0, R)
    cand = tl.load(CAND + (b * L + l) * K + k).to(tl.int64)
    if l == 0:
        prev = tl.zeros([K], tl.int64) + tl.load(ANCHOR + b).to(tl.int64)
    else:
        prev = tl.load(CAND + (b * L + l - 1) * K + k).to(tl.int64)
    hid = tl.load(HIDDEN + (b * L + l) * HID_STRIDE + r)
    pred = tl.load(PRED_TAB + prev[:, None] * TAB_STRIDE + r[None, :])
    succ = tl.load(SUCC_TAB + cand[:, None] * TAB_STRIDE + r[None, :])
    ph = (pred.to(tl.float32) * hid.to(tl.float32)[None, :]).to(pred.dtype)
    pair = tl.dot(ph, tl.trans(succ)).to(pred.dtype).to(tl.float32)  # [p, c]
    unary = tl.load(UNARY + (b * L + l) * K + k).to(tl.float32)
    sc = pair + unary[None, :]
    tl.store(
        OUT + ((b * L + l) * K + k[:, None]) * K + k[None, :],
        sc.to(OUT.dtype.element_ty),
    )


def score_edges(
    pred_tab, succ_tab, candidate_ids, unary_logits, hidden, anchor_token_ids, top_k
):
    b, l, k = candidate_ids.shape
    r = pred_tab.shape[1]
    assert (
        k == top_k
        and pred_tab.stride(1) == 1
        and succ_tab.stride() == pred_tab.stride()
        and hidden.stride(-1) == 1
    )
    out_dtype = torch.promote_types(unary_logits.dtype, hidden.dtype)
    out = torch.empty((b, l, k, k), dtype=out_dtype, device=candidate_ids.device)
    cand = candidate_ids.contiguous()
    unary = unary_logits.contiguous()
    hid = hidden.reshape(b * l, r)
    _score_edges_kernel[(b * l,)](
        pred_tab,
        succ_tab,
        cand,
        unary,
        hid,
        anchor_token_ids.contiguous(),
        out,
        l,
        pred_tab.stride(0),
        hid.stride(0),
        k,
        r,
        num_warps=4,
    )
    return out


# EXPERIMENT (TSW7_PUBLISH_FUSE=1): RuntimeStates.publish_draft_window (int32 cast + row scatter + ready flags) in one launch.
PUBLISH_ON = os.environ.get("TSW7_PUBLISH_FUSE") == "1"


@triton.jit
def _publish_kernel(
    SLOTS,
    WIN,
    WIN_STRIDE,
    MAP,
    MAP_STRIDE,
    READY,
    W: tl.constexpr,
    WP: tl.constexpr,
    MARK: tl.constexpr,
):
    b = tl.program_id(0)
    slot = tl.load(SLOTS + b).to(tl.int64)
    j = tl.arange(0, WP)
    m = j < W
    v = tl.load(WIN + b * WIN_STRIDE + j, mask=m, other=0)
    tl.store(MAP + slot * MAP_STRIDE + j, v.to(MAP.dtype.element_ty), mask=m)
    if MARK:
        tl.store(READY + slot, tl.full([], 1, READY.dtype.element_ty))


def publish(slots, window, future_input_map, ready, mark):
    """future_input_map[slots] = window (cast to the map's dtype); ready[slots] = True when mark."""
    bs, w = window.shape
    if bs == 0:
        return
    assert (
        window.stride(1) == 1
        and future_input_map.stride(1) == 1
        and future_input_map.shape[1] == w
    )
    rd = ready.view(torch.uint8) if ready.dtype == torch.bool else ready
    _publish_kernel[(bs,)](
        slots,
        window,
        window.stride(0),
        future_input_map,
        future_input_map.stride(0),
        rd,
        w,
        triton.next_power_of_2(max(w, 2)),
        bool(mark),
        num_warps=1,
    )


# EXPERIMENT (TSW7_REPEAT_FUSE=1): Qwen4-Exp's first-layer hidden_states.repeat(1, hc) as one vectorized copy.
REPEAT_ON = os.environ.get("TSW7_REPEAT_FUSE") == "1"


@triton.jit
def _repeat_cols_kernel(
    X, X_STRIDE, Y, Y_STRIDE, H: tl.constexpr, N: tl.constexpr, BLOCK: tl.constexpr
):
    row = tl.program_id(0)
    blk = tl.program_id(1)
    o = blk * BLOCK + tl.arange(0, BLOCK)
    v = tl.load(X + row * X_STRIDE + o, mask=o < H)
    for c in tl.static_range(N):
        tl.store(Y + row * Y_STRIDE + c * H + o, v, mask=o < H)


def repeat_cols(x, n):
    rows, h = x.shape
    assert x.stride(1) == 1
    y = torch.empty((rows, n * h), dtype=x.dtype, device=x.device)
    if rows:
        block = 1024
        _repeat_cols_kernel[(rows, triton.cdiv(h, block))](
            x, x.stride(0), y, y.stride(0), h, n, block, num_warps=4
        )
    return y


# EXPERIMENT (TSW7_DCONV_FUSE=1): DFlash2's second grouped conv of each sublayer (DFlashGroupedConv.finish) folded into
# the residual add + RMSNorm that follows it. Same arithmetic as _grouped_conv_kernel (conv in fp32, rounded to the
# activation dtype) followed by _rmsnorm_kernel's residual path (one row per program, BLOCK = next_pow2(C), 4 warps).
DCONV_ON = os.environ.get("TSW7_DCONV_FUSE") == "1"


@triton.jit
def _conv_add_rmsnorm_kernel(
    x_ptr,
    delta_ptr,
    base_ptr,
    residual_ptr,
    weight_ptr,
    out_ptr,
    residual_out_ptr,
    x_stride_row,
    delta_stride_row,
    delta_stride_tap,
    base_stride_tap,
    n_cols: tl.constexpr,
    eps: tl.constexpr,
    BLOCK: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    TAPS: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < n_cols
    groups = offs // GROUP_SIZE
    position = row % BLOCK_SIZE
    delta_row = delta_ptr + row * delta_stride_row
    acc = (
        tl.load(base_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        + tl.load(delta_row + groups, mask=mask, other=0.0).to(tl.float32)
    ) * tl.load(x_ptr + row * x_stride_row + offs, mask=mask, other=0.0).to(tl.float32)
    for tap in tl.static_range(1, TAPS):
        if position >= tap:
            coefficient = tl.load(
                base_ptr + tap * base_stride_tap + offs, mask=mask, other=0.0
            ).to(tl.float32) + tl.load(
                delta_row + tap * delta_stride_tap + groups, mask=mask, other=0.0
            ).to(
                tl.float32
            )
            acc += coefficient * tl.load(
                x_ptr + (row - tap) * x_stride_row + offs, mask=mask, other=0.0
            ).to(tl.float32)
    x = acc.to(residual_out_ptr.dtype.element_ty).to(tl.float32)
    row_offsets = row * n_cols + offs
    residual = tl.load(residual_ptr + row_offsets, mask=mask, other=0.0).to(tl.float32)
    x += residual
    tl.store(residual_out_ptr + row_offsets, x, mask=mask)
    variance = tl.sum(x * x, axis=0) / n_cols
    x *= tl.rsqrt(variance + eps)
    weight = tl.load(weight_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    tl.store(out_ptr + row_offsets, x * weight, mask=mask)


def conv_add_rmsnorm(x, delta, base, block_size, group_size, residual, weight, eps):
    """norm(conv(x) + residual), conv(x) + residual: DFlash2 grouped conv (x [T, C], delta [T, taps, groups] any strides,
    base [taps, C]) rounded to x's dtype, then rmsnorm's residual path."""
    rows, c = x.shape
    taps = base.shape[0]
    assert (
        x.stride(1) == 1
        and base.stride(1) == 1
        and residual.is_contiguous()
        and residual.shape == x.shape
    )
    assert (
        delta.shape[0] == rows
        and delta.shape[1] == taps
        and delta.shape[2] * group_size == c
    )
    out = torch.empty_like(x)
    residual_out = torch.empty_like(x)
    if rows:
        _conv_add_rmsnorm_kernel[(rows,)](
            x,
            delta,
            base,
            residual,
            weight.contiguous(),
            out,
            residual_out,
            x.stride(0),
            delta.stride(0),
            delta.stride(1),
            base.stride(0),
            c,
            eps,
            triton.next_power_of_2(c),
            block_size,
            group_size,
            taps,
            num_warps=4,
        )
    return out, residual_out


# EXPERIMENT (TSW7_DRAFT_NORM_GEMV=1): conv_add_rmsnorm and the w8a8f GEMV that consumes it (the next DFlash2 conv's
# kernel_projection) as one launch: w8a8_decode.conv_add_rmsnorm_w8a8 (norm rows -> grid barrier -> GEMV), bitwise
# equal to conv_add_rmsnorm -> the gemm dispatch (draftnorm/dn_bench.py: 9.3 -> 6.4 us per boundary, 9 per step).
DRAFT_NORM_GEMV_ON = os.environ.get("TSW7_DRAFT_NORM_GEMV") == "1"


def conv_add_rmsnorm_proj(
    x, delta, base, block_size, group_size, residual, weight, eps, proj
):
    """(proj(out)[0], out, residual_out) for conv_add_rmsnorm's (out, residual_out) when the gemm dispatch would run
    this ReplicatedLinear on w8a8f (tokenspeed_kernel.ops.gemm.mm: W8 copy, no W4 copy, TSW7_W8A8=1) and the merged
    kernel takes the shape; else None."""
    w = getattr(proj, "weight", None)
    w8 = getattr(w, "_tsw7_w8", None)
    qm = getattr(proj, "quant_method", None)
    if (
        w8 is None
        or w8[2] != 32
        or getattr(w, "_tsw7_w4", None) is not None
        or os.environ.get("TSW7_W8A8") != "1"
        or getattr(proj, "bias", None) is not None
        or type(qm).__name__ != "UnquantizedLinearMethod"
        or getattr(qm, "batch_invariant", False)
        or x.dtype != torch.bfloat16
        or x.stride(1) != 1
        or delta.stride(2) != 1
        or not residual.is_contiguous()
    ):
        return None
    from tokenspeed_kernel.selection import resolve_kernel_override
    from tokenspeed_kernel_amd.ops.gfx120x.gemm import w8a8_decode as _w8a8

    if resolve_kernel_override("gemm", "mm", None) is not None:
        return None
    m, k = x.shape
    if not _w8a8.norm_gemv_supported(m, w8[0].shape[0], k, base.shape[0], x.device):
        return None
    return _w8a8.conv_add_rmsnorm_w8a8(
        x,
        delta,
        base,
        block_size,
        group_size,
        residual,
        weight.contiguous(),
        eps,
        w8[0],
        w8[1],
    )


# EXPERIMENT (TSW7_GLUE2=1): two-op tails as one launch each: the drafter's anchor ids (cast + clamp) and the accepted
# lengths the drafter continues from (clone + clamp of the decode rows).
GLUE2_ON = os.environ.get("TSW7_GLUE2") == "1"


@triton.jit
def _clamp_rows_kernel(X, X_STRIDE, Y, N, LO, HI, START, STOP, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = i < N
    v = tl.load(X + i * X_STRIDE, mask=m, other=0).to(Y.dtype.element_ty)
    inside = (i >= START) & (i < STOP)
    v = tl.where(inside, tl.minimum(tl.maximum(v, LO), HI), v)
    tl.store(Y + i, v, mask=m)


def clamp_rows(x, out_dtype, lo, hi, start=0, stop=None):
    """y = x cast to out_dtype, clamped to [lo, hi] on rows [start, stop) (all rows by default); x is 1-D, any stride."""
    n = x.shape[0]
    y = torch.empty((n,), dtype=out_dtype, device=x.device)
    if n:
        _clamp_rows_kernel[(triton.cdiv(n, 256),)](
            x,
            x.stride(0),
            y,
            n,
            lo,
            hi,
            start,
            n if stop is None else stop,
            256,
            num_warps=1,
        )
    return y


# EXPERIMENT (TSW7_NOP_NODES=k): k empty kernels after each GDN layer's mixer, to measure what one extra graph node
# costs in the decode step on this stack.
NOP_NODES = int(os.environ.get("TSW7_NOP_NODES", "0") or 0)
_NOP_BUF = {}


@triton.jit
def _nop_kernel(P):
    tl.store(P + tl.program_id(0), 1)


def nop_nodes(device):
    buf = _NOP_BUF.get(str(device))
    if buf is None:
        buf = _NOP_BUF[str(device)] = torch.zeros(64, dtype=torch.int32, device=device)
    for _ in range(NOP_NODES):
        _nop_kernel[(1,)](buf, num_warps=1)


# EXPERIMENT (TSW7_TAP_HC3=1): the capture layer's hc3 also writes its mixed rows into the drafter's tap block, which
# removes the tap copy kernel. The model loop puts the target view here; hc3 consumes it and marks "done".
TAP_HC3 = os.environ.get("TSW7_TAP_HC3") == "1"
TAP_PENDING: dict = {}

# EXPERIMENT (TSW7_HC3_ROUTE=1, with TSW7_HC3 + TSW7_ROUTE): a MoE layer's pre-MLP hc3 also runs the router
# (gemm/hc3_decode.py, one launch less per MoE layer). The decoder layer puts the router arguments here ("req"); hc3
# consumes them and leaves "out" = (mixed, routed) for the MoE block's _tsw7_route, which matches it by data pointer.
HC3_ROUTE = os.environ.get("TSW7_HC3_ROUTE") == "1"
HC3_ROUTE_PENDING: dict = {}
