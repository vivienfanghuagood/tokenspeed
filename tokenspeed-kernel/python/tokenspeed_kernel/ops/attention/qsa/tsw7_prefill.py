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

"""EXPERIMENT (TSW7_QSA_PF=1): query-tiled union QSA sparse attention for prefill/extend on RDNA3.

The stock Triton kernel runs one program per (query row, KV head) and gathers that row's own <= token_topk + 3
selected slots, so only GROUP (8) of the 16 WMMA rows do work and consecutive queries re-gather almost the same KV.

Here QT consecutive query rows of one request form a tile of QT * GROUP WMMA rows per KV head:
  1. ``_pf_union_kernel`` (one program per tile) builds the sorted union of the tile's selected logical blocks plus
     each row's in-progress (suffix) block, with a per-block membership word: bit j = row j selected the (complete)
     block, bit QT + j = the block is row j's suffix block.
  2. ``_pf_attn_kernel`` (one program per (KV head, tile)) walks the union in BLOCK_N-token steps, maps logical tokens
     to physical slots through the page table, gathers K/V once for the whole tile and masks every (row, token) pair
     with exactly the rule of ``_qwen4_exp_qsa_selected_slot(s|_rows)_kernel``:
       token t of block b is in row r's set  <=>  t <= pos(r) and page > 0 and
           (b selected by r and 0 <= b < complete(r))  or  (b == complete(r) and t % RATIO < RATIO - 1).
     The online softmax is the stock kernel's arithmetic (exp2, bf16 P, fp32 accumulators); only the order in which
     keys are summed changes (ascending logical position instead of score order).

KV stays bf16. The path runs only for pure-extend batches with at least TSW7_QSA_PF_MIN query rows (default 1024),
bf16 Q/K/V, equal K/V head dims, and no FP8/FP4 scales; anything else returns None and the stock path runs.
TSW7_QSA_PFDUMP=<prefix> saves the inputs of large prefill calls (for the offline kernel compare).
"""

from __future__ import annotations

import os

import torch
from tokenspeed_kernel._triton import tl, triton

LOG2E = 1.4426950408889634


@triton.jit
def _pf_union_kernel(
    selected_blocks,
    complete_blocks,
    positions,
    request_indices,
    page_table,
    tile_row0,
    tile_rows,
    upk,
    uslot,
    ucnt,
    stride_b_n,
    stride_pt,
    stride_u,
    nblk,
    QT: tl.constexpr,
    TOPK_BLOCKS: tl.constexpr,
    TOPK_P2: tl.constexpr,
    CH: tl.constexpr,
    RATIO: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
):
    # Per tile: the ascending union of the rows' selected complete blocks and suffix blocks. upk = block << 2QT | word
    # (bit j: row j selected the block, bit QT + j: it is row j's suffix block); uslot = physical slot of the block's
    # first token (blocks never straddle a page: PAGE_SIZE % RATIO == 0), -1 when the page is not mapped (page <= 0).
    tile = tl.program_id(0)
    row0 = tl.load(tile_row0 + tile).to(tl.int64)
    nrows = tl.load(tile_rows + tile)
    req = tl.load(request_indices + row0).to(tl.int64)
    cols = tl.arange(0, TOPK_P2)
    base = tile.to(tl.int64) * stride_u
    total = 0
    # Bins in CH-wide chunks keep the per-chunk histograms in registers; the block lists re-read from cache.
    for b0 in range(0, nblk, CH):
        bins = b0 + tl.arange(0, CH)
        word = tl.zeros([CH], tl.int32)
        for j in tl.static_range(QT):
            live = j < nrows
            r = row0 + j
            comp = tl.load(complete_blocks + r, mask=live, other=0).to(tl.int32)
            pos = tl.load(positions + r, mask=live, other=-1).to(tl.int32)
            bid = tl.load(
                selected_blocks + r * stride_b_n + cols,
                mask=(cols < TOPK_BLOCKS) & live,
                other=-1,
            ).to(tl.int32)
            ok = (bid >= b0) & (bid < b0 + CH) & (bid < comp)
            hist = tl.histogram(tl.where(ok, bid - b0, 0), CH, mask=ok)
            word |= tl.where(hist > 0, 1 << j, 0)
            # The in-progress compression group (suffix columns) of row j.
            suf = live & (comp * RATIO <= pos)
            word |= tl.where((bins == comp) & suf, 1 << (QT + j), 0)
        nz = word != 0
        idx = total + tl.cumsum(nz.to(tl.int32), axis=0) - 1
        page = tl.load(
            page_table + req * stride_pt + (bins * RATIO) // PAGE_SIZE, mask=nz, other=0
        ).to(tl.int64)
        slot = tl.where(page > 0, page * PAGE_SIZE + (bins * RATIO) % PAGE_SIZE, -1)
        tl.store(upk + base + idx, (bins << (2 * QT)) | word, mask=nz)
        tl.store(uslot + base + idx, slot.to(tl.int32), mask=nz)
        total += tl.sum(nz.to(tl.int32), axis=0)
    tl.store(ucnt + tile, total)


@triton.jit
def _pf_attn3_kernel(
    q,
    k_cache,
    v_cache,
    output,
    upk,
    uslot,
    ucnt,
    tile_row0,
    tile_rows,
    positions,
    scale_log2,
    num_tiles,
    stride_q_n,
    stride_q_h,
    stride_k_n,
    stride_k_h,
    stride_v_n,
    stride_v_h,
    stride_o_n,
    stride_o_h,
    stride_u,
    QT: tl.constexpr,
    GROUP: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    VALUE_DIM: tl.constexpr,
    BLOCK_N: tl.constexpr,
    RATIO: tl.constexpr,
    NC: tl.constexpr,
    PF: tl.constexpr,  # 0: none, 1: entries + K/V one step ahead, 2: entries one step ahead
):
    # q.k and p.v are batched dots over NC head-dim chunks ([NC, M, HEAD_DIM / NC] x [NC, HEAD_DIM / NC, BLOCK_N]
    # summed over the chunk axis; [NC, M, BLOCK_N] x [NC, BLOCK_N, VALUE_DIM / NC]), so the warps split the head dim
    # and no warp holds a full 256-wide Q row or V tile. PF=2 (default): the next step's union entries are loaded one
    # step ahead, so each step's K/V gathers issue at once instead of after an entry-load round trip. PF=1 also
    # prefetches the K/V rows (spills at 4 warps, slower).
    kv_head = tl.program_id(0)
    # Later tiles see more context (larger unions); start them first.
    tile = num_tiles - 1 - tl.program_id(1)
    M: tl.constexpr = QT * GROUP
    DC: tl.constexpr = HEAD_DIM // NC
    VC: tl.constexpr = VALUE_DIM // NC
    WB: tl.constexpr = 2 * QT
    NB: tl.constexpr = BLOCK_N // RATIO
    row0 = tl.load(tile_row0 + tile).to(tl.int64)
    nrows = tl.load(tile_rows + tile)
    r = tl.arange(0, M)
    j = r // GROUP
    h = r % GROUP
    live = j < nrows
    qrow = row0 + j
    pos = tl.load(positions + qrow, mask=live, other=-1).to(tl.int32)
    c = tl.arange(0, NC)
    dd = tl.arange(0, DC)
    vv = tl.arange(0, VC)
    q3 = tl.load(
        q
        + qrow[None, :, None] * stride_q_n
        + (kv_head * GROUP + h)[None, :, None] * stride_q_h
        + (c[:, None, None] * DC + dd[None, None, :]),
        mask=live[None, :, None],
        other=0.0,
    )
    cnt = tl.load(ucnt + tile)
    nb = tl.arange(0, BLOCK_N)
    bi = nb // RATIO
    ti = nb % RATIO
    suffix_ok = (ti < RATIO - 1).to(tl.int32)
    ubase = tile.to(tl.int64) * stride_u
    k_off = kv_head * stride_k_h + (c[:, None, None] * DC + dd[None, :, None])
    v_off = kv_head * stride_v_h + (c[:, None, None] * VC + vv[None, None, :])
    m_i = tl.full([M], float("-inf"), tl.float32)
    l_i = tl.zeros([M], tl.float32)
    acc = tl.zeros([NC, M, VC], tl.float32)
    if PF == 2:
        em_n = bi < cnt
        pk_n = tl.load(upk + ubase + bi, mask=em_n, other=0)
        sb_n = tl.load(uslot + ubase + bi, mask=em_n, other=-1)
    if PF == 1:
        em_n = bi < cnt
        pk_n = tl.load(upk + ubase + bi, mask=em_n, other=0)
        sb_n = tl.load(uslot + ubase + bi, mask=em_n, other=-1)
        slot_n = tl.where(sb_n >= 0, sb_n.to(tl.int64) + ti, 1)
        k_n = tl.load(k_cache + slot_n[None, None, :] * stride_k_n + k_off)
        v_n = tl.load(v_cache + slot_n[None, :, None] * stride_v_n + v_off)
    for e0 in range(0, cnt, NB):
        if PF == 2:
            # Entries prefetched one step ahead; K/V of this step issued right away.
            pk = pk_n
            sb = sb_n
            e_n = e0 + NB + bi
            em_n = e_n < cnt
            pk_n = tl.load(upk + ubase + e_n, mask=em_n, other=0)
            sb_n = tl.load(uslot + ubase + e_n, mask=em_n, other=-1)
            slot = tl.where(sb >= 0, sb.to(tl.int64) + ti, 1)
            k3 = tl.load(k_cache + slot[None, None, :] * stride_k_n + k_off)
            v3 = tl.load(v_cache + slot[None, :, None] * stride_v_n + v_off)
        elif PF == 1:
            pk = pk_n
            sb = sb_n
            k3 = k_n
            v3 = v_n
            e_n = e0 + NB + bi
            em_n = e_n < cnt
            pk_n = tl.load(upk + ubase + e_n, mask=em_n, other=0)
            sb_n = tl.load(uslot + ubase + e_n, mask=em_n, other=-1)
            slot_n = tl.where(sb_n >= 0, sb_n.to(tl.int64) + ti, 1)
            k_n = tl.load(k_cache + slot_n[None, None, :] * stride_k_n + k_off)
            v_n = tl.load(v_cache + slot_n[None, :, None] * stride_v_n + v_off)
        else:
            e = e0 + bi
            em = e < cnt
            pk = tl.load(upk + ubase + e, mask=em, other=0)
            sb = tl.load(uslot + ubase + e, mask=em, other=-1)
            slot = tl.where(sb >= 0, sb.to(tl.int64) + ti, 1)
            k3 = tl.load(k_cache + slot[None, None, :] * stride_k_n + k_off)
            v3 = tl.load(v_cache + slot[None, :, None] * stride_v_n + v_off)
        # Padding entries (pk = 0) carry an empty word and sb = -1, so every row masks them.
        word = pk & ((1 << WB) - 1)
        t = (pk >> WB) * RATIO + ti
        scores = tl.sum(tl.dot(q3, k3), axis=0) * scale_log2
        sel = (word[None, :] >> j[:, None]) | (
            (word[None, :] >> (QT + j[:, None])) & suffix_ok[None, :]
        )
        member = ((sel & 1) != 0) & (t[None, :] <= pos[:, None]) & (sb >= 0)[None, :]
        scores = tl.where(member, scores, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(scores, axis=1))
        # Rows with no member so far keep m = -inf; avoid -inf - -inf.
        m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
        alpha = tl.exp2(m_i - m_safe)
        p = tl.exp2(scores - m_safe[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)
        p3 = tl.broadcast_to(p.to(q3.dtype)[None, :, :], [NC, M, BLOCK_N])
        acc = acc * alpha[None, :, None] + tl.dot(p3, v3.to(q3.dtype))
        m_i = m_new
    out = acc / tl.where(l_i > 0, l_i, 1.0)[None, :, None]
    tl.store(
        output
        + qrow[None, :, None] * stride_o_n
        + (kv_head * GROUP + h)[None, :, None] * stride_o_h
        + (c[:, None, None] * VC + vv[None, None, :]),
        out.to(output.dtype.element_ty),
        mask=live[None, :, None],
    )


def _tiles(offsets, qt, device):
    key = (tuple(offsets), qt, str(device))
    hit = _TILE_CACHE.get(key)
    if hit is not None:
        return hit
    r0, nr = [], []
    for s, e in zip(offsets[:-1], offsets[1:]):
        for a in range(s, e, qt):
            r0.append(a)
            nr.append(min(qt, e - a))
    t = torch.tensor([r0, nr], dtype=torch.int32).to(device, non_blocking=True)
    if len(_TILE_CACHE) > 64:
        _TILE_CACHE.clear()
    _TILE_CACHE[key] = (t[0], t[1], len(r0))
    return _TILE_CACHE[key]


_TILE_CACHE: dict = {}
_UNION_CH = 512
_LAST: dict = {}


def tsw7_pf_union(
    selected_blocks,
    complete_blocks,
    positions,
    request_indices,
    page_table,
    row0,
    nrows,
    ntiles,
    *,
    qt,
    topk_blocks,
    nblk,
    ratio,
    page_size,
):
    """Per tile: packed union entries (block << 2qt | membership word), first-token slots and the union size."""
    dev = selected_blocks.device
    upk = torch.empty((ntiles, nblk), dtype=torch.int32, device=dev)
    uslot = torch.empty((ntiles, nblk), dtype=torch.int32, device=dev)
    ucnt = torch.empty((ntiles,), dtype=torch.int32, device=dev)
    _LAST["union"] = _pf_union_kernel[(ntiles,)](
        selected_blocks,
        complete_blocks,
        positions,
        request_indices,
        page_table,
        row0,
        nrows,
        upk,
        uslot,
        ucnt,
        selected_blocks.stride(0),
        page_table.stride(0),
        upk.stride(0),
        nblk,
        QT=qt,
        TOPK_BLOCKS=topk_blocks,
        TOPK_P2=triton.next_power_of_2(topk_blocks),
        CH=_UNION_CH,
        RATIO=ratio,
        PAGE_SIZE=page_size,
        num_warps=4,
    )
    return upk, uslot, ucnt


def tsw7_pf_attention(
    q,
    k_cache,
    v_cache,
    selected_blocks,
    complete_blocks,
    positions,
    request_indices,
    page_table,
    *,
    page_size: int,
    ratio: int,
    token_topk: int,
    offsets,
    max_seq_len: int,
    scale: float,
    qt: int | None = None,
    block_n: int | None = None,
    num_warps: int | None = None,
    nc: int | None = None,
    pf: int | None = None,
    num_stages: int | None = None,
    out=None,
):
    """Union attention over the logical selection (see module doc). Returns [rows, heads, value_dim]."""
    rows, num_heads, head_dim = q.shape
    kv_heads = k_cache.shape[1]
    value_dim = v_cache.shape[-1]
    group = num_heads // kv_heads
    qt = qt or _env_int("TSW7_QSA_PF_QT", 4)
    block_n = block_n or _env_int("TSW7_QSA_PF_BN", 16)
    num_warps = num_warps or _env_int("TSW7_QSA_PF_NW", 4)
    nc = nc or _env_int("TSW7_QSA_PF_NC", 4)
    pf = _env_int("TSW7_QSA_PF_PF", 2) if pf is None else pf
    num_stages = num_stages or _env_int("TSW7_QSA_PF_NS", 1)
    # Union bins cover every block below the longest request (a multiple of the bin chunk, not a constexpr, so one
    # compiled union kernel serves every context length).
    nblk = triton.cdiv(triton.cdiv(max_seq_len, ratio), _UNION_CH) * _UNION_CH
    topk_blocks = token_topk // ratio
    if (nblk << (2 * qt)) > 2**31 or 2 * qt > 30:
        return None  # packed union entries would overflow int32
    row0, nrows, ntiles = _tiles(offsets, qt, q.device)
    upk, uslot, ucnt = tsw7_pf_union(
        selected_blocks,
        complete_blocks,
        positions,
        request_indices,
        page_table,
        row0,
        nrows,
        ntiles,
        qt=qt,
        topk_blocks=topk_blocks,
        nblk=nblk,
        ratio=ratio,
        page_size=page_size,
    )
    if out is None:
        out = q.new_empty((rows, num_heads, value_dim))
    _LAST["attn"] = _pf_attn3_kernel[(kv_heads, ntiles)](
        q,
        k_cache,
        v_cache,
        out,
        upk,
        uslot,
        ucnt,
        row0,
        nrows,
        positions,
        scale * LOG2E,
        ntiles,
        q.stride(0),
        q.stride(1),
        k_cache.stride(0),
        k_cache.stride(1),
        v_cache.stride(0),
        v_cache.stride(1),
        out.stride(0),
        out.stride(1),
        upk.stride(0),
        QT=qt,
        GROUP=group,
        HEAD_DIM=head_dim,
        VALUE_DIM=value_dim,
        BLOCK_N=block_n,
        RATIO=ratio,
        NC=nc,
        PF=int(pf),
        num_warps=num_warps,
        num_stages=num_stages,
    )
    return out


def _env_int(name, default):
    v = os.environ.get(name)
    return int(v) if v else default


_DUMP_N = [0]


def _dump(prefix, q, k_cache, v_cache, topk_indices, selection, layout, meta, lengths):
    from tokenspeed.runtime.layers.attention.qsa.slot_expansion import physical_slots

    rows = q.shape[0]
    if not os.path.exists(prefix + ".arm"):
        return
    want = os.environ.get("TSW7_QSA_PFDUMP_IDX", "0,4,9,10,14,19,20,24,29")
    idx = _DUMP_N[0]
    _DUMP_N[0] += 1
    if idx not in {int(x) for x in want.split(",")}:
        return
    slots = physical_slots(topk_indices)
    ps = layout.full_kernel_page_size
    reqs = sorted(set(layout.request_indices[:rows].tolist()))
    max_seq = max(lengths.seq_lens)
    npages = triton.cdiv(max_seq, ps)
    pt = layout.full_page_table[reqs, :npages].to(torch.int64)
    pages = torch.unique(pt[pt > 0])
    sl = (pages[:, None] * ps + torch.arange(ps, device=pages.device)[None, :]).reshape(
        -1
    )
    torch.save(
        {
            "q": q.detach().clone(),
            "slots": slots.detach().clone(),
            "selected_blocks": selection.selected_blocks[:rows].clone(),
            "complete_blocks": layout.complete_blocks[:rows].clone(),
            "positions": layout.logical_positions[:rows].clone(),
            "request_indices": layout.request_indices[:rows].clone(),
            "reqs": reqs,
            "page_table": pt,
            "pages": pages,
            "k_pages": k_cache[sl].clone(),
            "v_pages": v_cache[sl].clone(),
            "page_size": ps,
            "ratio": selection.block_size,
            "offsets": tuple(meta.query_start_loc),
            "seq_lens": tuple(lengths.seq_lens),
            "call": idx,
        },
        f"{prefix}.{idx}.pt",
    )


def maybe_prefill(
    q,
    k_cache,
    v_cache,
    topk_indices,
    selection,
    layout,
    meta,
    *,
    scale,
    k_scale,
    v_scale,
    lengths,
):
    """Run the union path for a large pure-extend call, or return None for the stock path."""
    rows = q.shape[0]
    if lengths is None or lengths.rows != rows:
        return None
    dump = os.environ.get("TSW7_QSA_PFDUMP")
    if dump and rows >= 2048:
        _dump(dump, q, k_cache, v_cache, topk_indices, selection, layout, meta, lengths)
    if os.environ.get("TSW7_QSA_PF") != "1" or torch.cuda.is_current_stream_capturing():
        return None
    if rows < int(os.environ.get("TSW7_QSA_PF_MIN", "1024")):
        return None
    if not (
        q.dtype == torch.bfloat16
        and k_cache.dtype == torch.bfloat16
        and v_cache.dtype == torch.bfloat16
        and k_scale is None
        and v_scale is None
        and q.shape[-1] == v_cache.shape[-1]
        and triton.next_power_of_2(q.shape[-1]) == q.shape[-1]
        and q.shape[1] % k_cache.shape[1] == 0
        and triton.next_power_of_2(q.shape[1] // k_cache.shape[1])
        == q.shape[1] // k_cache.shape[1]
        and q.shape[-1] % 64 == 0
        and q.stride(-1) == 1
        and k_cache.stride(-1) == 1
        and v_cache.stride(-1) == 1
        and selection.block_size == 4
        and layout.full_kernel_page_size % selection.block_size == 0
    ):
        return None
    from tokenspeed.runtime.layers.attention.qsa.slot_expansion import DeferredQSASlots

    if isinstance(topk_indices, DeferredQSASlots):
        token_topk = topk_indices.token_topk
    else:
        token_topk = topk_indices.shape[1] - selection.block_size + 1
    blocks = selection.selected_blocks[:rows]
    if (
        token_topk % selection.block_size
        or blocks.shape[1] * selection.block_size < token_topk
    ):
        return None
    return tsw7_pf_attention(
        q,
        k_cache,
        v_cache,
        blocks,
        layout.complete_blocks[:rows],
        layout.logical_positions[:rows],
        layout.request_indices[:rows],
        layout.full_page_table,
        page_size=layout.full_kernel_page_size,
        ratio=selection.block_size,
        token_topk=token_topk,
        offsets=meta.query_start_loc,
        max_seq_len=max(lengths.seq_lens),
        scale=scale,
    )
