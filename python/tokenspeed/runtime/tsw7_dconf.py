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

"""EXPERIMENT (TSW7_DCONF): DFlash2 draft-confidence cut, GPU-only inside the fixed-width graph.

The drafter records, per request (pool-indexed), the running product of the selector's
probabilities of its picks (softmax over the K lanes out of the previous pick's lane, as
Strata's df2_select). A window of T rows keeps the drafts whose running product is still
>= TSW7_DCONF; verify clamps the accepted width to T (greedy: the bonus is the target's
own token at row T-1, so output is unchanged in distribution for greedy rows).

TSW7_DCONF_STATS=1 accumulates a histogram [threshold, T, raw accept width] to estimate
the cut's effect without applying it (printed with TSW7_STEP_TIMING).
"""

import os

import torch

THR = float(os.environ.get("TSW7_DCONF", "0") or 0.0)
STATS = os.environ.get("TSW7_DCONF_STATS") == "1"
ON = THR > 0.0 or STATS
FUSED = os.environ.get("TSW7_DCONF_FUSED", "1") == "1"
STATS_THR = (0.1, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.6)

_st = {}


def _state(device, n_pool, steps):
    s = _st.get("s")
    if s is None:
        s = {
            "cum": torch.ones(n_pool, steps, dtype=torch.float32, device=device),
            "thr": torch.tensor(STATS_THR, dtype=torch.float32, device=device),
            "hist": torch.zeros(
                len(STATS_THR), steps + 2, steps + 2, dtype=torch.int64, device=device
            ),
            "steps": steps,
        }
        _st["s"] = s
    return s


def write_conf(candidate_ids, scores, out, table_rows, n_pool):
    """candidate_ids [bs,S,K], scores [bs,S,K,K] (prev lane, next lane), out [bs,S+1]."""
    bs, S, K = candidate_ids.shape
    s = _state(candidate_ids.device, n_pool, S)
    if (
        FUSED
        and candidate_ids.is_contiguous()
        and scores.is_contiguous()
        and out.stride(1) == 1
    ):
        _write_conf_kernel[(bs,)](
            candidate_ids,
            scores,
            out,
            out.stride(0),
            table_rows,
            s["cum"],
            S,
            K,
            triton.next_power_of_2(S),
            num_warps=1,
        )
        return
    ids = candidate_ids.to(torch.int64)
    tok = out[:bs, 1 : S + 1].to(torch.int64)
    lane = (ids == tok.unsqueeze(-1)).to(torch.int32).argmax(dim=-1)  # [bs,S]
    prev = torch.cat([torch.zeros_like(lane[:, :1]), lane[:, :-1]], dim=1)
    row = (
        scores.gather(2, prev.view(bs, S, 1, 1).expand(bs, S, 1, K)).squeeze(2).float()
    )
    p = torch.softmax(row, dim=-1).gather(2, lane.unsqueeze(-1)).squeeze(-1)
    s["cum"].index_copy_(0, table_rows.to(torch.int64), torch.cumprod(p, dim=1))


def window_rows(pool_indices):
    """Rows kept per request: 1 + #drafts whose running product >= THR."""
    s = _st.get("s")
    if s is None or THR <= 0.0:
        return None
    cum = s["cum"].index_select(0, pool_indices.to(torch.int64))
    return 1 + (cum >= THR).sum(dim=1, dtype=torch.int32)


def on_verify(accept_lengths, pool_indices):
    s = _st.get("s")
    if s is None:
        return accept_lengths
    if FUSED and not STATS and THR > 0.0 and accept_lengths.is_contiguous():
        S = s["cum"].shape[1]
        _clamp_kernel[(pool_indices.shape[0],)](
            pool_indices,
            s["cum"],
            accept_lengths,
            S,
            THR,
            triton.next_power_of_2(S),
            num_warps=1,
        )
        return accept_lengths
    pi = pool_indices.to(torch.int64)
    cum = s["cum"].index_select(0, pi)  # [rows,S]
    if STATS:
        th = s["thr"]
        t_hyp = 1 + (cum.unsqueeze(1) >= th.view(1, -1, 1)).sum(dim=2)  # [rows,nthr]
        rows = cum.shape[0]
        ti = torch.arange(th.numel(), device=cum.device).view(1, -1).expand(rows, -1)
        acc = (
            accept_lengths.to(torch.int64)
            .clamp(0, s["steps"] + 1)
            .view(-1, 1)
            .expand_as(t_hyp)
        )
        s["hist"].index_put_(
            (ti.reshape(-1), t_hyp.reshape(-1), acc.reshape(-1)),
            torch.ones(t_hyp.numel(), dtype=torch.int64, device=cum.device),
            accumulate=True,
        )
    if THR > 0.0:
        t = 1 + (cum >= THR).sum(dim=1, dtype=torch.int32)
        torch.minimum(accept_lengths, t.to(accept_lengths.dtype), out=accept_lengths)
    return accept_lengths


def report():
    s = _st.get("s")
    if s is None or not STATS:
        return None
    h = s["hist"].cpu().double()
    n = h[0].sum().item()
    if n == 0:
        return None
    S2 = h.shape[1]
    tv = torch.arange(S2, dtype=torch.float64)
    parts = []
    for i, th in enumerate(STATS_THR):
        hi = h[i]
        mean_t = (hi.sum(1) * tv).sum().item() / n
        acc_raw = (hi.sum(0) * tv).sum().item() / n
        acc_cut = (hi * torch.minimum(tv.view(-1, 1), tv.view(1, -1))).sum().item() / n
        parts.append(f"{th}:T{mean_t:.2f}/acc{acc_cut:.2f}")
    if os.environ.get("TSW7_DCONF_RESET") == "1":
        with torch.inference_mode():
            s["hist"].zero_()
    return f"TSW7_DCONF n={int(n)} raw_acc {acc_raw:.2f} " + " ".join(parts)


def prepare(pool_indices, n, n_pool):
    """Before a uniform-width decode forward: per-token keep mask [bs*n] (row j of request b kept iff j < T_b)."""
    if THR <= 0.0:
        return
    s = _state(pool_indices.device, n_pool, n - 1)
    bs = pool_indices.shape[0]
    if "tokmask" not in s:  # fixed address: captured graphs keep reading it
        s["tokmask"] = torch.ones(
            n_pool * n, dtype=torch.int32, device=pool_indices.device
        )
        s["ar"] = torch.arange(n, dtype=torch.int32, device=pool_indices.device)
    if FUSED:
        _prepare_kernel[(bs,)](
            pool_indices,
            s["cum"],
            s["tokmask"],
            n,
            n - 1,
            THR,
            triton.next_power_of_2(n),
            num_warps=1,
        )
    else:
        t = window_rows(pool_indices)
        s["tokmask"][: bs * n].view(bs, n).copy_(s["ar"].view(1, n) < t.view(bs, 1))
    s["mask_t"] = bs * n


def clear():
    s = _st.get("s")
    if s is not None:
        s["mask_t"] = -1


def token_mask(t):
    s = _st.get("s")
    if s is None or s.get("mask_t", -1) != t:
        return None
    return s["tokmask"][:t]


import triton
import triton.language as tl


@triton.jit
def _write_conf_kernel(
    CID, SC, OUT, OS, ROWS, CUM, S, K: tl.constexpr, SP: tl.constexpr
):
    # One request: lane[s] = first k with cid[s,k] == out[s+1] (else 0); p[s] = softmax(scores[s, lane[s-1], :])[lane[s]];
    # cum[row, s] = prod_{j<=s} p[j]   (same math as the torch path).
    b = tl.program_id(0)
    si = tl.arange(0, SP)
    ki = tl.arange(0, K)
    sm = si < S
    ids = tl.load(
        CID + (b * S + si[:, None]) * K + ki[None, :], mask=sm[:, None], other=-1
    )
    tok = tl.load(OUT + b * OS + 1 + si, mask=sm, other=-2).to(ids.dtype)
    hit = (ids == tok[:, None]) & sm[:, None]
    lane = tl.min(tl.where(hit, ki[None, :], K), 1)
    lane = tl.where(lane == K, 0, lane)
    prev = tl.where(si == 0, 0, 0)
    # prev[s] = lane[s-1]: shift via a [SP, SP] selection
    sj = tl.arange(0, SP)
    prev = tl.sum(tl.where(sj[None, :] == si[:, None] - 1, lane[None, :], 0), 1)
    row = tl.load(
        SC + ((b * S + si[:, None]) * K + prev[:, None]) * K + ki[None, :],
        mask=sm[:, None],
        other=0.0,
    ).to(tl.float32)
    mx = tl.max(row, 1)
    e = tl.exp(row - mx[:, None])
    p = tl.sum(tl.where(ki[None, :] == lane[:, None], e, 0.0), 1) / tl.sum(e, 1)
    p = tl.where(sm, p, 1.0)
    cp = tl.cumprod(p, 0)
    r = tl.load(ROWS + b).to(tl.int64)
    tl.store(CUM + r * S + si, cp, mask=sm)


@triton.jit
def _prepare_kernel(POOL, CUM, MASK, N, S, THR, NP: tl.constexpr):
    b = tl.program_id(0)
    r = tl.load(POOL + b).to(tl.int64)
    j = tl.arange(0, NP)
    c = tl.load(CUM + r * S + j, mask=j < S, other=0.0)
    t = 1 + tl.sum((c >= THR).to(tl.int32), 0)
    tl.store(MASK + b * N + j, (j < t).to(tl.int32), mask=j < N)


@triton.jit
def _clamp_kernel(POOL, CUM, ACC, S, THR, SP: tl.constexpr):
    b = tl.program_id(0)
    r = tl.load(POOL + b).to(tl.int64)
    j = tl.arange(0, SP)
    c = tl.load(CUM + r * S + j, mask=j < S, other=0.0)
    t = 1 + tl.sum((c >= THR).to(tl.int32), 0)
    a = tl.load(ACC + b)
    tl.store(ACC + b, tl.minimum(a, t.to(a.dtype)))
