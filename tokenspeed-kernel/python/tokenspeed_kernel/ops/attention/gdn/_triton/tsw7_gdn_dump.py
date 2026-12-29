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

# TSW7_GDN_DUMP=<dir>: save the gdn_chunk_prefill inputs of layers (call % 30) in {0, 15, 29}
# for the first TSW7_GDN_DUMP_N (default 9) calls with >= 2048 tokens. Debug only.
import os

import torch

_DIR = os.environ.get("TSW7_GDN_DUMP", "")
_N = int(os.environ.get("TSW7_GDN_DUMP_N", "9"))
_MIN = int(
    os.environ.get("TSW7_GDN_DUMP_MIN", "0")
)  # skip qualifying calls below this index
_state = {"calls": 0, "saved": 0}


def dump_inputs(
    q,
    k,
    v,
    g,
    beta,
    scale,
    initial_state,
    cu_seqlens,
    qk_l2norm,
    state_checkpoints,
    out=None,
    final_state=None,
    tag=None,
):
    if not _DIR or _state["saved"] >= _N or is_capturing():
        return None
    T = q.shape[1]
    if T < 2048:
        return None
    idx = _state["calls"]
    if tag is None:
        _state["calls"] += 1
        if idx < _MIN or idx % 30 not in (0, 15, 29):
            return None
        return idx
    return idx


def is_capturing():
    try:
        return torch.cuda.is_current_stream_capturing()
    except Exception:
        return False


def save(
    idx,
    q,
    k,
    v,
    g,
    beta,
    scale,
    initial_state,
    cu_seqlens,
    qk_l2norm,
    state_checkpoints,
    out,
    final_state,
):
    os.makedirs(_DIR, exist_ok=True)
    T = q.shape[1]
    d = dict(
        q=q.detach().contiguous().cpu(),
        k=k.detach().contiguous().cpu(),
        v=v.detach().contiguous().cpu(),
        g=g.detach().contiguous().cpu(),
        beta=beta.detach().contiguous().cpu(),
        scale=scale,
        initial_state=initial_state.detach().cpu(),
        cu_seqlens=cu_seqlens.detach().cpu(),
        qk_l2norm=qk_l2norm,
        has_ckpt=state_checkpoints is not None,
        ckpt_every=(
            None if state_checkpoints is None else state_checkpoints.every_n_tokens
        ),
        strides={
            n: tuple(t.stride())
            for n, t in (("q", q), ("k", k), ("v", v), ("g", g), ("beta", beta))
        },
        out=out.detach().cpu(),
        final_state=None if final_state is None else final_state.detach().cpu(),
    )
    torch.save(d, os.path.join(_DIR, f"call{idx:04d}_T{T}.pt"))
    _state["saved"] += 1
