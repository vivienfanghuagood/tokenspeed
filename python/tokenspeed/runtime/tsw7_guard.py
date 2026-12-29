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

"""DEBUG (TSW7_GUARD=1): name the first kernel whose output goes bad inside the decode graphs.

Checkpoints record one int32 per (name) slot of a device buffer with graph-capturable ops, so a
replayed graph rewrites every slot it owns each step; the host reads the buffer after each target
forward (one sync per step: debug only). A slot is 1 when its tensor had a NaN/Inf (``finite``),
an id outside [lo, hi) (``in_range``) or differed from a reference (``same``). The logits rows the
sampler reads are poisoned with the dtype's lowest finite value after sampling, so a row the next
forward leaves unwritten is reported as such; each step's sampled ids are checked against the
tokenizer's vocabulary (TSW7_GUARD_VOCAB, default the model vocabulary).

The first step with any bad slot prints every bad slot in registration (= execution) order, the
bad logits rows and tokens; later steps print only changes in the set (TSW7_GUARD_ALL=1: all).
"""

import os

import torch

ON = os.environ.get("TSW7_GUARD") == "1"
_SLOTS: dict = {}
_NAMES: list = []
_BUF: dict = {}
_STATE = {"step": 0, "last": None, "reported": 0}
_ALL = os.environ.get("TSW7_GUARD_ALL") == "1"
_VOCAB = int(os.environ.get("TSW7_GUARD_VOCAB", "0"))


_ROWK: list = []


def _row_flags(logits, lo):
    """-> int32 [rows, 2]: (row has a NaN/Inf, every value of the row equals `lo`), from one kernel that reads each
    logit once. A two-kernel torch check (isfinite -> bool buffer -> all) was seen to flag clean rows transiently on
    gfx1100 (docs/w7900d-technical-report-appendix.md section 9), so the guard reads the logits directly.
    """
    if not _ROWK:
        from tokenspeed_kernel._triton import tl, triton

        @triton.jit
        def tsw7_guard_row_flags(
            X, stride, ncol, LO, OUT, WIDE: tl.constexpr, BLOCK: tl.constexpr
        ):
            r = tl.program_id(0)
            nf = 0
            alllo = 1
            for c0 in range(0, ncol, BLOCK):
                idx = c0 + tl.arange(0, BLOCK)
                m = idx < ncol
                if WIDE:
                    v = tl.load(X + r.to(tl.int64) * stride + idx, mask=m, other=0)
                    expo = (v & 0x7F800000) == 0x7F800000
                else:
                    v = (
                        tl.load(X + r.to(tl.int64) * stride + idx, mask=m, other=0).to(
                            tl.int32
                        )
                        & 0xFFFF
                    )
                    expo = (v & 0x7F80) == 0x7F80
                nf = tl.maximum(nf, tl.max((expo & m).to(tl.int32), axis=0))
                alllo = tl.minimum(alllo, tl.min(((v == LO) | ~m).to(tl.int32), axis=0))
            tl.store(OUT + 2 * r, nf)
            tl.store(OUT + 2 * r + 1, alllo)

        _ROWK.append(tsw7_guard_row_flags)
    wide = logits.element_size() == 4
    iv = torch.int32 if wide else torch.int16
    x = logits.view(iv)
    lo_bits = int(torch.tensor([lo], dtype=logits.dtype).view(iv).item())
    if not wide:
        lo_bits &= 0xFFFF
    out = torch.empty((x.shape[0], 2), dtype=torch.int32, device=x.device)
    _ROWK[0][(x.shape[0],)](
        x, x.stride(0), x.shape[1], lo_bits, out, WIDE=wide, BLOCK=4096
    )
    return out


def _buf(dev):
    b = _BUF.get(str(dev))
    if b is None:
        b = _BUF[str(dev)] = torch.zeros(8192, dtype=torch.int32, device=dev)
    return b


def _slot(name):
    s = _SLOTS.get(name)
    if s is None:
        s = _SLOTS[name] = len(_NAMES)
        _NAMES.append(name)
    return s


def _set(name, bad):
    b = _buf(bad.device)
    b[_slot(name)].copy_(bad.to(torch.int32))


def finite(name, t):
    """Flag `name` when floating tensor t has a NaN or an Inf: the slot holds the bad-row mask (bit r = row r) for
    2-D tensors of at most 30 rows, else 1."""
    if ON and t is not None and t.numel():
        if t.dim() == 2 and t.shape[0] <= 30:
            bad = ~torch.isfinite(t).all(dim=1)
            w = torch.ones(t.shape[0], dtype=torch.int32, device=t.device).cumsum(0) - 1
            _set(name, (bad.to(torch.int32) << w).sum())
        else:
            _set(name, ~torch.isfinite(t).all())


_VALUES: set = set()


def value(name, t):
    """Record int scalar tensor t under `name` (printed with a bad step, never itself counted as bad)."""
    if ON and t is not None:
        _VALUES.add(name)
        _set(name, t.reshape(()))


def in_range(name, t, lo, hi):
    """Flag `name` when integer tensor t has a value outside [lo, hi)."""
    if ON and t is not None and t.numel():
        _set(name, ((t < lo) | (t >= hi)).any())


def same(name, a, b):
    """Flag `name` when a and b differ anywhere (bitwise for floats; NaN never equal)."""
    if ON and a is not None and a.numel():
        if a.is_floating_point():
            _set(
                name,
                (
                    a.view(torch.int16 if a.element_size() == 2 else torch.int32)
                    != b.view(torch.int16 if b.element_size() == 2 else torch.int32)
                ).any(),
            )
        else:
            _set(name, (a != b).any())


_CAP: dict = {}
CUR = {
    "key": None
}  # id() of the graph being captured (forward_step), so variants of one bs stay apart


def after_forward(logits, tag="", key=None):
    """Host check after a target forward: slots, then the logits rows the sampler will read.

    Inside a graph capture the check is deferred: the static logits are kept under `key` and
    post_replay(key) runs it after each replay."""
    if not ON:
        return
    if torch.cuda.is_current_stream_capturing():
        _CAP[CUR["key"] or key] = {"logits": logits, "tag": tag}
        return
    _check_forward(logits, tag)


def after_sample(logits, tokens, key=None):
    """Host check of the sampled ids, then poison the rows the sampler read (deferred inside a capture)."""
    if not ON:
        return
    if torch.cuda.is_current_stream_capturing():
        _CAP.setdefault(CUR["key"] or key, {"logits": logits, "tag": ""})[
            "tokens"
        ] = tokens
        return
    _check_sample(logits, tokens)


def post_replay(key):
    """Run the deferred checks of the graph captured under `key` (call right after its replay)."""
    c = _CAP.get(key) if ON else None
    if c is None:
        return
    _check_forward(c["logits"], c["tag"] + " graph")
    if "tokens" in c:
        _check_sample(c["logits"], c["tokens"])


@torch.inference_mode()
def _check_forward(logits, tag):
    dev = logits.device
    b = _buf(dev)
    _STATE["step"] += 1
    step = _STATE["step"]
    lo = torch.finfo(logits.dtype).min
    flags = _row_flags(logits, lo)
    nonfinite, unwritten = flags[:, 0], flags[:, 1]
    v = _VOCAB or logits.shape[1]
    am = logits.float().argmax(dim=1)
    host = torch.cat([b[: len(_NAMES)], unwritten, nonfinite, (am >= v).int()]).cpu()
    n = len(_NAMES)
    r = logits.shape[0]
    bad = [
        f"{_NAMES[i]}={int(host[i]):#x}"
        for i in range(n)
        if host[i] and _NAMES[i] not in _VALUES
    ]
    vals = {_NAMES[i]: int(host[i]) for i in range(n) if _NAMES[i] in _VALUES}
    rows_u = [i for i in range(r) if host[n + i]]
    rows_n = [i for i in range(r) if host[n + r + i]]
    rows_o = [i for i in range(r) if host[n + 2 * r + i]]
    key = (tuple(bad), bool(rows_u), bool(rows_n), bool(rows_o))
    if (bad or rows_u or rows_n or rows_o) and (_ALL or key != _STATE["last"]):
        print(
            f"TSW7_GUARD step {step}{tag} rows {r}: bad slots {len(bad)} first {bad[:16]} "
            f"hc {[x for x in bad if x.startswith('hc')][:24]} "
            f"logits rows unwritten {rows_u} nonfinite {rows_n} argmax>=vocab {rows_o} values {vals}",
            flush=True,
        )
        _STATE["reported"] += 1
    elif step % 2000 == 0:
        print(f"TSW7_GUARD step {step}: ok ({n} slots)", flush=True)
    _STATE["last"] = key
    b.zero_()


@torch.inference_mode()
def _check_sample(logits, tokens):
    v = _VOCAB or logits.shape[1]
    t = tokens.reshape(-1)
    oov = ((t < 0) | (t >= v)).nonzero().flatten().cpu().tolist()
    if oov:
        print(
            f"TSW7_GUARD step {_STATE['step']}: sampled ids outside the vocabulary at {oov}: "
            f"{t[oov].cpu().tolist()}",
            flush=True,
        )
    logits.fill_(torch.finfo(logits.dtype).min)
