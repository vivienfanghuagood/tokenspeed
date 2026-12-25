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

import collections
import functools

# TSW7_TS=1: in-graph stage timestamps. Forward pre/post hooks on the decoder layers' modules (depth <= 2 under
# layers.N) launch a one-lane kernel that stores the 100 MHz realtime clock into a device buffer. Only active while a
# CUDA/HIP graph is being captured, so the marks become graph nodes; report() reads the last replay of the graph whose
# target forward had `rows` rows and sums the intervals by stage (layer index stripped).
import os
import sys

import torch
from tokenspeed_kernel_amd._triton import gl, gluon

ON = os.environ.get("TSW7_TS") == "1"
REGION = 4096
_buf = None
_rbuf = None
_cnt = None
_regions = {}  # rows -> (base, tags)
_cur = None  # [base, tags] of the graph being captured
_acc = collections.defaultdict(lambda: [0.0, 0])
_nrep = 0


@gluon.jit
def _rtc(d):
    return gl.inline_asm_elementwise(
        "s_sendmsg_rtn_b64 $0, sendmsg(MSG_RTN_GET_REALTIME)\n\ts_waitcnt lgkmcnt(0)",
        "=s,s",
        [d],
        dtype=gl.int64,
        is_pure=False,
        pack=1,
    )


CLK = os.environ.get("TSW7_TS_CLK") == "1"
_clkbuf = None
_mhz = collections.defaultdict(lambda: [0.0, 0])


@gluon.jit
def _cyc(d):
    return gl.inline_asm_elementwise(
        "s_getreg_b32 $0, hwreg(HW_REG_SHADER_CYCLES, 0, 20)",
        "=s,s",
        [d],
        dtype=gl.int32,
        is_pure=False,
        pack=1,
    )


@gluon.jit
def _clk_kernel(B, C, k, N):
    ZL: gl.constexpr = gl.BlockedLayout([1], [32], [1], [0])
    z = gl.zeros([1], gl.int32, ZL) + k
    c0 = _cyc(z)
    r0 = _rtc(c0)
    acc = z.to(gl.float32)
    for i in range(N):
        acc = acc * 1.0000001 + 0.5
    c1 = _cyc(acc.to(gl.int32))
    r1 = _rtc(c1)
    o = gl.arange(0, 1, ZL)
    gl.store(B + k + o, r0)
    gl.store(C + 2 * k + o, r1 - r0)
    gl.store(C + 2 * k + 1 + o, ((c1 - c0) & 0xFFFFF).to(gl.int64))


NR = 32
STRIDE = 1024


@gluon.jit
def _ts_kernel(B, k):
    ZL: gl.constexpr = gl.BlockedLayout([1], [32], [1], [0])
    z = gl.zeros([1], gl.int32, ZL) + k
    gl.store(B + k + gl.arange(0, 1, ZL), _rtc(z))


@gluon.jit
def _tsr_kernel(B, C, base, k, FIRST: gl.constexpr):
    # B[base + (c % 32) * 1024 + k] = realtime; c = per-region replay counter C[0] (bumped by the first mark).
    ZL: gl.constexpr = gl.BlockedLayout([1], [32], [1], [0])
    o = gl.arange(0, 1, ZL)
    if FIRST:
        c = gl.atomic_add(C + o, 1, sem="relaxed", scope="gpu") + 1
    else:
        c = gl.atomic_add(C + o, 0, sem="relaxed", scope="gpu")
    slot = (c % 32).to(gl.int64)
    gl.store(B + base + slot * 1024 + k + o, _rtc(c))


def mark(tag):
    if _cur is None or not torch.cuda.is_current_stream_capturing():
        return
    base, tags = _cur
    if len(tags) >= REGION:
        return
    if CLK:
        _clk_kernel[(1,)](_buf, _clkbuf, base + len(tags), 200, num_warps=1)
    elif len(tags) < STRIDE:
        _tsr_kernel[(1,)](
            _rbuf,
            _cnt[base // REGION :],
            base * NR,
            len(tags),
            FIRST=len(tags) == 0,
            num_warps=1,
        )
    tags.append(tag)


def _begin(rows):
    global _buf, _cur
    if not torch.cuda.is_current_stream_capturing():
        return
    if _buf is None:
        _buf = torch.zeros(REGION * 16, dtype=torch.int64, device="cuda")
        global _clkbuf, _rbuf, _cnt
        _clkbuf = torch.zeros(REGION * 32, dtype=torch.int64, device="cuda")
        _rbuf = torch.zeros(
            16 * NR * STRIDE * (REGION // STRIDE), dtype=torch.int64, device="cuda"
        )
        _cnt = torch.zeros(16, dtype=torch.int32, device="cuda")
    if rows not in _regions:
        if len(_regions) >= 16:
            return
        _regions[rows] = (len(_regions) * REGION, [])
    base, tags = _regions[rows]
    tags.clear()
    _cur = (base, tags)


_dbg = [0]


def _layer0_pre(prefix, mod, args, kwargs):
    x = kwargs.get("hidden_states", kwargs.get("positions"))
    if x is None and args:
        x = args[0]
    if _dbg[0] < 12:
        _dbg[0] += 1
        print(
            f"TSW7_TS layer0 {prefix} cap={torch.cuda.is_current_stream_capturing()} rows={getattr(x, 'shape', None)}",
            file=sys.stderr,
            flush=True,
        )
    if prefix == "T" and x is not None:
        _begin(int(x.shape[0]))
    mark(prefix + ".begin")


def _pre(tag, mod, args):
    mark(tag + ">")


def _post(tag, mod, args, out):
    mark(tag + "<")


def install(model, prefix):
    if not ON:
        return
    _model[prefix] = model
    n = 0
    for name, mod in model.named_modules():
        parts = name.split(".")
        if "layers" not in parts:
            continue
        i = parts.index("layers")
        if i + 1 >= len(parts) or not parts[i + 1].isdigit():
            continue
        rel = parts[i + 2 :]
        if len(rel) > 2:
            continue
        tag = f"{prefix}{parts[i + 1]}:" + (".".join(rel) or "layer")
        if parts[i + 1] == "0" and not rel:
            mod.register_forward_pre_hook(
                functools.partial(_layer0_pre, prefix), with_kwargs=True
            )
        mod.register_forward_pre_hook(functools.partial(_pre, tag))
        mod.register_forward_hook(functools.partial(_post, tag))
        n += 1
    print(
        f"TSW7_TS installed {n} module hooks on {prefix}", file=sys.stderr, flush=True
    )


def _strip(tag):
    # "T12:linear_attn.out_proj<" -> "T:linear_attn.out_proj<"
    head, _, rest = tag.partition(":")
    return head.rstrip("0123456789") + ":" + rest if rest else head


def report(rows):
    global _nrep
    if ON and os.environ.get("TSW7_TS_BENCH") == "1" and not _bench_done[0]:
        _bench_done[0] = True
        try:
            print(_inproc_bench(), file=sys.stderr, flush=True)
        except Exception as e:
            print("TSW7_TS_BENCH failed", repr(e), file=sys.stderr, flush=True)
    if not ON or _buf is None or rows not in _regions:
        return None
    base, tags = _regions[rows]
    if len(tags) < 2:
        return None
    if not CLK:
        n = min(len(tags), STRIDE)
        blk = (
            _rbuf[base * NR : base * NR + NR * STRIDE]
            .view(NR, STRIDE)[:, :n]
            .cpu()
            .tolist()
        )
        good = [r for r in blk if r[0] > 0 and all(b >= a for a, b in zip(r, r[1:]))]
        with torch.inference_mode():
            _rbuf[base * NR : base * NR + NR * STRIDE].zero_()
        for r in good:
            _nrep += 1
            for a, b, ta, tb in zip(r, r[1:], tags, tags[1:n]):
                k = _strip(ta) + " -> " + _strip(tb)
                _acc[k][0] += (b - a) * 0.01
                _acc[k][1] += 1
        if not good:
            return f"TSW7_TS rows={rows} no complete replays"
        span = sum(r[n - 1] - r[0] for r in good) * 0.01 / len(good)
        lines = [
            f"TSW7_TS rows={rows} marks={n} replays={len(good)} mean span={span:.1f}us total replays={_nrep}"
        ]
        tot = sum(v[0] for v in _acc.values()) / _nrep
        for k, (us, c) in sorted(_acc.items(), key=lambda x: -x[1][0])[:60]:
            lines.append(
                f"TSW7_TS {us / _nrep:8.1f} us/step n/step={c / _nrep:5.1f} avg={us / c:6.2f}  {k}"
            )
        lines.append(f"TSW7_TS total {tot:.1f} us/step")
        return "\n".join(lines)
    t = _buf[base : base + len(tags)].cpu().tolist()
    if any(b < a for a, b in zip(t, t[1:])):
        return f"TSW7_TS rows={rows} non-monotonic (graph not replayed yet?)"
    _nrep += 1
    cl = (
        _clkbuf[2 * base : 2 * (base + len(tags))].view(-1, 2).cpu().tolist()
        if CLK
        else None
    )
    for j, (a, b, ta, tb) in enumerate(zip(t, t[1:], tags, tags[1:])):
        k = _strip(ta) + " -> " + _strip(tb)
        _acc[k][0] += (b - a) * 0.01  # us
        _acc[k][1] += 1
        if CLK and cl[j][0] > 0:
            _mhz[k][0] += cl[j][1] / (cl[j][0] * 0.01)
            _mhz[k][1] += 1
    span = (t[-1] - t[0]) * 0.01
    lines = [f"TSW7_TS rows={rows} marks={len(tags)} span={span:.1f}us reports={_nrep}"]
    tot = sum(v[0] for v in _acc.values()) / _nrep
    for k, (us, c) in sorted(_acc.items(), key=lambda x: -x[1][0])[:60]:
        mz = f" {_mhz[k][0] / _mhz[k][1]:5.0f}MHz" if CLK and _mhz[k][1] else ""
        lines.append(
            f"TSW7_TS {us / _nrep:8.1f} us/step n/step={c / _nrep:5.1f} avg={us / c:6.2f}{mz}  {k}"
        )
    lines.append(f"TSW7_TS total {tot:.1f} us/step")
    return "\n".join(lines)


_model = {}
_bench_done = [False]


def _inproc_bench():
    # TSW7_TS_BENCH=1: time the GDN out_proj W4A8 on the server's real weights vs fresh clones, [ts, K] x layers.
    from tokenspeed_kernel_amd.ops.gfx120x.gemm import w4a8_decode as W

    model = _model.get("T")
    if model is None:
        return "no model"
    mods = [m for n, m in model.named_modules() if n.endswith("linear_attn.out_proj")]
    ws = [getattr(m.weight, "_tsw7_w4", None) for m in mods]
    ws = [w for w in ws if w is not None]
    if not ws:
        return "no w4 weights"
    k = ws[0][0].shape[1] * 2 if ws[0][0].dtype == torch.uint8 else None
    x = torch.randn(8, 4096, device="cuda", dtype=torch.bfloat16)
    n = ws[0][0].shape[0]
    out = torch.empty(8, n, device="cuda", dtype=torch.bfloat16)
    b = torch.zeros(4096, dtype=torch.int64, device="cuda")

    def run(wl):
        for w in wl[:2]:
            W.w4a8_decode(x, w[0], w[1], out=out)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            m = 0
            for _ in range(2):
                for w in wl:
                    _ts_kernel[(1,)](b, m, num_warps=1)
                    m += 1
                    W.w4a8_decode(x, w[0], w[1], out=out)
            _ts_kernel[(1,)](b, m, num_warps=1)
            m += 1
        res = []
        for _ in range(5):
            g.replay()
            torch.cuda.synchronize()
            t = b[:m].cpu().tolist()
            res += [(q - p) * 0.01 for p, q in zip(t, t[1:])]
        res.sort()
        return res[len(res) // 2], len(wl)

    real = run(ws)
    clones = [tuple(t.clone() for t in w[:2]) for w in ws]
    cl = run(clones)
    real2 = run(ws)
    return f"TSW7_TS_BENCH out_proj W4A8 [ts,K] median interval: real {real[0]:.2f} us ({real[1]} layers, w {tuple(ws[0][0].shape)} {ws[0][0].dtype} stride {ws[0][0].stride()})  clones {cl[0]:.2f}  real again {real2[0]:.2f}"
