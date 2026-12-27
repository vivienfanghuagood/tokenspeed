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

# TSW7_HC3_ROUTE stress (W7900D, gfx1100): NL merged hc3+router launches per CUDA graph (distinct weights, like
# layers), replayed REPS times; every launch is checked on the device against route() on the launch's own `mixed`
# (bitwise: logits, weights, ids, xw, xs; ids in range) and `mixed` against NaN/Inf. Production hc3 config (GS=4,
# CKRB 512:16, fast, blate, device parity, token mask + persistent outputs); the kept count (1..8) and the inputs
# change between replays, as in decode.
#   MIX=1     a non-route hc3 (own weights/outputs) before each routed one, like the attention-side mix
#   FLUSH=N   copy N MiB between launches (evicts L2 and the Infinity Cache; 192 reproduces the warm-pass fault)
#   FILL=N    a [1 x 2048] x [2048 x N] GEMM between launches;  LOAD=side  GEMMs on a second stream
#   IDLE=s    host idle after each replay;  SYNC=1 (default) synchronize after each replay;  DETAIL=1  per-fault rows
# Run in the server's compile environment (SELFINV, CODEWARM, DLC, AQL patch) with the tree under test on PYTHONPATH.
import os
import sys
import time

import torch
from tokenspeed_kernel_amd.ops.gfx120x.gemm import hc3_decode as H3
from tokenspeed_kernel_amd.ops.gfx120x.gemm.w8_decode import quantize
from tokenspeed_kernel_amd.ops.gfx120x.moe.route_decode import route

torch.manual_seed(0)
H, HC, LR, NP, E, TOPK = 2048, 4, 256, 264, 256, 8
dev = "cuda"
NL = int(
    os.environ.get("NL", "10")
)  # launches per graph (distinct weight sets, like layers)
FILL = int(
    os.environ.get("FILL", "0")
)  # >0: a [FILL x 2048] GEMM + elementwise kernels between launches
IDLE = float(os.environ.get("IDLE", "0"))
FLUSH = int(
    os.environ.get("FLUSH", "0")
)  # >0: copy FLUSH MiB between launches (evicts L2 / Infinity Cache)
SYNC = (
    os.environ.get("SYNC", "1") == "1"
)  # synchronize after every replay     # seconds of host idle (synchronize + sleep) after each replay
REPS = int(os.environ.get("REPS", "2000"))
LOAD = os.environ.get("LOAD", "none")
T = 8
sets = [
    (
        quantize(torch.randn(NP, HC * H, device=dev) * 0.02, 32),
        quantize(torch.randn(HC * H, LR, device=dev) * 0.05, 32),
        (torch.randn(HC * H, device=dev) * 0.1).to(torch.bfloat16),
        (torch.randn(E, H, device=dev) * 0.03).to(torch.bfloat16),
    )
    for _ in range(NL)
]
bo = [(torch.randn(T, H, device=dev) * 2).to(torch.bfloat16) for _ in range(NL)]
res = [(torch.randn(T, HC * H, device=dev) * 3).to(torch.bfloat16) for _ in range(NL)]
inj = [torch.randn(T, HC, device=dev).to(torch.bfloat16) for _ in range(NL)]
tmask = torch.ones(8, dtype=torch.int32, device=dev)
masks = [
    torch.tensor([1] * k + [0] * (8 - k), dtype=torch.int32, device=dev)
    for k in range(9)
]
MIX = (
    os.environ.get("MIX") == "1"
)  # 1: a non-route hc3 (attention side, own weights/outputs) before each routed one
asets = (
    [
        (
            quantize(torch.randn(NP, HC * H, device=dev) * 0.02, 32),
            quantize(torch.randn(HC * H, LR, device=dev) * 0.05, 32),
            (torch.randn(HC * H, device=dev) * 0.1).to(torch.bfloat16),
        )
        for _ in range(NL)
    ]
    if MIX
    else []
)
aouts = (
    [
        (
            torch.zeros(T, H, device=dev, dtype=torch.bfloat16),
            torch.zeros(T, HC * H, device=dev, dtype=torch.bfloat16),
            torch.zeros(T, HC, device=dev, dtype=torch.bfloat16),
        )
        for _ in range(NL)
    ]
    if MIX
    else []
)
abad = torch.zeros(NL, dtype=torch.int32, device=dev)
outs = [
    (
        torch.zeros(T, H, device=dev, dtype=torch.bfloat16),
        torch.zeros(T, HC * H, device=dev, dtype=torch.bfloat16),
        torch.zeros(T, HC, device=dev, dtype=torch.bfloat16),
    )
    for _ in range(NL)
]
NAMES = ["logits", "weights", "ids", "xw", "xs", "idrange", "mixed_nonfinite"]
bad = torch.zeros(NL, len(NAMES), dtype=torch.int32, device=dev)


def neq(a, b):
    if a.is_floating_point():
        it = torch.int16 if a.element_size() == 2 else torch.int32
        return (a.view(it) != b.view(it)).any()
    return (a != b).any()


def body():
    for i in range(NL):
        if MIX:
            ap, au, anw = asets[i]
            ra = H3.hc3(
                bo[i],
                res[i],
                inj[i],
                anw,
                1e-6,
                *ap,
                *au,
                0.37,
                LR,
                HC,
                H,
                fast=True,
                blate=True,
                dp=True,
                gs=4,
                ck=512,
                rb=16,
                tm=tmask,
                outs=aouts[i],
            )
            abad[i] += (~torch.isfinite(ra[0]).all()).to(torch.int32)
        p, u, nw, wg = sets[i]
        r = H3.hc3(
            bo[i],
            res[i],
            inj[i],
            nw,
            1e-6,
            *p,
            *u,
            0.37,
            LR,
            HC,
            H,
            fast=True,
            blate=True,
            dp=True,
            gs=4,
            ck=512,
            rb=16,
            tm=tmask,
            outs=outs[i],
            route=(wg, TOPK, True, 1.0),
        )
        assert r[3] is not None, "merged launch not taken"
        lg, wts, ids, (xw, xs) = r[3]
        ref = route(r[0], wg, TOPK, renormalize=True, scale=1.0)
        flags = [
            neq(lg, ref[0]),
            neq(wts, ref[1]),
            neq(ids, ref[2]),
            neq(xw, ref[3][0]),
            neq(xs.view(torch.uint8), ref[3][1].view(torch.uint8)),
            ((ids < 0) | (ids >= E)).any(),
            ~torch.isfinite(r[0]).all(),
        ]
        bad[i] += torch.stack(flags).to(torch.int32)
        keep.append((r, ref))
        if FLUSH:
            fl_b.copy_(fl_a)
        if FILL:
            fw = fills[i % len(fills)]
            y = (r[0][:1].float() @ fw).relu_()
            fout[i].copy_(y[:, :8])


keep = []
fills = [torch.randn(H, FILL, device=dev) * 0.01 for _ in range(4)] if FILL else []
fout = [torch.zeros(1, 8, device=dev) for _ in range(NL)]
fl_a = torch.ones(FLUSH << 18, device=dev) if FLUSH else None
fl_b = torch.empty_like(fl_a) if FLUSH else None
body()
torch.cuda.synchronize()
assert bad.sum().item() == 0, ("eager", bad.tolist())
keep.clear()
g = torch.cuda.CUDAGraph()
with torch.cuda.graph(g):
    body()
bad.zero_()
side = torch.cuda.Stream()
la = torch.randn(4096, 4096, device=dev, dtype=torch.bfloat16)
gen = torch.Generator(device=dev).manual_seed(1)
first = None
DETAIL = os.environ.get("DETAIL") == "1"
_seen = [0]
_prev = torch.zeros(NL, dtype=torch.int32)
t0 = time.time()
kept_hist = [0] * 9
for rep in range(REPS):
    k = int(torch.randint(1, 9, (1,)).item())
    kept_hist[k] += 1
    tmask.copy_(masks[k])
    for i in range(NL):
        bo[i].normal_(0, 2, generator=gen)
        res[i].normal_(0, 3, generator=gen)
    if LOAD == "side":
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(3):
                la = (la @ la).clamp_(-1, 1)
    g.replay()
    if IDLE:
        torch.cuda.synchronize()
        time.sleep(IDLE)
    elif SYNC:
        torch.cuda.synchronize()
    if DETAIL and SYNC:
        now = int(bad[:, 6].sum())
        if now > _seen[0]:
            nb = bad[:, 6].cpu()
            for i in range(NL):
                if nb[i] > _prev[i]:
                    r, ref = keep[i]
                    m = r[0].float()
                    nf = ~torch.isfinite(m)
                    rows = nf.any(1).nonzero().flatten().tolist()
                    tiles = nf.view(T, H // 16, 16).any(2).nonzero().tolist()
                    p, u, nw, wg = sets[i]
                    o2 = (outs[i][0].clone(), outs[i][1].clone(), outs[i][2].clone())
                    rr = H3.hc3(
                        bo[i],
                        res[i],
                        inj[i],
                        nw,
                        1e-6,
                        *p,
                        *u,
                        0.37,
                        LR,
                        HC,
                        H,
                        fast=True,
                        blate=True,
                        dp=True,
                        gs=4,
                        ck=512,
                        rb=16,
                        tm=tmask,
                        outs=o2,
                    )
                    torch.cuda.synchronize()
                    good = torch.isfinite(m)
                    kk = int(tmask.sum())
                    dif = (rr[0][:kk].float() - m[:kk]).abs()
                    dif = torch.where(good[:kk], dif, torch.zeros_like(dif))
                    print(
                        f"  rep {rep} launch {i} kept {kk}: nonfinite rows {rows} nan {int(torch.isnan(m).sum())} "
                        f"inf {int(torch.isinf(m).sum())} (row,tile16) {tiles[:12]} n_tiles {len(tiles)}; finite kept "
                        f"elements vs recomputed: max diff {dif.max().item():.3g}, differing tiles "
                        f"{(dif.view(kk, H // 16, 16) > 0.05).any(2).nonzero().tolist()[:8]}",
                        flush=True,
                    )
            _prev[:] = nb
            _seen[0] = now
    if rep % 2000 == 1999:
        torch.cuda.synchronize()
        print(
            f"progress: {rep + 1} replays ({(rep + 1) * NL} launches), bad mixed so far {int(bad[:, 6].sum())}, "
            f"{time.time() - t0:.0f}s",
            flush=True,
        )
    if rep % 50 == 49 or rep == REPS - 1:
        torch.cuda.synchronize()
        tot = bad.sum().item()
        if tot and first is None:
            b = bad.cpu()
            first = (
                rep,
                {NAMES[j]: int(b[:, j].sum()) for j in range(len(NAMES))},
                [i for i in range(NL) if b[i].sum()],
            )
            print(f"FIRST BAD by replay {rep}: {first}", flush=True)
            # details of the launches bad now (state of the last replay)
            for i in first[2][:3]:
                r, ref = keep[i]
                dl = (r[3][0].float() - ref[0].float()).abs()
                print(
                    f"  launch {i}: logits rows differing {(dl.amax(1) > 0).nonzero().flatten().tolist()} "
                    f"max {dl.max().item():.3g}; ids rows differing "
                    f"{(r[3][2] != ref[2]).any(1).nonzero().flatten().tolist()}; ids {r[3][2][:2].tolist()} "
                    f"ref {ref[2][:2].tolist()}",
                    flush=True,
                )
torch.cuda.synchronize()
b = bad.cpu()
print(
    f"FLUSH={FLUSH} MIX={int(MIX)} LOAD={LOAD} FILL={FILL} IDLE={IDLE} NL={NL} REPS={REPS} launches {NL * REPS} in {time.time() - t0:.0f}s kept-count hist {kept_hist}",
    flush=True,
)
print(
    "mismatching launches per output:",
    {NAMES[j]: int(b[:, j].sum()) for j in range(len(NAMES))},
    flush=True,
)
if MIX:
    print(
        "attention-side (non-route) hc3 launches with non-finite mixed:",
        int(abad.sum()),
        flush=True,
    )
wd = H3.watchdog_trips() if hasattr(H3, "watchdog_trips") else 0
print("watchdog trips (spin waits that gave up):", wd, flush=True)
print("FAIL" if b.sum() or abad.sum() or wd else "PASS", flush=True)
