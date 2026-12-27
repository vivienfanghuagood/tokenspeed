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

# Graph-timed plain hc3 (production shapes: H=2048, HC=4, LR=256, NP=264, GS=4, fast, blate, dp, token mask with
# persistent outputs) for several CK:RB grid configs, in the compile mode of the tree (TSW7_HC3_CU=1 -> CU mode where
# supported). NSET distinct weight sets cycled so weights come from DRAM; ABBA over configs, min of runs reported.
import os

import torch
import triton
from tokenspeed_kernel_amd.ops.gfx120x.gemm import hc3_decode as H3
from tokenspeed_kernel_amd.ops.gfx120x.gemm.w8_decode import quantize

torch.manual_seed(0)
H, HC, LR, NP, T = 2048, 4, 256, 264, 8
dev = "cuda"
NSET = int(os.environ.get("NSET", "40"))
CFGS = [
    tuple(int(x) for x in c.split(":"))
    for c in os.environ.get("CFGS", "512:16,512:32,1024:16,1024:32").split(",")
]
sets = [
    (
        quantize(torch.randn(NP, HC * H, device=dev) * 0.02, 32),
        quantize(torch.randn(HC * H, LR, device=dev) * 0.05, 32),
        (torch.randn(HC * H, device=dev) * 0.1).to(torch.bfloat16),
    )
    for _ in range(NSET)
]
bo = (torch.randn(T, H, device=dev) * 2).to(torch.bfloat16)
res = (torch.randn(T, HC * H, device=dev) * 3).to(torch.bfloat16)
inj = torch.randn(T, HC, device=dev).to(torch.bfloat16)
outs = (
    torch.zeros(T, H, device=dev, dtype=torch.bfloat16),
    torch.zeros(T, HC * H, device=dev, dtype=torch.bfloat16),
    torch.zeros(T, HC, device=dev, dtype=torch.bfloat16),
)


def run(i, ck, rb, keep):
    p, u, nw = sets[i % NSET]
    tm = TMS[keep]
    return H3.hc3(
        bo,
        res,
        inj,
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
        ck=ck,
        rb=rb,
        tm=tm,
        outs=outs,
    )


TMS = {
    k: torch.tensor([1] * k + [0] * (8 - k), dtype=torch.int32, device=dev)
    for k in (8, 4)
}
ref = {}
for ck, rb in CFGS:
    for keep in (8, 4):
        r = run(0, ck, rb, keep)
        torch.cuda.synchronize()
        ref[(ck, rb, keep)] = r[0][:keep].float().clone()
for k in ref:
    d = (ref[k] - ref[(CFGS[0][0], CFGS[0][1], k[2])]).abs().max().item()
    print(
        f"cfg {k[0]}:{k[1]} keep {k[2]}: nprog {(4 * H // k[0]) * triton.cdiv(NP, k[1])}, max diff vs {CFGS[0]} {d:.3g}",
        flush=True,
    )


def tm_(ck, rb, keep, it=NSET):
    for i in range(4):
        run(i, ck, rb, keep)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for i in range(it):
            run(i, ck, rb, keep)
    g.replay()
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(True), torch.cuda.Event(True)
    s.record()
    for _ in range(5):
        g.replay()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) / (5 * it) * 1e3


for keep in (8, 4):
    r = {c: [] for c in CFGS}
    order = CFGS + CFGS[::-1]
    tm_(*CFGS[0], keep)
    for c in order + order:
        r[c].append(tm_(*c, keep))
    print(
        f"[bench] keep={keep} mode={'wgp' if os.environ.get('TSW7_HC3_WGP') == '1' else 'cu'}: "
        + ", ".join(f"{c[0]}:{c[1]} {min(v):.2f} us" for c, v in r.items()),
        flush=True,
    )
