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

# Flush-amplified stress for the W7900D (gfx1100) custom decode kernels, same structure as hc3_route_stress.py:
# NL launches per CUDA graph (one input slot each: distinct random inputs/weights per slot, constant across replays,
# like layers), a FLUSH MiB device copy between launches captured in the graph (evicts L2 + Infinity Cache), every
# launch compared on the device against that slot's reference output (computed once, eagerly, before capture) and
# checked for NaN/Inf; per-slot mismatch counts accumulate in an int32 tensor; synchronize after every replay.
#
#   KERNEL=qsa4k | qsa16k  QSA sparse decode attention, TSW7_QSA_AS2=192 split + TSW7_QSA_GATE merge gate, DCONF token
#                          mask; q [8, 16, 256] bf16, bf16 KV [pool, 2, 256], 2051 selected slots per row (indexer
#                          budget 2048 + recent) out of a ~4K / ~16K token context, 4-slot runs, scattered 64-slot pages
#          dconv           TSW7_DCONV_FUSE tsw7_walk.conv_add_rmsnorm (DFlash2 conv + residual + RMSNorm), T 8, C 2048
#          glue2           TSW7_GLUE2 tsw7_walk.clamp_rows: anchor ids (int32 col -> int64 clamp) + accept lengths
#          swiglu          TSW7_W4V_SWIGLU w4v_decode(swiglu=True), drafter gate_up 12288 x 2048 W4, M 8, token mask
#          gdnchain        TSW7_GDN_CHAIN w4v_decode_gated_norm (rmsnorm_gated_sigmoid -> out_proj 2048 x 4096, grid
#                          barrier), M 8, token mask, gate a column view of the in_proj output
#          topk            TSW7_TOPK_TRITON triton_softmax_topk, prefill router logits [TOPK_T, 256] bf16, top 8
#          dngemv          TSW7_DRAFT_NORM_GEMV w8a8_decode.conv_add_rmsnorm_w8a8 (norm -> grid barrier -> 512 x 2048
#                          W8 GEMV), T 8
#   NL=10 launches per graph   REPS=2000 replays   FLUSH=192 MiB (0: none)   DETAIL=1 (default) print each new fault
#   KEEPS=2,3,4,8,1,5,6,7 kept-row count per slot (cycled; token-mask kernels)   TOL=x force tolerance compare
#   TOPK_T=4096   GLUE_BS=1
#   INJECT=1  harness check: the captured graph flips the low bit of element 0 of slot 0's first output after the
#             launch, so every replay must count exactly one mismatch there (expect REPS on slot 0, 0 elsewhere)
# Before capture: a harness self-check against the non-fused / reference path (max diff printed) and a determinism
# check (3 eager calls per slot bitwise equal -> bitwise compare in the graph; otherwise tolerance TOL, default 2e-2).
# Run in the server's compile environment (SELFINV, CODEWARM, DLC, AQL patch) with the tree under test on PYTHONPATH.
import os
import sys
import time

KERNEL = os.environ.get("KERNEL", "")
# Production switches read at call time / import time by the kernels under test (flags_best.env).
os.environ.setdefault("TSW7_QSA_AS2", "192")
os.environ.setdefault("TSW7_FC8", "1")
os.environ.setdefault("TSW7_DCONV_FUSE", "1")
os.environ.setdefault("TSW7_GLUE2", "1")
import torch

dev = "cuda"
torch.manual_seed(0)
NL = int(os.environ.get("NL", "10"))
REPS = int(os.environ.get("REPS", "2000"))
FLUSH = int(os.environ.get("FLUSH", "192"))
DETAIL = os.environ.get("DETAIL", "1") == "1"
KEEPS = [int(v) for v in os.environ.get("KEEPS", "2,3,4,8,1,5,6,7").split(",")]
TOL_ENV = os.environ.get("TOL")
INJECT = os.environ.get("INJECT") == "1"


def tmask(keep):
    return (torch.arange(8, device=dev) < keep).to(torch.int32)


def maxdiff(a, b):
    if a.numel() == 0:
        return 0.0
    return (a.double() - b.double()).abs().max().item()


# --------------------------------------------------------------------------------------------------------------------
# Kernel definitions: make(i) -> slot state; launch(s) -> tuple of outputs (eager and in capture); selfcheck(s) ->
# list of (name, got, ref, bitwise_expected) on the rows the reference path defines.
# --------------------------------------------------------------------------------------------------------------------
class QSA:
    HQ, HKV, D, W, T = 16, 2, 256, 2051, 8
    names = ["out"]

    def __init__(self, ctx):
        import tokenspeed_kernel.ops.attention.qsa.triton as Q

        self.Q, self.ctx = Q, ctx
        self.cur = {"m": None}
        Q._tsw7_token_mask = lambda rows: self.cur[
            "m"
        ]  # TSW7_DCONF token mask as the model publishes it

    def make(self, i):
        ctx, T, W = self.ctx, self.T, self.W
        page = 64
        npages = ctx // page
        pool_pages = 2 * npages + 1
        # logical token -> physical slot through scattered pages (slot 0 / page 0 unused: slots <= 0 are invalid)
        phys_pages = torch.randperm(pool_pages - 1, device=dev)[:npages] + 1
        l2p = (phys_pages[:, None] * page + torch.arange(page, device=dev)).reshape(-1)
        n = pool_pages * page
        k = torch.randn(n, self.HKV, self.D, device=dev, dtype=torch.bfloat16)
        v = torch.randn(n, self.HKV, self.D, device=dev, dtype=torch.bfloat16)
        sel = torch.full((T, W), -1, dtype=torch.int32, device=dev)
        for r in range(T):
            # indexer budget 2048 = 512 compressed blocks of 4 (unordered), plus 0-3 recent tokens
            blocks = torch.randperm(ctx // 4 - 1, device=dev)[:512]
            toks = (blocks[:, None] * 4 + torch.arange(4, device=dev)).reshape(-1)
            extra = r % 4
            toks = torch.cat([toks, torch.arange(ctx - extra, ctx, device=dev)])
            sel[r, : toks.numel()] = l2p[toks].to(torch.int32)
        q = torch.randn(T, self.HQ, self.D, device=dev, dtype=torch.bfloat16)
        gate = (torch.randn(T, self.HQ, self.D, device=dev) * 2).to(torch.bfloat16)
        keep = KEEPS[i % len(KEEPS)]
        return dict(q=q, k=k, v=v, sel=sel, gate=gate, tm=tmask(keep), keep=keep)

    def launch(self, s):
        Q = self.Q
        self.cur["m"] = s["tm"]
        Q.TSW7_PENDING_GATE.clear()
        Q.TSW7_PENDING_GATE["g"] = s["gate"]
        o = Q.triton_qsa_sparse_attention(
            s["q"],
            s["k"],
            s["v"],
            s["sel"],
            scale=self.D**-0.5,
            max_seqlen_q=8,
            metadata_capacity_rows=None,
            k_scale=None,
            v_scale=None,
        )
        done = Q.TSW7_PENDING_GATE.pop("done", False)
        Q.TSW7_PENDING_GATE.clear()
        assert done, "QSA merge gate not taken"
        return (o,)

    def info(self, s):
        import triton

        bn, kvh, as2 = 32, self.HKV, int(os.environ["TSW7_QSA_AS2"])
        sl = max(triton.cdiv(triton.cdiv(self.W, max(as2 // kvh, 16)), bn), 2) * bn
        grid = triton.cdiv(self.W, sl)
        want = min(max(as2 // (max(s["keep"], 1) * kvh), 1), grid)
        used = triton.cdiv(
            self.W, max(triton.cdiv(triton.cdiv(self.W, want), bn), 2) * bn
        )
        return f"kept {s['keep']} grid splits {grid} used {used}"

    def selfcheck(self, s):
        got = self.launch(s)[0]
        keep = s["keep"]
        # fp32 torch reference: per row, softmax over its valid slots, bf16 round, then x * sigmoid(gate) -> bf16
        ref = torch.zeros_like(got)
        for r in range(keep):
            sl = s["sel"][r]
            sl = sl[sl > 0].long()
            kk = s["k"][sl].float()
            vv = s["v"][sl].float()
            for h in range(self.HKV):
                hs = slice(h * 8, h * 8 + 8)
                sc = (s["q"][r, hs].float() @ kk[:, h].T) * self.D**-0.5
                o = (torch.softmax(sc, -1) @ vv[:, h]).to(torch.bfloat16).float()
                ref[r, hs] = (o * torch.sigmoid(s["gate"][r, hs].float())).to(
                    torch.bfloat16
                )
        # same kernel without the kept-row split rule (fixed split count), the path AS2 replaced
        old = os.environ["TSW7_QSA_AS2"]
        os.environ["TSW7_QSA_AS2"] = "0"
        try:
            base = self.launch(s)[0]
        finally:
            os.environ["TSW7_QSA_AS2"] = old
        return [
            ("vs fp32 torch reference", got, ref, False),
            ("vs AS2 off (fixed splits)", got, base, False),
        ]


class DConv:
    C, G, TAPS, BLK, T, EPS = 2048, 16, 2, 8, 8, 1e-6
    names = ["out", "residual_out"]

    def __init__(self):
        from tokenspeed.runtime import tsw7_walk as TW

        self.TW = TW

    def make(self, i):
        C, G, TAPS, T = self.C, self.G, self.TAPS, self.T
        x = (torch.randn(T, C, device=dev) * 3).to(torch.bfloat16)
        coef = (torch.randn(T, 2 * TAPS * (C // G), device=dev) * 0.3).to(
            torch.bfloat16
        )  # kernel_projection out
        delta = coef.view(T, 2, TAPS, C // G)[
            :, 1
        ]  # strided view, as DFlashGroupedConv passes it
        base = (torch.randn(2, TAPS, C, device=dev) * 0.5).to(torch.bfloat16)[1]
        res = (torch.randn(T, C, device=dev) * 2).to(torch.bfloat16)
        w = (torch.rand(C, device=dev) + 0.5).to(torch.bfloat16)
        return dict(x=x, delta=delta, base=base, res=res, w=w, coef=coef)

    def launch(self, s):
        return self.TW.conv_add_rmsnorm(
            s["x"], s["delta"], s["base"], self.BLK, self.G, s["res"], s["w"], self.EPS
        )

    def selfcheck(self, s):
        from tokenspeed_kernel.ops.conv._triton.grouped import dflash2_grouped_conv
        from tokenspeed_kernel.ops.layernorm.triton import rmsnorm

        got = self.launch(s)
        y = dflash2_grouped_conv(s["x"], s["delta"], s["base"], self.BLK, self.G)
        ro, rr = rmsnorm(y, s["w"], self.EPS, residual=s["res"])
        return [
            ("out vs grouped_conv + rmsnorm", got[0], ro, True),
            ("residual vs grouped_conv + rmsnorm", got[1], rr, True),
        ]


class Glue2:
    names = ["anchor_ids", "accept_lengths"]
    VOCAB = 248320

    def __init__(self):
        from tokenspeed.runtime import tsw7_walk as TW

        self.TW = TW
        self.bs = int(os.environ.get("GLUE_BS", "1"))

    def make(self, i):
        bs = self.bs
        block_ids = torch.randint(-5, 300000, (bs, 9), device=dev, dtype=torch.int32)
        acc = torch.randint(
            0, 9, (bs,), device=dev, dtype=torch.int64 if i % 2 else torch.int32
        )
        acc[0] = 0
        return dict(block_ids=block_ids, acc=acc)

    def launch(self, s):
        a = self.TW.clamp_rows(s["block_ids"][:, 0], torch.int64, 0, self.VOCAB - 1)
        b = self.TW.clamp_rows(
            s["acc"], s["acc"].dtype, 1, 2**31 - 1, 0, s["acc"].shape[0]
        )
        return a, b

    def selfcheck(self, s):
        got = self.launch(s)
        ra = s["block_ids"][:, 0].to(torch.int64).clamp(0, self.VOCAB - 1)
        rb = s["acc"].clone()
        rb[0 : rb.shape[0]].clamp_(min=1)
        return [
            ("anchor ids vs cast + clamp", got[0], ra, True),
            ("accept lengths vs clone + clamp", got[1], rb, True),
        ]


class SwiGLU:
    N, K = 12288, 2048
    names = ["act"]

    def __init__(self):
        from tokenspeed_kernel_amd.ops.gfx120x.gemm import w4v_decode as W
        from tokenspeed_kernel_amd.ops.gfx120x.gemm.w4a8_decode import quantize4

        self.W, self.q4 = W, quantize4

    def make(self, i):
        w = (torch.randn(self.N, self.K, device=dev) * 0.02).to(torch.bfloat16)
        packed, sc = self.q4(w)
        prep = self.W.prepare_swiglu(packed, sc)
        assert prep is not None
        keep = KEEPS[i % len(KEEPS)]
        x = torch.randn(8, self.K, device=dev).to(torch.bfloat16)
        out = torch.zeros(8, self.N // 2, device=dev, dtype=torch.bfloat16)
        return dict(
            packed=packed, sc=sc, prep=prep, x=x, tm=tmask(keep), keep=keep, out=out
        )

    def launch(self, s):
        return (
            self.W.w4v_decode(
                s["x"], s["prep"], out=s["out"], tmask=s["tm"], swiglu=True
            ),
        )

    def info(self, s):
        return f"kept {s['keep']}"

    def selfcheck(self, s):
        from tokenspeed_kernel.ops.activation.triton import silu_and_mul

        got = self.launch(s)[0]
        gu = self.W.w4v_decode(
            s["x"], self.W.prepare(s["packed"], s["sc"]), tmask=s["tm"]
        )
        ref = silu_and_mul(gu)
        k = s["keep"]
        return [
            (f"kept rows ({k}) vs w4v gate_up + silu_and_mul", got[:k], ref[:k], True)
        ]


class GdnChain:
    HV, V, HID, EPS = 32, 128, 2048, 1e-6
    names = ["out"]

    def __init__(self):
        from tokenspeed_kernel_amd.ops.gfx120x.gemm import w4v_decode as W
        from tokenspeed_kernel_amd.ops.gfx120x.gemm.w4a8_decode import quantize4

        self.W, self.q4 = W, quantize4

    def make(self, i):
        kd = self.HV * self.V
        proj = torch.randn(
            8, 12352, device=dev, dtype=torch.bfloat16
        )  # in_proj qkvzba output; z = cols 8192:12288
        gate = proj[:, 8192:12288]
        o = (torch.randn(8, kd, device=dev) * 0.5).to(torch.bfloat16)  # GDN core output
        nw = (1 + 0.1 * torch.randn(self.V, device=dev)).to(torch.bfloat16)
        prep = self.W.prepare(
            *self.q4((torch.randn(self.HID, kd, device=dev) * 0.02).to(torch.bfloat16))
        )
        assert prep is not None and prep[2:4] == (16, 0), prep[2:4]
        assert self.W.gated_norm_supported(8, kd, self.V, prep, dev)
        keep = KEEPS[i % len(KEEPS)]
        out = torch.zeros(8, self.HID, device=dev, dtype=torch.bfloat16)
        return dict(
            proj=proj,
            gate=gate,
            o=o,
            nw=nw,
            prep=prep,
            tm=tmask(keep),
            keep=keep,
            out=out,
        )

    def launch(self, s):
        return (
            self.W.w4v_decode_gated_norm(
                s["o"],
                s["gate"],
                s["nw"],
                self.EPS,
                s["prep"],
                out=s["out"],
                tmask=s["tm"],
            ),
        )

    def info(self, s):
        return f"kept {s['keep']}"

    def selfcheck(self, s):
        from tokenspeed_kernel.ops.activation.triton import rmsnorm_gated_sigmoid

        got = self.launch(s)[0]
        y = rmsnorm_gated_sigmoid(
            s["o"], s["gate"], s["nw"], self.EPS, self.HV, self.V, enable_pdl=False
        )
        ref = self.W.w4v_decode(y, s["prep"], tmask=s["tm"])
        k = s["keep"]
        return [
            (
                f"kept rows ({k}) vs rmsnorm_gated_sigmoid + w4v out_proj",
                got[:k],
                ref[:k],
                True,
            )
        ]


class TopK:
    E, TOPK = 256, 8
    names = ["weights", "ids"]

    def __init__(self):
        from tokenspeed_kernel.ops.moe._triton.softmax_topk import triton_softmax_topk

        self.f = triton_softmax_topk
        self.t = int(os.environ.get("TOPK_T", "4096"))

    def make(self, i):
        return dict(x=(torch.randn(self.t, self.E, device=dev) * 2).to(torch.bfloat16))

    def launch(self, s):
        return self.f(
            router_logits=s["x"],
            topk=self.TOPK,
            topk_indices_dtype=torch.int32,
            renormalize=True,
            routed_scaling_factor=1.0,
        )

    def selfcheck(self, s):
        w, ids = self.launch(s)
        rv, ri = torch.topk(s["x"].float(), self.TOPK, dim=1)
        rw = torch.softmax(rv, dim=1)
        # order-free: compare sorted id sets and sorted weights
        return [
            (
                "sorted ids vs torch topk",
                torch.sort(ids.long(), 1).values,
                torch.sort(ri, 1).values,
                True,
            ),
            (
                "sorted weights vs torch softmax(topk)",
                torch.sort(w, 1).values,
                torch.sort(rw, 1).values,
                False,
            ),
        ]


class DnGemv(DConv):
    N = 512
    names = ["proj", "normed", "residual_out"]

    def __init__(self):
        super().__init__()
        from tokenspeed_kernel_amd.ops.gfx120x.gemm import w8a8_decode as W8
        from tokenspeed_kernel_amd.ops.gfx120x.gemm.w8_decode import quantize

        self.W8, self.quant = W8, quantize

    def make(self, i):
        s = super().make(i)
        s["q"], s["s"] = self.quant(
            (torch.randn(self.N, self.C, device=dev) * 0.02).to(torch.bfloat16), 32
        )
        return s

    def launch(self, s):
        # the first call must be eager (allocates _dn_state); the harness's eager reference pass does that
        return self.W8.conv_add_rmsnorm_w8a8(
            s["x"],
            s["delta"],
            s["base"],
            self.BLK,
            self.G,
            s["res"],
            s["w"],
            self.EPS,
            s["q"],
            s["s"],
        )

    def selfcheck(self, s):
        got = self.launch(s)
        o, r = self.TW.conv_add_rmsnorm(
            s["x"], s["delta"], s["base"], self.BLK, self.G, s["res"], s["w"], self.EPS
        )
        p = self.W8.w8a8_decode(o, s["q"], s["s"])
        return [
            ("proj vs conv_add_rmsnorm -> w8a8_decode", got[0], p, True),
            ("normed vs conv_add_rmsnorm", got[1], o, True),
            ("residual vs conv_add_rmsnorm", got[2], r, True),
        ]


KERNELS = {
    "qsa4k": lambda: QSA(4096),
    "qsa16k": lambda: QSA(16384),
    "dconv": DConv,
    "glue2": Glue2,
    "swiglu": SwiGLU,
    "gdnchain": GdnChain,
    "topk": TopK,
    "dngemv": DnGemv,
}
if KERNEL not in KERNELS:
    sys.exit(f"KERNEL must be one of {sorted(KERNELS)}")
K = KERNELS[KERNEL]()
slots = [K.make(i) for i in range(NL)]
torch.cuda.synchronize()

# ---- eager: reference per slot (first call, also allocates any kernel state) and determinism check
refs = []
deterministic = True
for i, s in enumerate(slots):
    r0 = tuple(t.clone() for t in K.launch(s))
    for _ in range(2):
        r1 = K.launch(s)
        deterministic &= all(torch.equal(a, b) for a, b in zip(r0, r1))
    refs.append(r0)
    if hasattr(K, "info"):
        print(f"slot {i}: {K.info(s)}", flush=True)
torch.cuda.synchronize()
if TOL_ENV is not None:
    TOL = float(TOL_ENV)
    mode = f"tolerance {TOL:g} (forced by TOL)"
elif deterministic:
    TOL = 0.0
    mode = "bitwise (3 eager calls per slot bitwise equal; no atomics / order-dependent reductions)"
else:
    TOL = 2e-2
    mode = f"tolerance {TOL:g} relative (eager repeats differ: nondeterministic)"
print(f"KERNEL={KERNEL} compare mode: {mode}", flush=True)

# ---- harness self-check against the non-fused / reference path
sc_bad = 0
for i in sorted({0, NL - 1}):
    for name, got, ref, bit in K.selfcheck(slots[i]):
        eq = torch.equal(got, ref)
        d = maxdiff(got, ref)
        scale = ref.double().abs().max().item() if ref.numel() else 0.0
        # non-bitwise references (fp32 torch, other split count): within 2^-6 of the reference magnitude (2-4 bf16 ulps)
        ok = eq if bit else (d <= 2.0**-6 * scale)
        sc_bad += not ok
        print(
            f"self-check slot {i} {name}: max diff {d:.3e} (ref max |x| {scale:.3g}) bitwise {eq} "
            f"{'(bitwise expected)' if bit else ''} {'ok' if ok else 'MISMATCH'}",
            flush=True,
        )
torch.cuda.synchronize()
if sc_bad:
    print("self-check FAILED; harness or kernel wrong, not stressing", flush=True)
    sys.exit(2)

NAMES = list(K.names) + ["nonfinite"]
NO = len(K.names)
bad = torch.zeros(NL, NO + 1, dtype=torch.int32, device=dev)


def neq(a, b):
    if TOL == 0.0:
        if a.is_floating_point():
            it = {1: torch.int8, 2: torch.int16, 4: torch.int32, 8: torch.int64}[
                a.element_size()
            ]
            return (a.view(it) != b.view(it)).any()
        return (a != b).any()
    if not a.is_floating_point():
        return (a != b).any()
    af, bf = a.float(), b.float()
    return ((af - bf).abs() > TOL * (1.0 + bf.abs())).any()


def nonfinite(outs):
    fl = [~torch.isfinite(o).all() for o in outs if o.is_floating_point()]
    return (
        torch.stack(fl).any() if fl else torch.zeros((), dtype=torch.bool, device=dev)
    )


keep = []


def body(inject=False):
    for i in range(NL):
        outs = K.launch(slots[i])
        if inject and i == 0:
            o = outs[0]
            it = {1: torch.int8, 2: torch.int16, 4: torch.int32, 8: torch.int64}[
                o.element_size()
            ]
            o.view(-1)[:1].view(it).bitwise_xor_(1)
        flags = [neq(o, r) for o, r in zip(outs, refs[i])] + [nonfinite(outs)]
        bad[i] += torch.stack(flags).to(torch.int32)
        keep.append(outs)
        if FLUSH:
            fl_b.copy_(fl_a)


fl_a = torch.ones(FLUSH << 18, device=dev) if FLUSH else None
fl_b = torch.empty_like(fl_a) if FLUSH else None
body()
torch.cuda.synchronize()
assert bad.sum().item() == 0, ("eager body mismatch", bad.tolist())
keep.clear()
g = torch.cuda.CUDAGraph()
with torch.cuda.graph(g):
    body(INJECT)
bad.zero_()
if not INJECT:
    g.replay()
    torch.cuda.synchronize()
    assert bad.sum().item() == 0, ("first replay mismatch", bad.tolist())
    bad.zero_()

seen = 0
first = None
t0 = time.time()
t_warm = None
for rep in range(REPS):
    g.replay()
    torch.cuda.synchronize()
    if rep == 9:
        t_warm = (time.time(), rep + 1)
    if DETAIL:
        now = int(bad.sum())
        if now > seen:
            b = bad.cpu()
            for i in range(NL):
                for j in range(NO):
                    o, r = keep[i][j], refs[i][j]
                    if not torch.equal(o, r):
                        dif = (o.double() - r.double()).abs()
                        rows = (
                            (dif.reshape(o.shape[0], -1).amax(1) > 0)
                            .nonzero()
                            .flatten()
                            .tolist()
                        )
                        print(
                            f"  rep {rep} slot {i} {NAMES[j]}: max diff {dif.max().item():.3g}, "
                            f"{int((dif > 0).sum())} elements differ, rows {rows[:16]}",
                            flush=True,
                        )
                if not all(
                    torch.isfinite(o).all() for o in keep[i] if o.is_floating_point()
                ):
                    print(f"  rep {rep} slot {i}: non-finite output", flush=True)
            if first is None:
                first = rep
                print(f"FIRST BAD at replay {rep}: {b.tolist()}", flush=True)
            seen = now
    if rep % 2000 == 1999:
        print(
            f"progress: {rep + 1} replays ({(rep + 1) * NL} launches), bad so far {int(bad.sum())}, "
            f"{time.time() - t0:.0f}s",
            flush=True,
        )
torch.cuda.synchronize()
el = time.time() - t0
b = bad.cpu()
if t_warm is not None and REPS > t_warm[1]:
    per = (time.time() - t_warm[0]) / (REPS - t_warm[1])
else:
    per = el / max(REPS, 1)
print(
    f"KERNEL={KERNEL} FLUSH={FLUSH} NL={NL} REPS={REPS} launches {NL * REPS} in {el:.1f}s; "
    f"{per * 1e3:.3f} ms/replay (synchronized, flush included) -> 1M launches ~{per * 1e6 / NL / 3600:.2f} h",
    flush=True,
)
print(
    "mismatching launches per output:",
    {NAMES[j]: int(b[:, j].sum()) for j in range(NO + 1)},
    flush=True,
)
print("per slot:", [int(b[i].sum()) for i in range(NL)], flush=True)
if INJECT:
    ok = int(b[0, 0]) == REPS and int(b.sum()) == REPS
    print(
        f"INJECT check: slot 0 {NAMES[0]} counted {int(b[0, 0])} of {REPS} injected faults, "
        f"{int(b.sum()) - int(b[0, 0])} elsewhere -> {'HARNESS OK' if ok else 'HARNESS BROKEN'}",
        flush=True,
    )
else:
    print("FAIL" if b.sum() else "PASS", flush=True)
