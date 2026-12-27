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

# GDN in_proj (N=12352, K=2048, M=8) w4v GEMV with the fused depthwise-conv epilogue, as qwen3_5 calls it
# (gemm/__init__.py -> w4v_decode(A, prep, out, tmask, conv=cv), cv from gdn.tsw7_conv_ctx): one request, 8-row verify
# window, retained ring [slots, 11, 8192] bf16 per layer, conv_state pool [pages, 8192, 3] bf16 per layer, conv weights
# [8192, 4] bf16, no bias, SiLU. NS distinct layers (weights 15.8 MB each, cold from DRAM; NS*15.8 MB >> 96 MB IC).
#
# OLD = the previous w4v_decode.py (path in env OLD), NEW = this tree (PYTHONPATH). Numerics: bitwise old vs new on every Out
# element (sentinel-filled first) and on the whole ring slot tensor, conv_state untouched, for keep 8 / 3 and ring head
# 5 (steady) / 0 (seed); diffs vs the unfused production chain (plain w4v + retained_conv1d_update) and vs fp32 torch.
# Timing: graph of NS launches (one per layer), REPS replays, interleaved rounds; profiler kernel time with a 192 MiB
# copy between launches (PROF=1).
import collections
import gzip
import importlib.util
import json
import os
import tempfile

import torch
from tokenspeed_kernel_amd.ops.gfx120x.gemm import w4v_decode as NEW
from tokenspeed_kernel_amd.ops.gfx120x.gemm.w4a8_decode import quantize4

OLD_PATH = os.environ["OLD"]
spec = importlib.util.spec_from_file_location("w4v_old", OLD_PATH)
OLD = importlib.util.module_from_spec(spec)
spec.loader.exec_module(OLD)

dev = "cuda"
torch.manual_seed(0)
N, K, C, RR, PAGES, SLOTS = 12352, 2048, 8192, 11, 8, 4
NS = int(os.environ.get("NS", "30"))
REPS = int(os.environ.get("REPS", "30"))
ROUNDS = int(os.environ.get("ROUNDS", "3"))
VARIANTS = os.environ.get(
    "VARIANTS", "old_conv,new_conv,old_plain,new_plain,unfused"
).split(",")
NEW_EPI = [int(v) for v in os.environ.get("NEW_EPI", "1").split(",")]
NSPLIT = int(
    os.environ.get("NSPLIT", "4")
)  # split (waves per CTA) for the new_* variants
props = torch.cuda.get_device_properties(0)
print(
    f"device {props.name} {props.gcnArchName} units {props.multi_processor_count} NS={NS}",
    flush=True,
)

TM = {kp: (torch.arange(8, device=dev) < kp).to(torch.int32) for kp in (8, 3)}
TM[0] = None  # no token mask (keep = 0 means: tmask=None, all 8 rows on the full path)
meta = dict(
    qsl=torch.tensor([0, 8], dtype=torch.int32, device=dev),
    read=torch.tensor([2], dtype=torch.int32, device=dev),
    live=torch.tensor([3], dtype=torch.int32, device=dev),
    slots=torch.tensor([1], dtype=torch.int64, device=dev),
    heads=torch.tensor([5], dtype=torch.int32, device=dev),
)


def deq(packed, sc):
    n, k2 = packed.shape
    p = packed.view(n, k2 // 16, 16).to(torch.int32)
    q = torch.cat([p & 0xF, p >> 4], -1).float()
    d = (sc & 0xFFFF).to(torch.int16).view(torch.float16).float()
    m = ((sc >> 16) & 0xFFFF).to(torch.int16).view(torch.float16).float()
    return (q * d[..., None] + m[..., None]).view(n, k2 * 2)


rings = torch.randn(NS, SLOTS, RR, C, device=dev).to(
    torch.bfloat16
)  # history.ring layout [layers, slots, R, C]
sets = []
for i in range(NS):
    w = (torch.randn(N, K, device=dev) * 0.02).to(torch.bfloat16)
    packed, sc = quantize4(w)
    prep = NEW.prepare(packed, sc)
    s = dict(
        packed=packed if i < 2 else None,
        sc=sc if i < 2 else None,
        prep=prep,
        x=torch.randn(8, K, device=dev).to(torch.bfloat16),
        out=torch.zeros(8, N, device=dev, dtype=torch.bfloat16),
        cw=(torch.randn(C, 4, device=dev) * 0.4).to(torch.bfloat16),
        cs=torch.randn(PAGES, C, 3, device=dev).to(torch.bfloat16),
        ring=rings[i],
    )
    if NSPLIT != 4:
        Q0, S0 = NEW.repack(packed, sc)
        s["prepn"] = (*NEW.relayout(Q0, S0, NSPLIT), NSPLIT, 1, N)
    else:
        s["prepn"] = prep
    s["cv"] = dict(
        ring=s["ring"],
        conv_state=s["cs"],
        weights=s["cw"],
        bias=None,
        channels=C,
        silu=True,
        **meta,
    )
    sets.append(s)
del w
Q, S = sets[0]["prep"][:2]
wbytes = Q.numel() * 4 + S.numel() * 4
print(
    f"prep cfg split={sets[0]['prep'][2]} layout={sets[0]['prep'][3]} Q+S={wbytes / 1e6:.2f} MB "
    f"(floor @860 GB/s {wbytes / 860e3:.2f} us), {NS} sets = {NS * wbytes / 2**20:.0f} MiB",
    flush=True,
)

try:
    from tokenspeed_kernel.ops.conv._triton.ring import retained_conv1d_update
except Exception as e:  # noqa: BLE001
    retained_conv1d_update = None
    print("no retained_conv1d_update:", e, flush=True)


def launch(v, s, keep, ne=1):
    tm = TM[keep]
    if v == "old_conv":
        return OLD.w4v_decode(s["x"], s["prep"], out=s["out"], tmask=tm, conv=s["cv"])
    if v == "new_conv":
        Qp, Sp, sp, lay, n = s["prepn"]
        return NEW.w4v(
            s["x"],
            Qp,
            Sp,
            n,
            out=s["out"],
            split=sp,
            layout=lay,
            nb=(n + 63) // 64,
            tmask=tm,
            conv=s["cv"],
            conv_epi=ne,
        )
    if v == "old_plain":
        return OLD.w4v_decode(s["x"], s["prep"], out=s["out"], tmask=tm)
    if v == "new_plain":
        return NEW.w4v_decode(s["x"], s["prepn"], out=s["out"], tmask=tm)
    if v == "unfused":
        OLD.w4v_decode(s["x"], s["prep"], out=s["out"], tmask=tm)
        return retained_conv1d_update(
            s["out"][:, :C],
            s["cw"],
            meta["read"],
            live_indices=meta["live"],
            ring=s["ring"],
            ring_heads=meta["heads"],
            record_slots=meta["slots"],
            page_count=PAGES,
            conv_state=s["cs"],
            activation="silu",
            draft_token_num=8,
            query_start_loc=meta["qsl"],
            bias=None,
            out=s["out"][:, :C],
        )
    raise ValueError(v)


def regs(ck):
    try:
        a = ck.asm["amdgcn"]
    except Exception:  # noqa: BLE001
        return "?"
    out = {}
    for key in (
        ".vgpr_count:",
        ".sgpr_count:",
        ".group_segment_fixed_size:",
        ".vgpr_spill_count:",
    ):
        for line in a.splitlines():
            if line.strip().startswith(key):
                out[key.strip(".:")] = line.split(":")[1].strip()
                break
    out["s_barrier"] = a.count("s_barrier")
    out["ds_load"] = sum(
        1
        for l in a.splitlines()
        if l.strip().startswith("ds_load") or l.strip().startswith("ds_read")
    )
    return out


SENT = -777.0


def numerics():
    print("\n=== numerics (slots 0, 1)", flush=True)
    for head in (5, 0):
        meta["heads"].fill_(head)
        for keep in (8, 3, 0):
            for i in (0, 1):
                s = sets[i]
                ring0 = s["ring"].clone()
                cs0 = s["cs"].clone()
                res = {}
                vs = ["old_conv"] + [f"new_conv{ne}" for ne in NEW_EPI]
                if retained_conv1d_update is not None:
                    vs.append("unfused")
                for v in vs:
                    s["ring"].copy_(ring0)
                    s["out"].fill_(SENT)
                    if v.startswith("new_conv"):
                        launch("new_conv", s, keep, int(v[8:]))
                    else:
                        launch(v, s, keep)
                    torch.cuda.synchronize()
                    res[v] = (
                        s["out"].clone(),
                        s["ring"].clone(),
                        torch.equal(s["cs"], cs0),
                    )
                # fp32 reference (half path: tokens >= 4 are zero when keep <= 4)
                y = s["x"].float() @ deq(s["packed"], s["sc"]).t()
                if 0 < keep <= 4:
                    y[4:] = 0
                kr_rows = keep if keep else 8
                raw = y[:, :C]
                if head == 0:
                    hist = cs0[meta["read"].item()].float().t()  # [3, C]
                    h0 = 3
                else:
                    h0 = head - 1
                    hist = torch.stack(
                        [ring0[1, (h0 - 3 + j) % RR].float() for j in range(3)]
                    )
                xx = torch.cat([hist, raw], 0)  # [11, C]
                cw = s["cw"].float()
                acc = sum(cw[:, w][None, :] * xx[w : w + 8] for w in range(4))
                conv_ref = acc * torch.sigmoid(acc)
                ref_out = torch.cat([conv_ref, y[:, C:]], 1)
                o_old, r_old, _ = res["old_conv"]
                for v in vs:
                    o, r, csok = res[v]
                    sent_left = (o == SENT).sum().item()
                    line = (
                        f"head={head} keep={keep} slot{i} {v:10s}: out bitwise_vs_old={torch.equal(o, o_old)} "
                        f"ring bitwise_vs_old={torch.equal(r, r_old)} conv_state_untouched={csok} "
                        f"sentinel_left={sent_left}"
                    )
                    if not torch.equal(o, o_old):
                        d = (o.float() - o_old.float()).abs()
                        line += f" maxabs_vs_old(conv/rest)={d[:, :C].max().item():.3e}/{d[:, C:].max().item():.3e}"
                    if not torch.equal(r, r_old):
                        line += f" ring maxabs_vs_old={(r.float() - r_old.float()).abs().max().item():.3e}"
                    of = o.float()
                    dk = (of[:kr_rows] - ref_out[:kr_rows]).abs()
                    line += (
                        f" | vs fp32 rows<keep: conv maxabs {dk[:, :C].max().item():.3e} "
                        f"(ref max {ref_out[:kr_rows, :C].abs().max().item():.2f}) rest maxabs "
                        f"{dk[:, C:].max().item():.3e} (ref max {ref_out[:kr_rows, C:].abs().max().item():.2f})"
                    )
                    # ring kept rows vs bf16(fp32 raw)
                    hd = 3 if head == 0 else head - 1
                    kr = torch.stack([r[1, (hd + t) % RR] for t in range(8)]).float()
                    line += f" ring kept maxabs vs fp32 {(kr[:kr_rows] - raw[:kr_rows]).abs().max().item():.3e}"
                    print("   ", line, flush=True)
                    if v != "old_conv":
                        # Untouched outside the written set: other slots of the ring identical to the input.
                        other = torch.equal(
                            torch.cat([r[:1], r[2:]]), torch.cat([ring0[:1], ring0[2:]])
                        )
                        if not other:
                            print("    !! other ring slots modified", flush=True)
                s["ring"].copy_(ring0)
    meta["heads"].fill_(5)


def gtime(fn):
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    g.replay()
    torch.cuda.synchronize()
    return g


def replay_us(g, n):
    v = []
    for _ in range(REPS):
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(
            enable_timing=True
        )
        e0.record()
        g.replay()
        e1.record()
        torch.cuda.synchronize()
        v.append(e0.elapsed_time(e1) * 1e3 / n)
    v.sort()
    return v[len(v) // 2], v[0]


def prof_durs(g, n=3):
    from torch.profiler import ProfilerActivity, profile

    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as p:
        for _ in range(n):
            g.replay()
        torch.cuda.synchronize()
    fd, path = tempfile.mkstemp(suffix=".json")
    os.close(fd)
    p.export_chrome_trace(path)
    ev = json.load(open(path))["traceEvents"]
    os.unlink(path)
    by = collections.defaultdict(list)
    for e in ev:
        if e.get("ph") == "X" and e.get("cat") == "kernel":
            by[e["name"][:32]].append(e["dur"])
    out = {}
    for nm, v in by.items():
        v.sort()
        out[nm] = f"n={len(v)} med={v[len(v) // 2]:.2f}"
    return out


def timing():
    keeps = [int(k) for k in os.environ.get("KEEPS", "8,3").split(",")]
    vlist = []
    for v in VARIANTS:
        if v == "unfused" and retained_conv1d_update is None:
            continue
        if v == "new_conv":
            vlist += [(v, ne) for ne in NEW_EPI]
        else:
            vlist.append((v, 1))
    # compile + registers
    for v, ne in vlist:
        launch(v, sets[0], 8, ne)
        if v != "unfused":
            M = OLD if v.startswith("old") else NEW
            s0 = sets[0]
            Qp, Sp, sp, lay, n = s0["prep"] if v.startswith("old") else s0["prepn"]
            kw = dict(conv=s0["cv"]) if v.endswith("conv") else {}
            if v == "new_conv":
                kw["conv_epi"] = ne
            ck = M.w4v(
                s0["x"],
                Qp,
                Sp,
                n,
                out=s0["out"],
                split=sp,
                layout=lay,
                nb=(n + 63) // 64,
                tmask=TM[8],
                **kw,
            )
            print(f"regs {v}{ne if v == 'new_conv' else ''}: {regs(ck)}", flush=True)
    torch.cuda.synchronize()
    graphs = {}
    for keep in keeps:
        for v, ne in vlist:

            def fn(v=v, ne=ne, keep=keep):
                for s in sets:
                    launch(v, s, keep, ne)

            graphs[(keep, v, ne)] = gtime(fn)
    res = collections.defaultdict(list)
    for r in range(ROUNDS):
        for key, g in graphs.items():
            res[key].append(replay_us(g, NS)[0])
    print(
        f"\n=== graph-timed us/launch (median of {REPS} replays, {ROUNDS} interleaved rounds; NS={NS})",
        flush=True,
    )
    for key, v in res.items():
        keep, name, ne = key
        lab = f"{name}{ne if name == 'new_conv' else ''}"
        print(
            f"  keep={keep} {lab:10s}: {' '.join(f'{x:.2f}' for x in v)}  -> med {sorted(v)[len(v) // 2]:.2f} us",
            flush=True,
        )
    if os.environ.get("PROF", "1") == "1":
        fa = torch.ones(192 << 18, device=dev)
        fb = torch.empty_like(fa)
        print("\n=== profiler kernel time, 192 MiB copy between launches", flush=True)
        for keep in keeps:
            for v, ne in vlist:

                def fn2(v=v, ne=ne, keep=keep):
                    for s in sets:
                        launch(v, s, keep, ne)
                        fb.copy_(fa)

                g2 = gtime(fn2)
                kd = prof_durs(g2)
                lab = f"{v}{ne if v == 'new_conv' else ''}"
                print(f"  keep={keep} {lab:10s}: {kd}", flush=True)
                del g2


if os.environ.get("NUM", "1") == "1":
    numerics()
if os.environ.get("TIME", "1") == "1":
    timing()
