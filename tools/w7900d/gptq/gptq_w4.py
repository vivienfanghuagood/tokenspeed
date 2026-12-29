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
# MODEL_DIR=... gptq_w4.py H.pt OUT.pt [NAME_RE] -- GPTQ (Frantar et al. 2022) for the dense int4 decode copies, in the exact
# quantize4 format of tokenspeed_kernel_amd gfx120x/gemm/w4a8_decode.py (asymmetric, group 32 along K, fp16 d and m,
# codes q in 0..15, value = q * d + m, packed low nibble = first 16 codes of a group). Group (d, m) are fitted on the
# error-updated weights when the column loop enters the group (min/max init + least-squares refit, as quantize4).
# Weights come from the checkpoint (bf16); H = sum x^T x of each weight's prefill inputs (calib.sh). Prints the
# activation-weighted output error tr(dW H dW^T)/tr(W H W^T) of round-to-nearest (quantize4) and of GPTQ.
import json
import os
import re
import sys

import torch
from safetensors import safe_open
from tokenspeed_kernel_amd.ops.gfx120x.gemm.w4a8_decode import dequantize4, quantize4

M = (
    os.environ["MODEL_DIR"].rstrip("/") + "/"
)  # the bf16-dense checkpoint the server loads
idx = json.load(open(M + "model.safetensors.index.json"))["weight_map"]
DAMP, BLOCK, G = 0.01, 128, 32


def fit_group(
    w,
):  # w [N, 32] fp32 -> (d, m) [N, 1] fp16-rounded, as quantize4 with iters=2
    mn, mx = w.amin(-1, keepdim=True), w.amax(-1, keepdim=True)
    d, m = ((mx - mn) / 15).clamp_min(1e-12), mn
    for i in range(3):
        d = d.half().float().clamp_min(6e-8)
        m = m.half().float()
        q = ((w - m) / d).round().clamp(0, 15)
        if i == 2:
            break
        n_ = 32.0
        sq, sx, sqq, sqx = (
            q.sum(-1, True),
            w.sum(-1, True),
            (q * q).sum(-1, True),
            (q * w).sum(-1, True),
        )
        den = n_ * sqq - sq * sq
        ok = den > 0
        dn = torch.where(ok, (n_ * sqx - sq * sx) / den.clamp_min(1e-12), d)
        mnw = torch.where(ok, (sx - dn * sq) / n_, m)
        good = dn > 0
        d = torch.where(good, dn, d)
        m = torch.where(good, mnw, m)
    return d, m


def gptq(W, H):
    W = W.clone().float()
    n, k = W.shape
    H = H.clone()
    dead = torch.diag(H) == 0
    H[dead, dead] = 1
    W[:, dead] = 0
    H += DAMP * torch.mean(torch.diag(H)) * torch.eye(k, device=W.device)
    Hinv = torch.linalg.cholesky(
        torch.cholesky_inverse(torch.linalg.cholesky(H)), upper=True
    )
    Q = torch.zeros(n, k, dtype=torch.uint8, device=W.device)
    D = torch.zeros(n, k // G, device=W.device)
    Mn = torch.zeros(n, k // G, device=W.device)
    for i1 in range(0, k, BLOCK):
        i2 = min(i1 + BLOCK, k)
        W1 = W[:, i1:i2].clone()
        E1 = torch.zeros_like(W1)
        Hi = Hinv[i1:i2, i1:i2]
        for i in range(i2 - i1):
            c = i1 + i
            if c % G == 0:
                d, m = fit_group(W1[:, i : i + G])
                D[:, c // G] = d[:, 0]
                Mn[:, c // G] = m[:, 0]
            d, m = D[:, c // G], Mn[:, c // G]
            w = W1[:, i]
            q = ((w - m) / d).round().clamp(0, 15)
            Q[:, c] = q.to(torch.uint8)
            err = (w - (q * d + m)) / Hi[i, i]
            W1[:, i:] -= err[:, None] * Hi[i, i:][None, :]
            E1[:, i] = err
        W[:, i2:] -= E1 @ Hinv[i1:i2, i2:]
    qv = Q.view(n, k // G, G)
    packed = (qv[..., :16] | (qv[..., 16:] << 4)).reshape(n, k // 2).contiguous()
    dh = D.half().view(torch.int16).to(torch.int32) & 0xFFFF
    mh = Mn.half().view(torch.int16).to(torch.int32) & 0xFFFF
    return packed, (dh | (mh << 16)).contiguous()


def werr(W, Wq, H):
    # tr(A H A^T) as sum((A H) * A): N x K memory, not N x N (the LM head has 248k rows).
    dW, Wf = (Wq - W).float(), W.float()
    return (((dW @ H) * dW).sum() / ((Wf @ H) * Wf).sum()).item()


Hs = torch.load(sys.argv[1])
out = {}
rx = re.compile(sys.argv[3] if len(sys.argv) > 3 else ".")
# W_PT (optional): the runtime bf16 weights dumped next to H.pt (fused projections such as qkv / gate_up / in_proj
# exist only at runtime); without it the weights are read from the checkpoint by name.
Ws = torch.load(os.environ["W_PT"]) if os.environ.get("W_PT") else None
tot = {"rtn": [], "gptq": []}
for name, (H, ns) in sorted(Hs.items()):
    if not name.startswith("m0:") or not rx.search(name):
        continue
    if Ws is not None and name in Ws:
        W = Ws[name].cuda()
    else:
        W = None
    tail = name[3:].split("layers.", 1)[-1]
    tails = [
        "layers." + tail,
        "layers." + tail.replace(".o_proj.", ".self_attn.o_proj."),
    ]
    keys = sorted(
        {
            kk
            for kk in idx
            for t in tails
            if kk.endswith(t) and kk.startswith("model.language_model.")
        }
    )
    if W is None:
        if len(keys) != 1:
            print("no unique checkpoint key for", name, keys[:3])
            continue
        with safe_open(M + idx[keys[0]], "pt") as f:
            W = f.get_tensor(keys[0]).cuda()
    H = H.cuda().float() / ns
    pr, sr = quantize4(W)
    er = werr(W, dequantize4(pr, sr), H)
    pg, sg = gptq(W, H)
    eg = werr(W, dequantize4(pg, sg), H)
    out[name] = (pg.cpu(), sg.cpu())
    tot["rtn"].append(er)
    tot["gptq"].append(eg)
    print(
        f"{name:60s} [{W.shape[0]}x{W.shape[1]}] n={ns} rtn {er:.4e} gptq {eg:.4e} ratio {eg / er:.3f}",
        flush=True,
    )
torch.save(out, sys.argv[2])
import statistics as S

print(
    f"weights {len(out)} mean rel err rtn {S.mean(tot['rtn']):.4e} gptq {S.mean(tot['gptq']):.4e}"
)
