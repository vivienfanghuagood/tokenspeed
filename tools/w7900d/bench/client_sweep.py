#!/usr/bin/env python3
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

"""Client-side-timed sweep with Strata-rdna3's frozen Qwen4-v2 prompts and request body (greedy, seed 42, thinking off,
no prompt cache, 256 output tokens). Works for any OpenAI-compatible server; does not trust server 'timings'.
usage: client_sweep.py URL MODEL TEXT LENGTHS OUT [--reps 3] [--max-tokens 256]
prefill tok/s = prompt_tokens / TTFT ; decode tok/s = (completion_tokens - 1) / (t_last_token - t_first_token).
"""

import argparse
import json
import os
import statistics as st
import sys
import time
import urllib.request
from pathlib import Path

# Strata's benchmark package (frozen Qwen4-v2 prompts): set STRATA_BENCHMARKS to <strata>/src/benchmarks
sys.path.insert(0, os.environ.get("STRATA_BENCHMARKS", "strata/src/benchmarks"))
from strata_benchmarks import prompts

ap = argparse.ArgumentParser()
ap.add_argument("url")
ap.add_argument("model")
ap.add_argument("text")
ap.add_argument("lengths")
ap.add_argument("out")
ap.add_argument("--reps", type=int, default=3)
ap.add_argument("--max-tokens", type=int, default=256)
ap.add_argument("--no-effort", action="store_true")
a = ap.parse_args()
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)


def body(p, n):
    b = prompts.request_body(p, n, a.model, not a.no_effort)
    return b


def stream(b):
    t0 = time.monotonic()
    first = last = None
    content = []
    usage = {}
    n_chunks = 0
    r = urllib.request.Request(
        a.url.rstrip("/") + "/v1/chat/completions",
        data=json.dumps(b).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(r, timeout=7200) as resp:
        for raw in resp:
            line = raw.decode().strip()
            if not line.startswith("data:"):
                continue
            d = line[5:].strip()
            if d == "[DONE]":
                break
            e = json.loads(d)
            if "error" in e:
                raise RuntimeError(e)
            usage = e.get("usage") or usage
            for ch in e.get("choices", []):
                dl = ch.get("delta", {})
                txt = (dl.get("content") or "") + (dl.get("reasoning_content") or "")
                if txt:
                    now = time.monotonic() - t0
                    if first is None:
                        first = now
                    last = now
                    n_chunks += 1
                    content.append(dl.get("content") or "")
    return dict(
        ttft=first,
        last=last,
        wall=time.monotonic() - t0,
        content="".join(content),
        usage=usage,
        chunks=n_chunks,
    )


# warm-up until decode speed is stable, then one 1K prompt
prev = None
for _ in range(6):
    w = stream(body("Write a short paragraph about warehouse inventory checks.", 128))
    c = w["usage"].get("completion_tokens", 0)
    tps = (c - 1) / max(1e-9, w["last"] - w["ttft"])
    print(f"warmup decode {tps:.1f} tok/s ({c} tok)", flush=True)
    if prev and abs(tps / prev - 1) < 0.05:
        break
    prev = tps
stream(body(prompts.load_frozen("Qwen4", a.text, 1024, 9, "v2"), 32))
summary = []
for n in [int(x) for x in a.lengths.split(",")]:
    rows = []
    for rep in range(a.reps):
        r = stream(
            body(prompts.load_frozen("Qwen4", a.text, n, rep, "v2"), a.max_tokens)
        )
        u = r["usage"]
        pt, ct = u.get("prompt_tokens"), u.get("completion_tokens")
        row = dict(
            n=n,
            rep=rep,
            prompt_tokens=pt,
            completion=ct,
            ttft=r["ttft"],
            prefill=pt / r["ttft"],
            decode=(ct - 1) / max(1e-9, r["last"] - r["ttft"]),
            chunks=r["chunks"],
            cached=(u.get("prompt_tokens_details") or {}).get("cached_tokens"),
            retrieval=prompts.classify_retrieval(r["content"]),
        )
        rows.append(row)
        (out / f"n{n}-r{rep}.json").write_text(
            json.dumps(
                dict(row=row, content=r["content"], usage=u),
                indent=1,
                ensure_ascii=False,
            )
        )
        print(
            f"n{n} r{rep}: prompt {pt} cached {row['cached']} ttft {row['ttft']:.2f}s prefill {row['prefill']:.0f} "
            f"decode {row['decode']:.1f} out {ct} chunks {r['chunks']} ret={row['retrieval']}",
            flush=True,
        )
    m = dict(
        n=n,
        text=a.text,
        prefill=st.median(x["prefill"] for x in rows),
        decode=st.median(x["decode"] for x in rows),
        ttft=st.median(x["ttft"] for x in rows),
    )
    summary.append(m)
    print(
        f"MEDIAN n{n} {a.text}: prefill {m['prefill']:.0f} decode {m['decode']:.1f} ttft {m['ttft']:.2f}",
        flush=True,
    )
(out / "summary.json").write_text(json.dumps(summary, indent=1))
