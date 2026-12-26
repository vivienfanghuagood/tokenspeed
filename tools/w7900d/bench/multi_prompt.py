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

"""Single-user decode over many short prompts, one request at a time (streaming, greedy, thinking off).

usage: multi_prompt.py URL MODEL QUESTIONS.jsonl N OUT.jsonl [--max-tokens 256]

QUESTIONS.jsonl holds one {"question": ...} per line (e.g. a GSM8K test file). Prints one summary line:
prompts, output tokens, streamed chunks, tokens per chunk (= accepted tokens per decode step) and the aggregate
decode tok/s = sum(completion_tokens - 1) / sum(t_last_token - t_first_token). Unlike one long prompt, a small
numerical change that flips an early greedy token moves only some of the N trajectories, so the totals compare
configurations that are not bitwise identical.
"""

import argparse
import json
import time
import urllib.request

ap = argparse.ArgumentParser()
ap.add_argument("url")
ap.add_argument("model")
ap.add_argument("questions")
ap.add_argument("n", type=int)
ap.add_argument("out")
ap.add_argument("--max-tokens", type=int, default=256)
a = ap.parse_args()
SYS = "Solve the problem. End your reply with a final line of the form: The answer is N"


def stream(question):
    body = {
        "model": a.model,
        "messages": [
            {"role": "system", "content": SYS},
            {"role": "user", "content": question},
        ],
        "temperature": 0,
        "max_tokens": a.max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": False},
    }
    req = urllib.request.Request(
        a.url.rstrip("/") + "/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.monotonic()
    first = last = None
    chunks = 0
    usage = {}
    with urllib.request.urlopen(req, timeout=3600) as resp:
        for raw in resp:
            line = raw.decode().strip()
            if not line.startswith("data:"):
                continue
            d = line[5:].strip()
            if d == "[DONE]":
                break
            e = json.loads(d)
            usage = e.get("usage") or usage
            for ch in e.get("choices", []):
                if ch.get("delta", {}).get("content"):
                    now = time.monotonic() - t0
                    first = now if first is None else first
                    last = now
                    chunks += 1
    return {
        "ct": usage.get("completion_tokens", 0),
        "chunks": chunks,
        "decode_s": (last - first) if first is not None else 0.0,
    }


qs = [json.loads(line)["question"] for line in open(a.questions)][: a.n]
rows = []
with open(a.out, "w") as f:
    for i, q in enumerate(qs):
        r = dict(i=i, **stream(q))
        rows.append(r)
        f.write(json.dumps(r) + "\n")
ct = sum(r["ct"] for r in rows)
ch = sum(r["chunks"] for r in rows)
dec = sum(r["decode_s"] for r in rows)
print(
    f"prompts {len(rows)} tokens {ct} chunks {ch} tok/chunk {ct / max(ch, 1):.3f}"
    f" decode {sum(max(r['ct'] - 1, 0) for r in rows) / max(dec, 1e-9):.1f}"
)
