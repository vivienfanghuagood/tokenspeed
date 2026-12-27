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


"""Replay one GSM8K test problem REPS times (greedy, thinking off, as gsm_full.py) and log each result.
usage: GSM8K_TEST=gsm8k_test.jsonl gsm_rep.py PORT OUT I REPS"""

import hashlib
import json
import os
import sys
import urllib.request

port, out, idx, reps = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
row = [json.loads(l) for l in open(os.environ.get("GSM8K_TEST", "gsm8k_test.jsonl"))][
    idx
]
SYS = "Solve the problem. End your reply with a final line of the form: The answer is N"
body = {
    "model": "qwen4",
    "messages": [
        {"role": "system", "content": SYS},
        {"role": "user", "content": row["question"]},
    ],
    "temperature": 0,
    "max_tokens": 1536,
    "chat_template_kwargs": {"enable_thinking": False},
}
ref = row["answer"].split("####")[-1].strip()
with open(out, "w") as f:
    for k in range(reps):
        try:
            r = json.load(
                urllib.request.urlopen(
                    urllib.request.Request(
                        f"http://127.0.0.1:{port}/v1/chat/completions",
                        data=json.dumps(body).encode(),
                        headers={"Content-Type": "application/json"},
                    ),
                    timeout=3600,
                )
            )
            txt = r["choices"][0]["message"].get("content") or ""
            rec = {
                "k": k,
                "ct": r["usage"]["completion_tokens"],
                "finish": r["choices"][0].get("finish_reason"),
                "sha": hashlib.sha256(txt.encode()).hexdigest()[:12],
                "tail": txt[-60:],
            }
        except Exception as e:  # noqa: BLE001
            rec = {
                "k": k,
                "ct": 0,
                "finish": f"error: {e}"[:200],
                "sha": "",
                "tail": "",
            }
        f.write(json.dumps(rec) + "\n")
        f.flush()
recs = [json.loads(l) for l in open(out)]
print(
    f"GSMREP i={idx} ref={ref} n={len(recs)} stop={sum(r['finish']=='stop' for r in recs)} "
    f"bad={sum(r['finish']!='stop' for r in recs)} distinct_sha={len({r['sha'] for r in recs})} ct={sorted({r['ct'] for r in recs})}"
)
