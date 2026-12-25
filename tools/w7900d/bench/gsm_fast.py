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

"""GSM8K subset, thinking off, greedy, 3 parallel. usage: gsm_fast.py PORT OUT N [GSM8K_TEST_JSONL]"""

import concurrent.futures as cf
import json
import re
import sys
import urllib.request

port, out, n = sys.argv[1], sys.argv[2], int(sys.argv[3])
ROWS = [
    json.loads(l)
    for l in open(sys.argv[4] if len(sys.argv) > 4 else "gsm8k_test.jsonl")
][:n]
SYS = "Solve the problem. End your reply with a final line of the form: The answer is N"


def num(s):
    m = re.findall(r"-?\d[\d,]*\.?\d*", s or "")
    try:
        return float(m[-1].replace(",", "").rstrip(".")) if m else None
    except ValueError:
        return None


def one(i):
    row = ROWS[i]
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
    ref = float(row["answer"].split("####")[-1].strip().replace(",", ""))
    got = num(txt)
    return {
        "i": i,
        "ok": got is not None and abs(got - ref) < 1e-6,
        "ct": r["usage"]["completion_tokens"],
        "finish": r["choices"][0].get("finish_reason"),
    }


with cf.ThreadPoolExecutor(3) as ex, open(out, "w") as f:
    rs = list(ex.map(one, range(len(ROWS))))
    for r in rs:
        f.write(json.dumps(r) + "\n")
print(
    f"GSM {sum(r['ok'] for r in rs)}/{len(rs)} tokens {sum(r['ct'] for r in rs)} truncated {sum(r['finish']!='stop' for r in rs)}"
)
