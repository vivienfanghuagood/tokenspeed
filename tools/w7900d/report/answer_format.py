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
# answer_format.py REASON_DIR ARM=DIR[,DIR] ... -- answer-format behaviour on the reason-v1 GSM8K and synth sets (cap 1024): per reply,
# the checker's result, whether an answer phrase appears in the first 10% of the reply (answer before working), whether
# that first answer is right, whether the last answer phrase is right, and "key reached but not restated": the key
# appears in the reply text after a wrong first answer while no later answer phrase states it. Pairs are by prompt id.
import glob
import json
import re
import sys

R = sys.argv[
    1
]  # the reason-v1 directory: frozen sets (<set>/prompts) and runs/<arm>/<set>-c1024
NUM = r"[$\u20ac\u00a5]?\s*(-?\d[\d,]*(?:\.\d+)?)"
RXN = re.compile(
    r"(?:final answer|answer is|answer|最终答案|答案)\s*(?:is)?\s*[:：=]?\s*\**\s*"
    + NUM,
    re.I,
)
RXS = re.compile(r"final answer\s*[:：]\s*\**\s*([A-Za-z]+)", re.I)


def num(s):
    try:
        return float(s.replace(",", "").replace("$", "").strip())
    except Exception:
        return None


def same(kind, a, key):
    if kind == "final_number":
        return a is not None and num(a) is not None and abs(num(a) - float(key)) < 1e-6
    return a is not None and a.lower() == str(key).lower()


def load(dirs):
    out = {}
    for d in dirs:
        for f in glob.glob(f"{R}/runs/{d}/*-c1024/*-n*-r*.json"):
            j = json.load(open(f))
            setn = f.split("/")[-2].rsplit("-c", 1)[0]
            p = json.load(open(f"{R}/{setn}/prompts/{j['prompt_id']}.json"))
            a = p["answer"] if isinstance(p["answer"], dict) else eval(p["answer"])
            out[f"{setn}/{j['prompt_id']}"] = (
                j["content"] or "",
                j["row"]["check"],
                a,
                j["row"].get("finish_reason"),
            )
    return out


def feat(t, chk, a, fin):
    kind, key = a["type"], a["items"][0]
    if kind not in ("final_number", "final_name"):
        return None
    rx = RXN if kind == "final_number" else RXS
    ms = list(rx.finditer(t))
    first = ms[0] if ms else None
    last = ms[-1] if ms else None
    early = first is not None and first.start() < 0.10 * max(1, len(t))
    fr = first is not None and same(kind, first.group(1), key)
    lr = last is not None and same(kind, last.group(1), key)
    keytxt = (
        re.search(r"(?<![\d.])" + re.escape(str(key)) + r"(?![\d.])", t)
        if kind == "final_number"
        else re.search(r"\b" + re.escape(str(key)) + r"\b", t, re.I)
    )
    unrest = first is not None and not fr and not lr and keytxt is not None
    return dict(
        ok=chk == "correct",
        early=early,
        first_wrong=first is not None and not fr,
        last_right=lr,
        unrestated=unrest,
        nophrase=first is None,
        cap=fin == "length",
    )


arms = {}
for spec in sys.argv[2:]:
    name, dirs = spec.split("=", 1)
    arms[name] = {k: feat(*v) for k, v in load(dirs.split(",")).items()}
common = set.intersection(*[{k for k, v in a.items() if v} for a in arms.values()])
print(f"items with a number/name key common to all arms: {len(common)}")
for name, a in arms.items():
    n = len(common)
    s = lambda f: sum(a[k][f] for k in common)
    print(
        f"{name:8s} correct {s('ok'):3d}/{n}  answer-first {s('early'):3d}  first-answer-wrong {s('first_wrong'):3d}  "
        f"last-answer-right {s('last_right'):3d}  key-reached-not-restated {s('unrestated'):3d}  no-answer-phrase {s('nophrase'):3d}  hit-cap {s('cap'):3d}"
    )
if len(arms) == 2:
    (an, a), (bn, b) = arms.items()
    for f in ("ok", "unrestated", "early"):
        x = sum(a[k][f] and not b[k][f] for k in common)
        y = sum(b[k][f] and not a[k][f] for k in common)
        import math

        m = x + y
        p = (
            min(1, 2 * sum(math.comb(m, j) for j in range(min(x, y) + 1)) / 2**m)
            if m
            else 1
        )
        print(f"paired {f}: only-{an} {x}, only-{bn} {y}, exact McNemar p={p:.3f}")
    by = {}
    for k in common:
        t = k.split("/")[0].replace("16k", "").replace("4k", "")
        by.setdefault(t, [0, 0, 0, 0])
        by[t][0] += a[k]["ok"]
        by[t][1] += b[k]["ok"]
        by[t][2] += a[k]["unrestated"]
        by[t][3] += b[k]["unrestated"]
    for t, v in sorted(by.items()):
        print(
            f"  {t}: correct {an} {v[0]} / {bn} {v[1]}; key-reached-not-restated {an} {v[2]} / {bn} {v[3]}"
        )
