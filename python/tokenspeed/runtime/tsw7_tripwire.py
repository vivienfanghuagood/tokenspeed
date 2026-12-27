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

"""Host-side tripwire for degenerate decodes (TSW7_TRIPWIRE=1). Not a gate: it only leaves evidence.

Runs on the completion thread on the already-copied CPU results of each decode step, so it adds no GPU work and no
sync. Per request it fires (once per trigger) when

- ``invalid``: a sampled token id is at or above TSW7_TRIPWIRE_VOCAB (default: the model's last id, the value the
  executor clamps out-of-range ids to), or the row's NaN flag is set (with --enable-nan-detection);
- ``run``: TSW7_TRIPWIRE_RUN (default 64) consecutive decode steps keep exactly one token (no draft accepted).

Each trip prints one ``TSW7_TRIPWIRE`` line and, with TSW7_TRIPWIRE_FILE set, appends a JSON record: request id,
trigger, step, the request's last tokens and kept lengths, the row's NaN flag and every TSW7_* variable.
"""

from __future__ import annotations

import collections
import json
import os
import sys
import time

ON = os.environ.get("TSW7_TRIPWIRE") == "1"
_RUN = int(os.environ.get("TSW7_TRIPWIRE_RUN", "64"))
_VOCAB = int(os.environ.get("TSW7_TRIPWIRE_VOCAB", "0"))
_FILE = os.environ.get("TSW7_TRIPWIRE_FILE", "")
_KEEP = 64
_MAX_REQS = 4096


class _Req:
    __slots__ = ("tokens", "lengths", "run", "fired", "steps")

    def __init__(self) -> None:
        self.tokens = collections.deque(maxlen=_KEEP)
        self.lengths = collections.deque(maxlen=_KEEP)
        self.run = 0
        self.fired = set()
        self.steps = 0


_reqs: collections.OrderedDict = collections.OrderedDict()
_step = 0


def _trip(rid, r: _Req, trigger: str, nan_flag) -> None:
    rec = {
        "time": time.time(),
        "pid": os.getpid(),
        "trigger": trigger,
        "request": str(rid),
        "host_step": _step,
        "request_steps": r.steps,
        "run": r.run,
        "nan_flag": nan_flag,
        "last_tokens": list(r.tokens),
        "last_kept_lengths": list(r.lengths),
        "env": {k: v for k, v in sorted(os.environ.items()) if k.startswith("TSW7_")},
    }
    print(
        f"TSW7_TRIPWIRE {trigger} request {rid} step {r.steps} run {r.run} nan_flag {nan_flag} "
        f"last_tokens {list(r.tokens)[-16:]}",
        file=sys.stderr,
        flush=True,
    )
    if _FILE:
        try:
            with open(_FILE, "a") as f:
                f.write(json.dumps(rec) + "\n")
        except OSError as e:
            print(
                f"TSW7_TRIPWIRE could not write {_FILE}: {e}",
                file=sys.stderr,
                flush=True,
            )


def observe(request_ids, num_extends: int, results, vocab_size: int) -> None:
    """Check the decode rows of one landed forward (results already synced to the CPU)."""
    global _step
    if (
        not request_ids
        or results.output_tokens is None
        or results.output_lengths is None
    ):
        return
    _step += 1
    toks = results.output_tokens.reshape(-1).tolist()
    lens = results.output_lengths.tolist()
    nan = (
        results.output_nan_flags.tolist()
        if results.output_nan_flags is not None
        else None
    )
    bs = len(lens)
    if bs == 0:
        return
    stride = len(toks) // bs
    limit = _VOCAB if _VOCAB > 0 else vocab_size - 1
    for i in range(num_extends, min(bs, len(request_ids))):
        rid = request_ids[i]
        r = _reqs.get(rid)
        if r is None:
            r = _reqs[rid] = _Req()
            if len(_reqs) > _MAX_REQS:
                _reqs.popitem(last=False)
        n = lens[i]
        row = toks[i * stride : i * stride + max(0, min(n, stride))]
        r.steps += 1
        r.tokens.extend(row)
        r.lengths.append(n)
        r.run = r.run + 1 if n == 1 else 0
        flag = nan[i] if nan is not None and i < len(nan) else None
        if "invalid" not in r.fired and (any(t >= limit for t in row) or flag):
            r.fired.add("invalid")
            _trip(rid, r, "invalid", flag)
        if "run" not in r.fired and r.run >= _RUN:
            r.fired.add("run")
            _trip(rid, r, "run", flag)
