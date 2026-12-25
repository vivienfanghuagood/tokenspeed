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

import os as _os

# RDMA block-iterator overflow: https://github.com/torvalds/linux/commit/15fe76e23615
# Safe MR limit: https://github.com/kvcache-ai/Mooncake/pull/5113
_os.environ.setdefault("MC_MAX_MR_SIZE", str(1 << 32))

from tokenspeed._logging import suppress_noisy_third_party_logs  # noqa: E402

_suppress_noisy_third_party_logs = suppress_noisy_third_party_logs

_suppress_noisy_third_party_logs()

import os as _tsw7_os

if _tsw7_os.environ.get("TSW7_GRAPH_DUMP"):
    import collections as _c
    import ctypes as _ct
    import sys as _sys

    import torch as _tsw7_torch

    _hip = _ct.CDLL("libamdhip64.so")
    _TYPES = {
        0: "kernel",
        1: "memcpy",
        2: "memset",
        3: "host",
        4: "graph",
        5: "empty",
        6: "wait_event",
        7: "event_record",
        8: "ext_sem_signal",
        9: "ext_sem_wait",
        10: "mem_alloc",
        11: "mem_free",
        12: "memcpy_from_symbol",
        13: "memcpy_to_symbol",
    }
    _n = [0]

    def _tsw7_hook(g):
        try:
            h = _ct.c_void_p(g.raw_cuda_graph())
            cnt = _ct.c_size_t(0)
            _hip.hipGraphGetNodes(h, None, _ct.byref(cnt))
            nodes = (_ct.c_void_p * cnt.value)()
            _hip.hipGraphGetNodes(h, nodes, _ct.byref(cnt))
            types = _c.Counter()
            for nd in nodes:
                t = _ct.c_int(-1)
                _hip.hipGraphNodeGetType(_ct.c_void_p(nd), _ct.byref(t))
                types[_TYPES.get(t.value, t.value)] += 1
            _n[0] += 1
            d = _tsw7_os.environ["TSW7_GRAPH_DUMP"]
            path = f"{d}/g{_tsw7_os.getpid()}-{_n[0]:03d}"
            if cnt.value > 200:
                _hip.hipGraphDebugDotPrint(h, (path + ".dot").encode(), _ct.c_uint(1))
            print(
                f"[tsw7-graph] {path} nodes={cnt.value} {dict(types)}",
                file=_sys.stderr,
                flush=True,
            )
        except Exception as e:
            print(f"[tsw7-graph] hook failed: {e!r}", file=_sys.stderr, flush=True)

    _tsw7_torch.cuda.graphs.register_graph_capture_end_hook(_tsw7_hook)
