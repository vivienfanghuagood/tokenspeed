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

# Host watchdog test: a kernel that spins until a flag is set (never), then _tsw7_watchdog_arm with a 3 s deadline
# must abort the process with the TSW7 watchdog message.
import os
import time

import torch

os.environ["TSW7_WATCHDOG_S"] = "3"
from tokenspeed_kernel_amd._triton import gl, gluon

from tokenspeed.runtime.execution import forward_step as FS


@gluon.jit
def spin(F):
    L: gl.constexpr = gl.BlockedLayout([1], [32], [1], [0])
    o = gl.arange(0, 1, L)
    v = gl.load(F + o, volatile=True)
    while gl.max(v, 0) == 0:
        v = gl.load(F + o, volatile=True)


f = torch.zeros(1, dtype=torch.int32, device="cuda")
spin[(1,)](f, num_warps=1)
FS._tsw7_watchdog_arm()
print("armed; waiting", flush=True)
time.sleep(20)
print("watchdog did not fire", flush=True)
