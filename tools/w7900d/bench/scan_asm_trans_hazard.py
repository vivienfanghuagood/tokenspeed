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

"""Gate check (no GPU): gfx11 VALU TRANS-use hazard from inline asm.

On gfx1100 a VALU that reads the result of a TRANS op (v_exp/v_rcp/v_rsq/v_log/v_sqrt) within about 5 VALUs needs an
``s_waitcnt_depctr va_vdst(0)`` first. LLVM inserts it for the TRANS ops it emits, not for TRANS ops inside inline asm.
This scans every compiled ``.amdgcn`` file under the given Triton cache directories and counts inline-asm TRANS ops
whose result is read that soon with no wait in between. Exit status 1 if any is found.

usage: scan_asm_trans_hazard.py CACHE_DIR [CACHE_DIR ...]
"""

import os
import re
import sys

TRANS = re.compile(r"(v_(exp|rcp|rsq|log|sqrt)_f32)(_e32|_e64)?\s+(v\d+)")


def scan(path):
    """(asm TRANS ops, unmitigated uses within 5 VALUs) of one .amdgcn file."""
    ins = []
    for line in open(path):
        st = line.strip()
        s = st if st.startswith(";;#ASM") else st.split(";")[0].strip()
        if s and not s.startswith(".") and not s.endswith(":"):
            ins.append(s)
    total = unsafe = 0
    for j, s in enumerate(ins):
        m = TRANS.match(s)
        if not m:
            continue
        in_asm = False
        for k in range(j - 1, max(j - 4, -1), -1):
            if ins[k].startswith(";;#ASMSTART"):
                in_asm = True
                break
            if ins[k].startswith(";;#ASMEND"):
                break
        if not in_asm:
            continue
        total += 1
        dst, valu = m.group(4), 0
        for s2 in ins[j + 1 : j + 60]:
            if "depctr_va_vdst" in s2 or "s_waitcnt_depctr 0x0fff" in s2:
                break
            if s2.startswith(";;#") or not s2.startswith("v_"):
                continue
            if any(dst in re.split(r"[ ,]+", p.strip())[2:] for p in s2.split("::")):
                if valu <= 5:
                    unsafe += 1
                break
            valu += 1
    return total, unsafe


def main(dirs):
    files = [
        os.path.join(r, f)
        for d in dirs
        for r, _, fs in os.walk(d)
        for f in fs
        if f.endswith(".amdgcn")
    ]
    bad = 0
    for p in sorted(files):
        t, u = scan(p)
        if t:
            print(
                f"{os.path.basename(p)} {os.path.basename(os.path.dirname(p))[:12]} asm-TRANS {t} unmitigated {u}"
            )
        bad += u
    print(
        f"TRANS_HAZARD files {len(files)} unmitigated {bad} -> {'FAIL' if bad else 'ok'}"
    )
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
