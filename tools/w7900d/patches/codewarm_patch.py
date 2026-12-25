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

import shutil

# TSW7_CODEWARM=1: in make_hsaco (after the selfinv prologue), prefetch the kernel's own .text into GL1/L2 with
# one s_load_b32 per 128 B line, issued before the selfinv s_waitcnt lgkmcnt(0) (so it overlaps the kernarg fetch).
import sys

for p in sys.argv[1:]:
    s = open(p).read()
    if "TSW7_CODEWARM" in s:
        print("already", p)
        continue
    shutil.copy(p, p + ".pre-codewarm")
    a = "        target_features = []\n        if knobs.compilation.enable_asan:"
    assert s.count(a) == 1, p
    # tokenspeed_triton imports assemble_amdgcn directly; the stock triton backend calls amd.assemble_amdgcn
    assemble = (
        "amd.assemble_amdgcn" if "amd.assemble_amdgcn(" in s else "assemble_amdgcn"
    )
    s = s.replace(
        a,
        a.split("\n")[0] + """
        if os.environ.get('TSW7_CODEWARM') == '1' and 's_dcache_inv\\n\\ts_waitcnt lgkmcnt(0)\\n' in src:  # tsw7: warm own code
            import struct as _st
            _h0 = ASSEMBLE(src, options.arch, '')
            _shoff, = _st.unpack_from('<Q', _h0, 0x28); _shes, _shn, _shstr = _st.unpack_from('<HHH', _h0, 0x3A)
            _sec = [_st.unpack_from('<IIQQQQIIQQ', _h0, _shoff + i * _shes) for i in range(_shn)]
            _strtab = _h0[_sec[_shstr][4]:_sec[_shstr][4] + _sec[_shstr][5]]
            _tsz = 0
            for _sh in _sec:
                _nm = _strtab[_sh[0]:_strtab.index(b'\\0', _sh[0])]
                if _nm == b'.text':
                    _tsz = _sh[5]
            _min = int(os.environ.get('TSW7_CODEWARM_MIN', '1024'))
            if _tsz >= _min:
                _nl = min((_tsz + 127) // 128 + 1, 1024)
                _pro = '\\ts_getpc_b64 s[100:101]\\n' + ''.join(f'\\ts_load_b32 s{102 + (i & 3)}, s[100:101], 0x{i * 128:x}\\n' for i in range(_nl))
                src = src.replace('s_dcache_inv\\n\\ts_waitcnt lgkmcnt(0)\\n', 's_dcache_inv\\n' + _pro + '\\ts_waitcnt lgkmcnt(0)\\n', 1)
                if not globals().get('_tsw7_cw_logged'):
                    globals()['_tsw7_cw_logged'] = True
                    import sys as _sys; print(f'tsw7 codewarm: {metadata["name"]} text {_tsz} B -> {_nl} loads (pid {os.getpid()})', file=_sys.stderr)
""" + "\n".join(a.split("\n")[1:]),
    )
    s = s.replace("_h0 = ASSEMBLE(", f"_h0 = {assemble}(")
    open(p, "w").write(s)
    print("patched", p)
