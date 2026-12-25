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
import sys

F = sys.argv[1]
s = open(F).read()
if "TSW7_SELFINV" in s:
    print("already")
    sys.exit()
shutil.copy(F, sys.argv[2])
old = "    def make_hsaco(src, metadata, options):\n"
new = old + (
    "        if os.environ.get('TSW7_SELFINV') == '1':  # tsw7: acquire caches in-kernel so the AQL acquire can be dropped\n"
    "            _n = metadata['name']\n"
    "            src, _c = re.subn(r'(?m)^(' + re.escape(_n) + r':[^\\n]*\\n)',\n"
    "                              r'\\1\\tbuffer_gl0_inv\\n\\tbuffer_gl1_inv\\n\\ts_dcache_inv\\n\\ts_waitcnt lgkmcnt(0)\\n', src, count=1)\n"
    "            assert _c == 1, _n\n"
)
assert s.count(old) == 1
open(F, "w").write(s.replace(old, new))
print("patched")
