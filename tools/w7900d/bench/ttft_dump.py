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


"""Per-request TTFT, prefill and decode of the client_sweep outputs under an ab-run directory, as TSV.
usage: ttft_dump.py AB_DIR"""

import glob
import json
import re
import sys

print("run\tarm\tprompt\tseed\tttft_s\tprefill_tok_s\tdecode_tok_s")
for f in sorted(glob.glob(sys.argv[1] + "/*.sweep/n*-r*.json")):
    row = json.load(open(f))["row"]
    m = re.search(r"([a-z0-9]+-([a-z])\d+-g\d)\.sweep/n(\d+)-r(\d+)", f)
    print(
        "\t".join(
            [
                m.group(1),
                m.group(2),
                m.group(3),
                m.group(4),
                "%.4f" % row["ttft"],
                "%.1f" % row["prefill"],
                "%.2f" % row["decode"],
            ]
        )
    )
