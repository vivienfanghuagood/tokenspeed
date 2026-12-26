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


"""Per-arm multi-prompt acceptance table from runs/multi_prompt/*.tsv (written by collect_mp.py).

usage: mp_table.py MULTI_PROMPT_DIR
"""

import csv
import statistics as st
import sys
from pathlib import Path

ARMS = {
    "mprompt": {"a": "round-2 final", "b": "+ round-4 batch incl. RMSG_BR"},
    "mpflag": {
        "a": "round-2 final",
        "d": "+ DCONV_FUSE + GLUE2",
        "e": "+ SEL3_SLOTS",
        "n": "+ QSA BN16/NW2",
        "r": "+ RMSG_BR",
        "s": "+ QSA_AS=64:4",
        "t": "+ TAP_HC3",
    },
    "mpfinal": {"a": "round-2 final", "b": "+ round-4 set with QSA_AS=64:4"},
    "mpasii": {
        "a": "round-4 set with QSA_AS=64:4",
        "b": "same with QSA_AS2=192 instead",
    },
}
print(
    "| experiment | arm | configuration | servers | tokens/step (each server) | tokens/step mean | decode tok/s mean |"
)
print("|---|---|---|---|---|---|---|")
for f in sorted(Path(sys.argv[1]).glob("*.tsv")):
    rows = list(csv.DictReader(f.open(), delimiter="\t"))
    for arm in sorted({r["arm"] for r in rows}):
        rs = [r for r in rows if r["arm"] == arm]
        tp = [float(r["tok_per_chunk"]) for r in rs]
        dec = [float(r["decode_tok_s"]) for r in rs]
        name = ARMS.get(f.stem, {}).get(arm, arm)
        print(
            f"| {f.stem} | {arm} | {name} | {len(rs)} | {', '.join(f'{x:.3f}' for x in tp)} |"
            f" {st.mean(tp):.3f} | {st.mean(dec):.1f} |"
        )
