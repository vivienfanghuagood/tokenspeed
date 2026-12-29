#!/usr/bin/env bash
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
# Regenerate the derived tables of docs/w7900d-data from its raw files.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
data=${1:-$here/../../../docs/w7900d-data}
python3 "$here/summarize.py" "$data/runs" --pool \
  "final_config=final2:a,final2:b,final2:c,conv_fuse:on,hc3_gs2:off,dconf_sweep4_partial:0.25" \
  "start_of_day(W4V off)=w4v:off" "round2_final=final_round2:f" "round4_as=rfive:b,finalfour:f" "round4_final=asii:b,finalfive:f" >"$data/summary.md"
python3 "$here/profile_table.py" "$data/kernel_profile_before.txt" "$data/kernel_profile_after.txt" \
  >"$data/kernel_breakdown.md"
python3 "$here/bridge.py" "$data/runs" >"$data/levers.md"
python3 "$here/mp_table.py" "$data/runs/multi_prompt" >"$data/multi_prompt.md"
python3 "$here/answers_table.py" "$data/runs/answers/wide.tsv" u u="this branch, every TSW7 switch off" \
  r="round-2 final set" f="round-4 final set" t="round-4 final set, TOPK_TRITON off" >"$data/answers_wide.md"
python3 "$here/answers_table.py" "$data/runs/answers/wide30.tsv" u u="this branch, every TSW7 switch off" \
  f="round-4 final set" >"$data/answers_wide30.md"
python3 "$here/answers_table.py" "$data/runs/answers/wide30b.tsv" u u="this branch, every TSW7 switch off" \
  f="round-4 final set before W4V_SWIGLU and GDN_CHAIN" g="round-4 final set" >"$data/answers_wide30b.md"
python3 "$here/answers_table.py" "$data/runs/answers/hard30.tsv" u u="this branch, every TSW7 switch off" \
  f="round-4 final set before W4V_SWIGLU and GDN_CHAIN" g="round-4 final set, WGP-mode hc3" \
  h="round-4 final set, CU-mode hc3 (hardened)" r="hardened build + HC3_ROUTE" \
  n="hardened build + HC3_ROUTE + DRAFT_NORM_GEMV" \
  k="+ w4v single-pass epilogue + hc3 V=1061 (withdrawn)" \
  x="pre-V=1061 hc3 + TRANS-use wait + w4v and GDN conv epilogues (all gates)" \
  y="hc3 V=1061 + TRANS-use wait + w4v and GDN conv epilogues (all gates)" >"$data/answers_hard30.md"
python3 "$here/answers_table.py" "$data/runs/answers/upstream_base.tsv" u u="upstream code with only the gfx1100 platform fix" >"$data/answers_upstream_base.md"
python3 "$here/answers_table.py" "$data/runs/answers/final.tsv" n n="final candidate" >"$data/answers_final.md"
python3 "$here/engines.py" "$data/other_engines_same_card.tsv" >"$data/other_engines.md"
python3 "$here/tech_tables.py" "$data" >/dev/null
python3 "$here/collect_competitors_divset.py" "$data/competitors/divset_headline_src.tsv" \
  "$data/competitors/divset_arms.tsv" >"$data/competitors/divset.tsv"
python3 "$here/final_tables.py" "$data"
python3 "$here/figures.py" "$data" >/dev/null
python3 "$here/fig_v4.py" "$data" >/dev/null
