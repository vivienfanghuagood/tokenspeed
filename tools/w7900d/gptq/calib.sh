#!/bin/bash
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
# TSW7_WORK=... DRAFT=... calib.sh OUTDIR -- (under scripts/gpurun.sh) serve src-w59 with the w57 flags + TSW7_CALIB_DIR, prefill the calibration
# texts (max_tokens 1, prefix cache flushed per text), then dump the accumulated X^T X to OUTDIR/H.pt.
set -u
W=${TSW7_WORK:?work dir with scripts/, venv/ and the calibration json}; O=$1; IDX=$GR_IDX; PORT=$((18380 + IDX)); export PORT; mkdir -p $O; rm -f $O/dump $O/dumped
F57="TSW7_MOE_PF=1 TSW7_QSA_PF=1 TSW7_GDN_PF=1 TSW7_TOPK_TRITON_MAXT=0 TSW7_LMHEAD_PREFILL_BF16=0"
FL_M="$(. $W/scripts/flags_best.sh; echo $FL) $F57"
export TSW7_CALIB_DIR=$O TSW7_CALIB_RE="${CALIB_RE:-(out_proj|o_proj|down_proj)}"
DF_M="--speculative-algorithm DFLASH --speculative-draft-model-path ${DRAFT:?DFlash2 drafter dir} --speculative-num-draft-tokens 8 --sampling-backend triton --gpu-memory-utilization 0.78"
( eval "export $FL_M"; export TREE=src-w59 EXTRA_ARGS="$DF_M"; exec setsid bash $W/scripts/serve_q4.sh calib ) > /dev/null 2>&1 &
SPID=$!; ok=0
for i in $(seq 80); do
  sleep 10; kill -0 $SPID 2>/dev/null || break
  curl -s -m 120 http://127.0.0.1:$PORT/v1/completions -H 'Content-Type: application/json' -d '{"model":"qwen4","prompt":"Hi","max_tokens":2,"temperature":0}' | grep -q '"text"' && { ok=1; break; }
done
if [ $ok = 1 ]; then
  $W/venv/bin/python - $W/gptq/calib_wikitext2_96.json $PORT $O <<'PY'
import json, os, sys, time, urllib.request
texts = json.load(open(sys.argv[1]))["texts"]; url = f"http://127.0.0.1:{sys.argv[2]}"; out = sys.argv[3]
def post(p, b):
    r = urllib.request.Request(url + p, data=json.dumps(b).encode() if b is not None else b"", method="POST", headers={"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(r, timeout=600).read() or b"{}")
tok = 0
for i, t in enumerate(texts):
    try: post("/flush_cache", None)
    except Exception: pass
    j = post("/v1/completions", {"model": "qwen4", "prompt": t, "max_tokens": 1, "temperature": 0, "cache_prompt": False})
    tok += j.get("usage", {}).get("prompt_tokens", 0)
print("calibration prompt tokens", tok, flush=True)
open(out + "/dump", "w").close()
for i in range(20):
    post("/flush_cache", None); post("/v1/completions", {"model": "qwen4", "prompt": texts[i], "max_tokens": 1, "temperature": 0, "cache_prompt": False})
    if os.path.exists(out + "/dumped"): print("dumped", open(out + "/dumped").read()[:300]); break
    time.sleep(1)
PY
else
  echo "server failed"
fi
cp $W/runs/calib/server.log $O/server.log 2>/dev/null
kill -- -$SPID 2>/dev/null
for i in $(seq 60); do kill -0 $SPID 2>/dev/null || break; sleep 2; done
