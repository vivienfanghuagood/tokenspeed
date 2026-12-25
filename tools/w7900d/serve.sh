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

# serve.sh MODEL_DIR DRAFT_DIR [extra tokenspeed serve args] -- one-GPU single-user server with the W7900D flag set.
# Env: PORT (18300), TRITON_CACHE_DIR (a per-flag-set dir is recommended: the patches change the generated code),
#      FLAGS (default: tools/w7900d/flags_best.env). Run with core dumps off on shared hosts.
set -eu
MODEL=$1; DRAFT=$2; shift 2
export W7900D_TOOLS=${W7900D_TOOLS:-$(cd "$(dirname "$0")" && pwd)}
source "${FLAGS:-$W7900D_TOOLS/flags_best.env}"
ulimit -c 0; export HSA_DISABLE_COREDUMP_ON_EXCEPTION=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
exec tokenspeed serve "$MODEL" --host 127.0.0.1 --port "${PORT:-18300}" \
  --tensor-parallel-size 1 --quantization mxfp4 --attention-backend triton --disable-prefill-graph --max-model-len 32768 \
  --max-num-seqs 4 --mamba-ssm-dtype bfloat16 --disable-kvstore --served-model-name qwen4 --trust-remote-code \
  --hf-overrides '{"ple_offload_embedding":true}' \
  --speculative-algorithm DFLASH --speculative-draft-model-path "$DRAFT" --speculative-num-draft-tokens 8 \
  --sampling-backend triton --gpu-memory-utilization 0.88 "$@"
