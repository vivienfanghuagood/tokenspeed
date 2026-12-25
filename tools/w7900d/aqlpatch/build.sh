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

# Build the AQL dispatch patch (rocprofiler-sdk tool). Usage: ./build.sh [ROCM_PATH]
set -eu
ROCM=${1:-${ROCM_PATH:-/opt/rocm}}
cd "$(dirname "$0")"
# hsa_api_trace.h includes "inc/hsa_ext_image.h"; ROCm installs that header as include/hsa/hsa_ext_image.h, so point an
# `inc` directory at include/hsa. The library is plain host code loaded by rocprofiler-sdk; no device code.
shim=$(mktemp -d)
trap 'rm -rf "$shim"' EXIT
ln -s "$ROCM/include/hsa" "$shim/inc"
g++ -O2 -shared -fPIC -std=c++17 -D__HIP_PLATFORM_AMD__ -I"$ROCM/include" -I"$shim" aqlpatch.cpp -o libaqlpatch.so
echo "built $(pwd)/libaqlpatch.so"
