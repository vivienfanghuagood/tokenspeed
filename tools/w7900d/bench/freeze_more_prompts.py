#!/usr/bin/env python3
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


"""Freeze more exact-length benchmark prompts (seeds) with the served model's own tokenizer and chat template.

usage: freeze_more_prompts.py STRATA_BENCHMARKS_DIR MODEL_DIR LENGTHS FIRST_SEED LAST_SEED [--check]

The frozen prompt set of client_sweep (strata_benchmarks, family Qwen4, set v2, English) ships seeds 0-2 per length.
The encoder below counts tokens the way the server does (chat template, thinking off); --check verifies that it
reproduces the input_tokens of the shipped seeds before anything is written. Existing files are never overwritten.
"""

import argparse
import json
import sys

ap = argparse.ArgumentParser()
ap.add_argument("bench_dir")
ap.add_argument("model_dir")
ap.add_argument("lengths")
ap.add_argument("first", type=int)
ap.add_argument("last", type=int)
ap.add_argument("--check", action="store_true")
a = ap.parse_args()
sys.path.insert(0, a.bench_dir)
from strata_benchmarks import prompts  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

tok = AutoTokenizer.from_pretrained(a.model_dir, trust_remote_code=True)


def encode(prompt):
    return tok.apply_chat_template(
        [{"role": "user", "content": prompt}],
        add_generation_prompt=True,
        tokenize=True,
        enable_thinking=False,
    )


lengths = [int(x) for x in a.lengths.split(",")]
for n in lengths:
    for r in range(3):
        got = len(encode(prompts.load_frozen("Qwen4", "english", n, r, "v2")))
        print(f"shipped {n}-r{r}: {got} tokens")
        assert got == n, "encoder does not reproduce the shipped prompt length"
if not a.check:
    for n in lengths:
        for r in range(a.first, a.last + 1):
            p = prompts.freeze("Qwen4", "english", n, r, encode, pset="v2")
            d = json.loads(p.read_text())
            print(
                f"{p.name}: {d['input_tokens']} tokens, text sha256 {d['text_sha256'][:16]}"
            )
