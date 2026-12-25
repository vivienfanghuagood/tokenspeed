# W7900D (gfx1100) single-user decode setup

Scripts and patches used for the measurements in `docs/w7900d-optimization-report.md`.

## Environment

- GPU: AMD Radeon PRO W7900D (gfx1100, 48 GB). One card, TP1.
- ROCm 7.2.1, Python 3.12, torch 2.14.1+rocm7.2.
- Runtime wheels from the 2026-12-21 nightly (tokenspeed 0.1.1.post20261221, tokenspeed_kernel 0.1.5.post20261221,
  tokenspeed_kernel_amd 0.1.4.post20261221, tokenspeed_triton 3.9.10.post20261216). This branch starts from upstream
  commit 65ce34fba, the source of that nightly.
- Target: `amd/Qwen4-35B-A3B-Quark-MXFP4`. Draft: the DFlash2 drafter for Qwen4-35B-A3B used by Strata
  (5 layers, block_size 8, selector_rank 256, selector_top_k 16).

## Run from a checkout of this branch

1. Install the nightly wheels listed above into a venv, then put this checkout in front of them:
   `export PYTHONPATH=<checkout>/python:<checkout>/tokenspeed-kernel/python:<checkout>/tokenspeed-kernel-amd/python`
   (only Python files change in this branch, so no rebuild of the compiled wheels is needed).
2. Patch the Triton AMD backends once (both `tokenspeed_triton` and the stock `triton` in the venv):
   ```
   SP=$(python -c 'import site; print(site.getsitepackages()[0])')
   for t in tokenspeed_triton triton; do
     python patches/selfinv_patch.py $SP/$t/backends/amd/compiler.py $SP/$t/backends/amd/compiler.py.pre-selfinv
     python patches/dlc_patch.py $SP/$t/backends/amd/compiler.py
     python patches/codewarm_patch.py $SP/$t/backends/amd/compiler.py
   done
   ```
   `patches/tokenspeed_triton-compiler.reference.diff` is the resulting diff for `tokenspeed_triton`.
3. Build the AQL dispatch patch: `aqlpatch/build.sh` (loaded through `ROCP_TOOL_LIBRARIES` by `flags_best.env`).
4. Serve: `W7900D_TOOLS=$PWD TRITON_CACHE_DIR=<fresh dir> ./serve.sh <model dir> <draft dir>`.
5. Measure:
   - Decode tok/s: `STRATA_BENCHMARKS=<strata>/src/benchmarks python bench/client_sweep.py http://127.0.0.1:18300 qwen4 english 4096,16384 <out> --reps 2 --no-effort`.
   - Accuracy: `python bench/gsm_fast.py 18300 <out.jsonl> 300 <gsm8k_test.jsonl>`.
   - Step time: the server log prints `TSW7_STEP ... replay_gpu <ms>` every 100 steps.

Every `TSW7_*` switch is off by default. `flags_best.env` turns on the measured best set.
