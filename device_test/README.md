# Device test: Linear and RMSNorm branches (2026-12-21)

Two branches on the fork (`aditya` = github.com:adit4443ya/cpu-mlir), both on origin/main b7e5723,
**without** PR #20 (the user tests our fixes alone; #20 can be stacked later):

| branch | commits on top of main | fixes |
|---|---|---|
| `linear-fix` | "Vectorize the SVE mmt4d", "Unroll n-D vector transfers before lowering them to SCF", "Fold arith.extf into the outer product contraction for SVE" | SVE matmul (torch Linear and every Triton SVE matmul), incl. fp16 and large N |
| `rmsnorm-fix` | "Do not fuse computing producers into broadcast reads", "Do not coalesce loop nests with a runtime inner trip count" | RMSNorm (and any 2-D elementwise op on SVE) |

The older `linear-pr20-device` / `rmsnorm-pr20-device` branches are superseded: the Linear one
crashes on `1 768 50257` (SIGSEGV) and fails to compile fp16; the RMSNorm one had no device gain
because the real bottleneck (a `udiv` per vector) was still there.

## What changed and what to expect

**Linear** (`linear-fix`). qemu instruction counts, SVE VL128:

| shape | main | branch |
|---|---|---|
| 128x768x768 f32 | 280,138,984 | 57,027,243 (-80%) |
| 1x768x768 f32 | ~80M | 24,255,373 (-70%) |
| 1x768x50257 f32 (lm_head) | - | 2,160,193,448, matched (crashed before the 2nd commit) |
| 1x768x50257 f16 | - | 2,227,784,145, matched (did not compile before the 3rd commit) |
| 128x768x768, sme | 8,695,117 | 8,695,117 (SME path untouched) |

The inner loop keeps 16 accumulators in Z registers and does 16 `fmla` per k step. M=1 is still
padded to 32 rows, so decode shapes do 32x the needed work (open item).

**RMSNorm** (`rmsnorm-fix`), 128x768, SVE VL128:

| build | qemu instructions | normalize loop, llvm-mca neoverse-v2 |
|---|---|---|
| main | 775,234 | 22 cycles per vector (`udiv` bound) |
| fusion fix only (what you tested) | 677,404 | 22 cycles per vector, hence no gain |
| `rmsnorm-fix` | 531,096 | 2.6 cycles per vector |

The sum-of-squares loop still uses `fadda` (PR #20 fixes that one; not in this branch).

Both branches pass: backend lit (new tests fail on main), Triton examples (sme 195, sve 195),
torch tests (sme 20, sve 20). GPT-2 (fp16, 2 layers) matches on sve and sme.

Known and not from these branches: fp16 Linear with `sme` fails to compile on main too
(`failed to legalize 'arith.extf' ... vector<[8]x[8]xf16>`), so skip f16 + sme.

## 1. Build two checkouts

One checkout on origin/main for the baseline and one on the branch under test (Linear first, then
RMSNorm). The scripts used below live in this folder (`device_test/`) and work with either build;
only the env of that build has to be sourced.
```bash
git clone git@github.com:qualcomm/cpu-mlir.git main && (cd main && git submodule update --init)
git clone git@github.com:qualcomm/cpu-mlir.git branch && cd branch && \
  git remote add aditya git@github.com:adit4443ya/cpu-mlir.git && git fetch aditya && \
  git switch -c linear-fix aditya/linear-fix && git submodule update --init && cd ..
# build each with the usual pip build from the README, then make one env script per checkout
# (env-main.sh / env-branch.sh) that exports that build's paths and activates its venv
export DT=$PWD/branch/device_test        # these scripts, used from both builds
```
Run everything below from the folder that holds `main`, `branch` and the two env scripts.

## 2. Sanity check on qemu (optional)
```bash
source env-branch.sh; export QEMU_CPU=max,sme_fa64=off
mkdir -p runs/q && cd runs/q
TRITON_ARM64_SAVE_TEMPS=1 python $DT/run_one.py linear 128 768 768 sve       # matched: True
python $DT/qprof.py Linear.exe "max,sme_fa64=off,sve-default-vector-length=16"   # ~57M
TRITON_ARM64_SAVE_TEMPS=1 python $DT/run_one.py linear 7 64 50 sve 0 f16      # fp16, seconds
TRITON_ARM64_SAVE_TEMPS=1 python $DT/run_one.py rmsnorm 128 768 sve          # on rmsnorm-fix
python $DT/qprof.py RMSNorm.exe                                          # ~531K
```

## 3. Phone setup (once per shell)
```bash
export RUN_ON_SIM=0 DEV_HOST=<ssh host> ADB_PATH=<adb on it> DEV_ID=<serial> \
       TRITON_ARM64_STAGING_DIR=<dir seen at the same path on DEV_HOST>
ssh $DEV_HOST $ADB_PATH -s $DEV_ID shell cat /proc/cpuinfo | grep -m1 Features   # needs sve2; sme for the sme runs
```
Phone idle, main and branch timed back to back in the same session.

## 4. Test shapes

Checked on qemu on their branch (all `matched: True`): the quick groups, the lm_head shape in f32
and f16, all edge rows, the no-bias case, the f16 edge cases, and RMSNorm `1 4096`, `33 896`,
`2 5120`, `64 2048` plus all its edge rows. The large real-model shapes were not run on qemu
(too slow there).

**Linear `M K N`** (M = tokens, K = in features, N = out features), f32 unless noted:

| group | shapes | why |
|---|---|---|
| quick | `128 768 768`, `1 768 768`, `32 4096 4096` | the original three |
| GPT-2 small (d=768) | `1 768 2304`, `1 768 3072`, `1 3072 768`, `128 768 2304`, `128 768 3072`, `128 3072 768` | qkv, mlp up, mlp down; decode and prefill |
| GPT-2 lm_head | `1 768 50257`, and fp16 `1 768 50257` / `7 768 50257` (no bias) | big N, not a multiple of 32; the shape that crashed |
| Qwen2.5-0.5B (d=896) | `1 896 4864`, `1 4864 896`, `64 896 4864` | d not a multiple of 32*vscale at 256+ bits |
| Llama-7B (d=4096) | `1 4096 4096`, `1 4096 11008`, `1 11008 4096`, `8 4096 11008` | the large decode GEMVs |
| batch sweep | `1 / 8 / 32 / 128 / 512` x `768 768` | where padding M to 32 stops hurting |
| edge | `17 769 33`, `100 700 300`, `7 128 50`, `3 64 1`, `8 768 2304` | M, K, N not multiples of the tiles, N = 1 |
| no bias | `33 256 96` with `bias 0` | the path without the bias add |
| fp16 (sve only) | `7 64 50`, `7 768 300`, `33 256 96`, `128 768 768` | f16 inputs, f32 accumulation |

**RMSNorm `rows hidden`:**

| group | shapes | why |
|---|---|---|
| quick | `128 768`, `1 4096`, `32 4096` | the original three |
| model widths | `1 768`, `1 896`, `1 2048`, `1 5120`, `64 2048`, `33 896`, `2 5120` | GPT-2, Qwen, Llama sizes, decode and small batch |
| prefill | `512 768`, `512 4096` | many rows: the normalize loop dominates, the biggest gain expected |
| edge | `7 1000`, `3 4095`, `1 3` | hidden not a multiple of the vector |

## 5. Run them on the phone

This helper runs one case on main and then on the branch, back to back, and keeps the logs in
`runs/dev/<op>/<main|branch>/<args>/`. The arguments are exactly `run_one.py`'s:
`linear M K N ext [bias] [f32|f16]` or `rmsnorm rows hidden ext`.
```bash
dev_run() {   # dev_run linear 128 768 768 sve   |   dev_run rmsnorm 128 768 sme
  local op=$1; shift
  local tag=$(echo "$*" | tr ' ' x)
  for t in main branch; do
    source env-$t.sh >/dev/null
    local d=runs/dev/$op/$t/$tag; mkdir -p $d
    (cd $d && TRITON_ARM64_BENCHMARK=1 TRITON_ARM64_BENCHMARK_ITERATIONS=50 TRITON_ARM64_SAVE_TEMPS=1 \
       python $DT/run_one.py $op "$@" > run.log 2>&1)
    echo "$op $t $tag: $(tail -1 $d/run.log)"
  done
}
```
**Linear** (`branch` on `linear-fix`):
```bash
LIN="128_768_768 1_768_768 32_4096_4096
     1_768_2304 1_768_3072 1_3072_768 128_768_2304 128_768_3072 128_3072_768
     1_768_50257
     1_896_4864 1_4864_896 64_896_4864
     1_4096_4096 1_4096_11008 1_11008_4096 8_4096_11008
     8_768_768 512_768_768
     17_769_33 100_700_300 7_128_50 3_64_1 8_768_2304"
for ext in sve sme; do
  for s in $LIN; do dev_run linear ${s//_/ } $ext; done
  dev_run linear 33 256 96 $ext 0          # no bias
done
for s in 7_64_50 7_768_300 33_256_96 128_768_768; do dev_run linear ${s//_/ } sve 1 f16; done
dev_run linear 1 768 50257 sve 0 f16; dev_run linear 7 768 50257 sve 0 f16     # GPT-2 lm_head
```
fp16 with sve compiles and matches on main too (main leaves the mmt4d unvectorized), so these are
a fair main vs branch comparison.

**RMSNorm** (first `cd branch && git fetch aditya && git switch -c rmsnorm-fix aditya/rmsnorm-fix && cd ..`, rebuild):
```bash
RMS="128_768 1_4096 32_4096
     1_768 1_896 1_2048 1_5120 64_2048 33_896 2_5120
     512_768 512_4096
     7_1000 3_4095 1_3"
for ext in sve sme; do
  for s in $RMS; do dev_run rmsnorm ${s//_/ } $ext; done
done
```

**GPT-2 end to end** (fp16, 2 layers; each branch vs main, sve and sme):
```bash
for t in main branch; do for ext in sve sme; do
  source env-$t.sh >/dev/null; d=runs/dev/gpt2/$t/$ext; mkdir -p $d
  (cd $d && TRITON_ARM64_BENCHMARK=1 TRITON_ARM64_BENCHMARK_ITERATIONS=10 TRITON_ARM64_SAVE_TEMPS=1 \
     python $DT/gpt2_target.py $ext \
       $ARM64_BACKEND_PATH/python/torch-mlir/gpt2lmheadmodel.py > run.log 2>&1)
  echo "gpt2 $t $ext: $(grep -E 'matched|do not match' $d/run.log)"
done; done
```

Collect the timings:
```bash
for f in runs/dev/*/*/*/benchmark.log; do echo "== $f"; cat $f; done
grep -L "matched: True\|probabilities matched" runs/dev/*/*/*/run.log     # must print nothing
```
If the whole list is too long for one session, run the quick group first and the rest after.
If something fails in a model, find the submodule with
`TRITON_ARM64_SAVE_TEMPS=1 python $DT/bisect_modules.py runs/bisect sve --layers 1` (every GPT-2
submodule alone vs torch, each with its own directory of stages), then shrink it with `run_one.py`.

## 6. Correctness on the phone (each branch)
```bash
source env-branch.sh; cd $ARM64_BACKEND_PATH/python/torch-mlir
python -m pytest -q . --target sve
python -m pytest -q . --target sme
```
For `linear-fix` also run the Triton matmul examples, since every SVE matmul now takes the new path:
```bash
cd $ARM64_BACKEND_PATH/python/examples
python -m pytest -q --target sve triton_shared_examples/test_matmul.py triton_shared_examples/test_mm.py \
  triton_shared_examples/bare_matmul.py test_flash_attention.py
```

## What to report back
- median per shape: main vs branch, sve and sme
- `matched: True` everywhere, and the pytest pass counts
