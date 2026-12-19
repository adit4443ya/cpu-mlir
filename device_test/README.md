# Device test: Linear and RMSNorm branches (2026-12-19)

Run everything from the folder that holds the `main` and `branch` checkouts, with `DT` set as in
step 1.

Two branches on the fork (`aditya` = github.com:adit4443ya/cpu-mlir), both on origin/main b7e5723
with PR #20 cherry-picked:

| branch | commits on top of main | fixes |
|---|---|---|
| `linear-pr20-device` | PR #20 + "Vectorize the SVE mmt4d" | SVE matmul (Linear, and Triton SVE matmuls) |
| `rmsnorm-pr20-device` | PR #20 + "Do not fuse computing producers into broadcast reads" | RMSNorm |

PR #20 alone already helps RMSNorm (fadda -> faddv); it does nothing for Linear.

## What changed and what to expect (qemu instruction counts, SVE VL128 / SME SVL512)

**Linear** (`linear-pr20-device`): the SVE mmt4d was never vectorized, so LLVM got scalar loops
that loaded and stored C on every k step. Now the k loop is tiled to 1 for SVE too, and the
1x1x1x8x[8]x1 block is vectorized: 16 accumulators stay in Z registers, 16 `fmla` per k step,
C stored once after the k loop.

| shape | target | main | branch |
|---|---|---|---|
| 128x768x768 | sve | 280,138,984 | 57,136,310 (-80%) |
| 1x768x768 (decode) | sve | ~80M | 24,283,027 (-70%) |
| 128x768x768 | sme | 8,695,117 | 8,695,117 (unchanged, SME path untouched) |

**RMSNorm** (`rmsnorm-pr20-device`), 128x768:

| build | instructions |
|---|---|
| main | 775,234 |
| main + PR #20 | 677,059 |
| branch (PR #20 + fusion fix) | 578,977 (-25%) |

These are instruction counts, not time; `fadda` and C load/store chains cost more on real cores
than one instruction each, so the device gain may be larger.

Both branches pass: backend lit, Triton examples (sme 195, sve 195), torch tests (sme 20, sve 20).

## 1. Build two checkouts

One checkout on origin/main for the baseline and one on the branch under test (Linear first, then
RMSNorm). The scripts used below live in this folder (`device_test/`); `run_one.py` works with
either build, it only needs the env of that build sourced.
```bash
git clone git@github.com:qualcomm/cpu-mlir.git main && (cd main && git submodule update --init)
git clone git@github.com:qualcomm/cpu-mlir.git branch && cd branch && \
  git remote add aditya git@github.com:adit4443ya/cpu-mlir.git && git fetch aditya && \
  git switch -c linear-pr20-device aditya/linear-pr20-device && git submodule update --init && cd ..
# build each with the usual pip build from the README, then make one env script per checkout
# (e.g. env-main.sh / env-branch.sh) that exports that build's paths and activates its venv
export DT=$PWD/branch/device_test        # these scripts, used from both builds
```

## 2. Sanity check on qemu (optional)
```bash
source env-branch.sh; export QEMU_CPU=max,sme_fa64=off
mkdir -p runs/q && cd runs/q
TRITON_ARM64_SAVE_TEMPS=1 python $DT/run_one.py linear 128 768 768 sve    # matched: True
python $DT/qprof.py Linear.exe "max,sme_fa64=off,sve-default-vector-length=16"   # ~57M
TRITON_ARM64_SAVE_TEMPS=1 python $DT/run_one.py rmsnorm 128 768 sve       # on rmsnorm branch
python $DT/qprof.py RMSNorm.exe                                           # ~579K
```

## 3. Phone setup (once per shell)
```bash
export RUN_ON_SIM=0 DEV_HOST=<ssh host> ADB_PATH=<adb on it> DEV_ID=<serial> \
       TRITON_ARM64_STAGING_DIR=<dir seen at the same path on DEV_HOST>
ssh $DEV_HOST $ADB_PATH -s $DEV_ID shell cat /proc/cpuinfo | grep -m1 Features   # needs sve2; sme for the sme runs
```
Phone idle, main and branch timed back to back in the same session.

## 4. Test shapes

Shapes come from real models plus edge cases. Checked on qemu on their branch (sve and sme, all
`matched: True`, 2026-12-19): the quick groups, all edge rows, the no-bias case, `1 3072 768`,
and RMSNorm `1 4096`, `33 896`, `2 5120`, `64 2048`. The rest (large real-model shapes) were not
run on qemu, since they take too long there.

**Linear `M K N`** (M = tokens, K = in features, N = out features):

| group | shapes | why |
|---|---|---|
| quick | `128 768 768`, `1 768 768`, `32 4096 4096` | the original three |
| GPT-2 small (d=768) | `1 768 2304`, `1 768 3072`, `1 3072 768`, `128 768 2304`, `128 768 3072`, `128 3072 768` | qkv, mlp up, mlp down; decode and prefill |
| GPT-2 lm_head | `1 768 50257` | big N, not a multiple of 32 |
| Qwen2.5-0.5B (d=896) | `1 896 4864`, `1 4864 896`, `64 896 4864` | d not a multiple of 32*vscale at 256+ bits |
| Llama-7B (d=4096) | `1 4096 4096`, `1 4096 11008`, `1 11008 4096`, `8 4096 11008` | the large decode GEMVs |
| batch sweep | `1 / 8 / 32 / 128 / 512` x `768 768` | where padding M to 32 stops hurting |
| edge | `17 769 33`, `100 700 300`, `7 128 50`, `3 64 1`, `8 768 2304` | M, K, N not multiples of the tiles, N = 1 |
| no bias | `33 256 96` with `bias 0` | the path without the bias add |

**RMSNorm `rows hidden`:**

| group | shapes | why |
|---|---|---|
| quick | `128 768`, `1 4096`, `32 4096` | the original three |
| model widths | `1 768`, `1 896`, `1 2048`, `1 5120`, `64 2048`, `33 896`, `2 5120` | GPT-2, Qwen, Llama sizes, decode and small batch |
| prefill | `512 768`, `512 4096` | many rows, per-row scale matters most |
| edge | `7 1000`, `3 4095`, `1 3` | hidden not a multiple of the vector, so PR #20's tail loop runs |

## 5. Run them on the phone

Put this helper in your shell. It runs one case on main and then on the branch, back to back, and
keeps the logs in `runs/dev/<op>/<main|branch>/<args>/`. The arguments are exactly
`run_one.py`'s: `linear M K N ext [bias]` or `rmsnorm rows hidden ext`.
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
**Linear** (`branch` on `linear-pr20-device`):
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
```

**RMSNorm** (first `cd branch && git switch -c rmsnorm-pr20-device aditya/rmsnorm-pr20-device && cd ..`, rebuild):
```bash
RMS="128_768 1_4096 32_4096
     1_768 1_896 1_2048 1_5120 64_2048 33_896 2_5120
     512_768 512_4096
     7_1000 3_4095 1_3"
for ext in sve sme; do
  for s in $RMS; do dev_run rmsnorm ${s//_/ } $ext; done
done
```

Collect the timings:
```bash
for f in runs/dev/*/*/*/benchmark.log; do echo "== $f"; cat $f; done
grep -L "matched: True" runs/dev/*/*/*/run.log          # must print nothing
```
If the whole list is too long for one session, run the quick group first and the rest after.

## 6. Correctness on the phone (each branch)
PR #20 reorders the float additions of a sum, so results are not bit-identical to main (qemu
runs pass at 1e-4). Run the torch suite on the device for each branch:
```bash
source env-branch.sh; cd $ARM64_BACKEND_PATH/python/torch-mlir
python -m pytest -q . --target sve
python -m pytest -q . --target sme
```
For the Linear branch also run the Triton matmul examples, since every SVE matmul now takes the
new path:
```bash
cd $ARM64_BACKEND_PATH/python/examples
python -m pytest -q --target sve triton_shared_examples/test_matmul.py triton_shared_examples/test_mm.py \
  triton_shared_examples/bare_matmul.py test_flash_attention.py
```

## What to report back
- median per shape: main vs branch, sve and sme
- `matched: True` everywhere, and the pytest pass counts
