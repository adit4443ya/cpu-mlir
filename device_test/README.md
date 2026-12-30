# Phone test: fp16 matmuls on SME

A = `rmsnorm-fix` (8cc5d2a, PR #27), B = `sme-fp16` = the same + 1 commit. It needs the fusion pass of PR #27.

fp16 matmuls now use the widening `fmopa` (two k steps per instruction), and all 13 matmuls of a 2 layer
GPT-2 run on SME (0 before). Only `sme` changes.

| case (qemu, SVL 512, fp16) | instructions A | B |
|---|---|---|
| GPT-2 layer, 7 tokens, 256x256 | 2,129,971 | 339,862 |
| attention, 12 heads, 7 tokens | 744,096 | 631,444 |
| attention, 12 heads, 64 tokens | 33,469,800 | 2,977,106 |
| Linear 128x256x256 | 2,479,275 | 2,202,141 |

These are counts, not time.

Run everything from the folder that holds both checkouts and the env scripts.

## 1. Build both
```bash
git clone git@github.com:adit4443ya/cpu-mlir.git sme-fp16 && cd sme-fp16 && git switch sme-fp16 && git submodule update --init --recursive && cd ..
git clone git@github.com:adit4443ya/cpu-mlir.git pr27 && cd pr27 && git switch rmsnorm-fix && git submodule update --init --recursive && cd ..
```
Build each with the pip build from the README, and keep one env script per checkout that activates
its venv and exports its paths (`env-A.sh` for rmsnorm-fix (PR #27), `env-B.sh` for sme-fp16).

## 2. Phone setup
Put this in both env scripts (the phone needs `sme` in its CPU features):
```bash
export RUN_ON_SIM=0 DEV_HOST=<ssh host> ADB_PATH=<adb on it> DEV_ID=<serial> \
       TRITON_ARM64_STAGING_DIR=<dir seen at the same path on DEV_HOST>
```
Keep the phone idle. A and B run back to back for every case.

## 3. Correctness
```bash
source env-B.sh
(cd $ARM64_BACKEND_PATH/python/examples && python -m pytest -q --target sme test_matmul_fp16.py triton_shared_examples/test_matmul.py)
(cd $ARM64_BACKEND_PATH/python/torch-mlir && python -m pytest -q --target sme test_matmul_fp16_torch.py test_batch_matmul_torch.py)
```
All must pass. The results are compared exactly.

## 4. Timing
```bash
export DT=$PWD/sme-fp16/device_test
bash $DT/run_ab.sh env-A.sh env-B.sh $DT/cases.txt ab_fp16
```
It prints `matched: True` and the time of 50 runs for A and B, and writes `ab_fp16.txt`.

A Triton fp16 case may fail to compile on A (`failed to legalize arith.extf`), that is one of the bugs
fixed here. B must run it.

## 5. Send back
`ab_fp16.txt`, the pytest counts. If a case says FAILED, also its `run.log`.
