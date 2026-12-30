# Phone test: fusion cost model

A = `rmsnorm-fix` (8cc5d2a, PR #27), B = `fusion-cost-model` = the same + 1 commit.

PR #27 never recomputes a producer in a broadcast read. This compares the cost of recomputing with the cost
of a temporary: fuse if `(copies - 1) x op cost < temporary`. The costs come from our phone measurements.

It matters when a model runs few tokens at a time: the f32 copy of the fp16 weights is not written any more
(2 layer GPT-2, 1 token: 78 MB of temporaries instead of 106 MB).

| GPT-2 layer 128x256, fp16 (qemu) | instructions A | B |
|---|---|---|
| 1 token | 212,131 | 132,807 |
| 2 tokens | 365,361 | 298,389 |
| 4 and 7 tokens | same | same |

GPT-2 with 7 tokens compiles to the same code as A, so expect no change there.

Run everything from the folder that holds both checkouts and the env scripts.

## 1. Build both
```bash
git clone git@github.com:adit4443ya/cpu-mlir.git fusion-cost-model && cd fusion-cost-model && git switch fusion-cost-model && git submodule update --init --recursive && cd ..
git clone git@github.com:adit4443ya/cpu-mlir.git pr27 && cd pr27 && git switch rmsnorm-fix && git submodule update --init --recursive && cd ..
```
Build each with the pip build from the README, and keep one env script per checkout that activates
its venv and exports its paths (`env-A.sh` for rmsnorm-fix (PR #27), `env-B.sh` for fusion-cost-model).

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
(cd $ARM64_BACKEND_PATH/python/examples && python -m pytest -q --target sme test_activations.py triton_shared_examples/test_softmax.py)
(cd $ARM64_BACKEND_PATH/python/torch-mlir && python -m pytest -q --target sme test_conv1d_fp16_torch.py test_layernorm_torch.py)
```
All must pass. The results are compared exactly.

## 4. Timing
```bash
export DT=$PWD/fusion-cost-model/device_test
bash $DT/run_ab.sh env-A.sh env-B.sh $DT/cases.txt ab_fusion
```
It prints `matched: True` and the time of 50 runs for A and B, and writes `ab_fusion.txt`.

## 5. Send back
`ab_fusion.txt`, the pytest counts. If a case says FAILED, also its `run.log`.
