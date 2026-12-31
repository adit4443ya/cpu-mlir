# Phone test: fusion cost model

A = `rmsnorm-fix` (8cc5d2a, PR #27), B = `fusion-cost-model` = the same + the cost rule.

PR #27 never recomputes a producer in a broadcast read. This compares the cost of recomputing with the cost
of a temporary, and counts that both the inputs and the temporary are read again for every copy:
`(copies - 1) x (op + read inputs - read temporary) < write + read temporary`.

First phone run (768x3072 weight, fp16, sve, ms per run), with a rule that did not count those reads:

| rows | main | A | B, old rule |
|---|---|---|---|
| 1 | 1.84 | 2.62 | 1.83 |
| 4 | 6.80 | 8.64 | 6.84 |
| 5 | 8.50 | 10.69 | 10.71 |
| 7 | 11.92 | 14.84 | 14.95 |

The f32 copy of the weight has twice the bytes and is read down a column for every row, so it never pays off.
Now the cast is recomputed for any number of rows. **Expect B to be about as fast as main at 5, 7 and 128 rows.**
In GPT-2 the 8 weight casts are fused and nothing else changes.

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
