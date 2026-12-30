# Phone test: A pack through ZA

A = `main` (f724645), B = `sme-pack-za` = main + 1 commit.

On SME the A pack copied one float at a time. It now goes through one ZA tile. Only `sme` changes.

| case (qemu, SVL 512) | instructions A | B |
|---|---|---|
| Triton 128x128x128 | 1,119,144 | 858,136 |
| Linear 128x256x256 | 2,822,926 | 2,431,526 |

These are counts, not time. From the measured pack costs we expect about 1.1-1.15x for Triton 512x512x512.

Run everything from the folder that holds both checkouts and the env scripts.

## 1. Build both
```bash
git clone git@github.com:adit4443ya/cpu-mlir.git sme-pack-za && cd sme-pack-za && git switch sme-pack-za && git submodule update --init --recursive && cd ..
git clone git@github.com:qualcomm/cpu-mlir.git main && cd main && git checkout f724645 && git submodule update --init --recursive && cd ..
```
Build each with the pip build from the README, and keep one env script per checkout that activates
its venv and exports its paths (`env-A.sh` for main, `env-B.sh` for sme-pack-za).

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
(cd $ARM64_BACKEND_PATH/python/examples && python -m pytest -q --target sme test_matmul_blocks.py triton_shared_examples/test_matmul.py)
(cd $ARM64_BACKEND_PATH/python/torch-mlir && python -m pytest -q --target sme test_linear_torch.py)
```
All must pass. The results are compared exactly.

## 4. Timing
```bash
export DT=$PWD/sme-pack-za/device_test
bash $DT/run_ab.sh env-A.sh env-B.sh $DT/cases.txt ab_pack
```
It prints `matched: True` and the time of 50 runs for A and B, and writes `ab_pack.txt`.

**If B is not faster**, run the probe. It times the compiler's pack loop, which builds a new mask for every row
(`za_1_tile_rowmask`), next to the ideal one (`za_1_tile`) and today's (`scalar_streaming`):
```bash
source env-B.sh; bash $DT/build_cost_probe.sh $TRITON_ARM64_STAGING_DIR/cost_probe
ssh $DEV_HOST $ADB_PATH -s $DEV_ID push $TRITON_ARM64_STAGING_DIR/cost_probe /data/local/tmp/
ssh $DEV_HOST $ADB_PATH -s $DEV_ID shell "chmod 755 /data/local/tmp/cost_probe && /data/local/tmp/cost_probe --only pack_a" > pack_probe.csv
```
It takes about a minute, so it is worth running either way.

## 5. Send back
`ab_pack.txt`, the pytest counts, and `pack_probe.csv`. If a case says FAILED, also its `run.log`.
