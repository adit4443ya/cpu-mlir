# Phone test: A pack through ZA for fp16

A = `sme-fp16`, B = `sme-fp16-pack-za` = the same + the A pack of `sme-pack-za`, for fp16 and fp32.

`sme-fp16` packs A one value at a time: Triton 512x512x512 took 9.2 ms in fp16 against 3.6 ms in fp32.
B packs a 32x16 block with 32 row loads and 16 stores of one f16 ZA tile. Only `sme` changes.

| case (qemu, SVL 512, fp16) | instructions A | B |
|---|---|---|
| Triton 128x128x128 | 946,016 | 679,128 |
| Linear 128x256x256 | 2,202,141 | 1,792,625 |
| attention, 12 heads, 64 tokens | 2,977,106 | 1,749,232 |

These are counts, not time.

Run everything from the folder that holds both checkouts and the env scripts.

## 1. Build both
```bash
git clone git@github.com:adit4443ya/cpu-mlir.git sme-fp16-pack-za && cd sme-fp16-pack-za && git switch sme-fp16-pack-za && git submodule update --init --recursive && cd ..
git clone git@github.com:adit4443ya/cpu-mlir.git fp16 && cd fp16 && git switch sme-fp16 && git submodule update --init --recursive && cd ..
```
Build each with the pip build from the README, and keep one env script per checkout that activates
its venv and exports its paths (`env-A.sh` for sme-fp16, `env-B.sh` for sme-fp16-pack-za).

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
(cd $ARM64_BACKEND_PATH/python/examples && python -m pytest -q --target sme test_matmul_fp16.py test_matmul_blocks.py triton_shared_examples/test_matmul.py)
(cd $ARM64_BACKEND_PATH/python/torch-mlir && python -m pytest -q --target sme test_matmul_fp16_torch.py test_linear_torch.py test_batch_matmul_torch.py)
```
All must pass. The results are compared exactly.

## 4. Timing
```bash
export DT=$PWD/sme-fp16-pack-za/device_test
bash $DT/run_ab.sh env-A.sh env-B.sh $DT/cases.txt ab_fp16pack
```
It prints `matched: True` and the time of 50 runs for A and B, and writes `ab_fp16pack.txt`.

## 5. Send back
`ab_fp16pack.txt`, the pytest counts. If a case says FAILED, also its `run.log`.
