# ===- test_matmul_fp16.py ----------------------------------------------------===
#
#  Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
#  SPDX-License-Identifier: BSD-3-Clause.
#  For more license information:
#    https://github.com/qualcomm/cpu-mlir/LICENSE.txt
#
# ===------------------------------------------------------------------------===
#
#
# fp16 blocks, multiplied with an fp32 or an fp16 accumulator. On SME both use
# the widening FMOPA, which takes two k steps at a time: an odd BLOCK_K leaves
# one step for the f32 outer product.

import pytest

import torch
import triton
import triton.language as tl


@triton.jit
def matmul_fp16_kernel(a_ptr, b_ptr, c_ptr, M, N, K, ACC_FP32: tl.constexpr,
                       BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
                       BLOCK_K: tl.constexpr):
    rm = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32 if ACC_FP32 else tl.float16)
    for k in range(0, tl.cdiv(K, BLOCK_K)):
        rk = k * BLOCK_K + tl.arange(0, BLOCK_K)
        a = tl.load(a_ptr + rm[:, None] * K + rk[None, :],
                    mask=(rm[:, None] < M) & (rk[None, :] < K), other=0.0)
        b = tl.load(b_ptr + rk[:, None] * N + rn[None, :],
                    mask=(rk[:, None] < K) & (rn[None, :] < N), other=0.0)
        acc = tl.dot(a, b, acc)
    tl.store(c_ptr + rm[:, None] * N + rn[None, :], acc.to(tl.float32),
             mask=(rm[:, None] < M) & (rn[None, :] < N))


@pytest.mark.parametrize("BLOCK_M, BLOCK_N, BLOCK_K",
                         [(32, 64, 16), (64, 32, 64), (32, 32, 1)])
@pytest.mark.parametrize("acc_fp32", [True, False])
def test_matmul_fp16(BLOCK_M, BLOCK_N, BLOCK_K, acc_fp32, device):
    torch.manual_seed(0)
    M, N, K = 67, 70, 37
    # Small integers: the result is exact in fp16 too.
    a = torch.randint(-4, 5, (M, K), device=device)
    b = torch.randint(-4, 5, (K, N), device=device)
    c = torch.empty((M, N), dtype=torch.float32, device=device)
    grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
    matmul_fp16_kernel[grid](a.half(), b.half(), c, M, N, K, ACC_FP32=acc_fp32,
                             BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K)
    torch.testing.assert_close(c, (a @ b).float(), atol=0, rtol=0)
