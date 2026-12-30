# ===- test_matmul_fp16_torch.py ----------------------------------------------===
#
#  Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
#  SPDX-License-Identifier: BSD-3-Clause.
#  For more license information:
#    https://github.com/qualcomm/cpu-mlir/LICENSE.txt
#
# ===------------------------------------------------------------------------===
#
#
# Usage: python test_matmul_fp16_torch.py [neon|sve|sme]

import os
import torch
import utils

# On qemu, emulate a CPU without FEAT_SME_FA64, like the phones we run on.
os.environ.setdefault("QEMU_CPU", "max,sme_fa64=off")


class Linear(torch.nn.Module):
    """fp16 weights, as in an fp16 LLM. The odd sizes leave a single k step."""

    def __init__(self, in_features, out_features):
        super(Linear, self).__init__()
        # Small integers: the fp16 result is exact.
        self.weight = torch.nn.Parameter(
            torch.randint(-3, 4, (out_features, in_features)).half())

    def forward(self, x):
        return torch.nn.functional.linear(x, self.weight)


class Attention(torch.nn.Module):
    """The two batched products of an attention block: (q @ k^T) @ v."""

    def __init__(self, heads, dim):
        super(Attention, self).__init__()
        self.k = torch.nn.Parameter(torch.randint(-1, 2, (1, heads, 7, dim)).half())
        self.v = torch.nn.Parameter(torch.randint(-1, 2, (1, heads, 7, dim)).half())

    def forward(self, q):
        return (q @ self.k.transpose(-1, -2)) @ self.v


CASES = [
    (Linear, (64, 32), (1, 64)),
    (Linear, (77, 131), (33, 77)),
    (Linear, (256, 96), (128, 256)),
    (Attention, (12, 64), (1, 12, 7, 64)),
    (Attention, (3, 9), (1, 3, 40, 9)),
]


def test_matmul_fp16_torch(options={}):
    torch.manual_seed(0)
    all_match = True
    for model, args, shape in CASES:
        print(f"\n==> Testing {model.__name__}{args} input={shape}")
        x = torch.randint(-1, 2, shape).half()
        manager = utils.ModelManager(model(*args), x)
        manager.create_linalg_module()
        manager.write_bytecode_to_file()
        all_match &= manager.execute_and_compare(rtol=0, atol=0, options=options)
    assert all_match


if __name__ == "__main__":
    test_matmul_fp16_torch(utils.get_vector_ext_options_from_args())
