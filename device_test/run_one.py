"""Compile and run one torch.nn op through torch-mlir and our pipeline, keeping every stage.

usage: python run_one.py linear  <M> <K> <N> [sme|sve] [bias 0|1] [f32|f16]
       python run_one.py rmsnorm <rows> <hidden> [sme|sve]
Run it from an empty directory with TRITON_ARM64_SAVE_TEMPS=1.
"""
import os, sys
import torch

op = sys.argv[1]
sys.path.insert(0, os.path.join(os.environ["ARM64_BACKEND_PATH"], "python/torch-mlir"))
import utils
torch.manual_seed(0)

if op == "linear":
    M, K, N = map(int, sys.argv[2:5]); ext = sys.argv[5] if len(sys.argv) > 5 else "sme"
    bias = (sys.argv[6] != "0") if len(sys.argv) > 6 else True
    dtype = {"f32": torch.float32, "f16": torch.float16}[sys.argv[7] if len(sys.argv) > 7 else "f32"]
    class Linear(torch.nn.Module):
        def __init__(self):
            super().__init__(); self.fc = torch.nn.Linear(K, N, bias=bias)
        def forward(self, x):
            return self.fc(x)
    model, x, tol = Linear().to(dtype), torch.randn(M, K, dtype=dtype), dict(rtol=1e-4, atol=1e-4)
    if dtype == torch.float16:
        tol = dict(rtol=1e-2, atol=1e-2)
else:
    R, H = map(int, sys.argv[2:4]); ext = sys.argv[4] if len(sys.argv) > 4 else "sme"
    class RMSNorm(torch.nn.Module):
        def __init__(self):
            super().__init__(); self.norm = torch.nn.RMSNorm(H, eps=1e-6)
            torch.nn.init.normal_(self.norm.weight)
        def forward(self, x):
            return self.norm(x)
    model, x, tol = RMSNorm(), torch.randn(R, H), dict(rtol=1e-4, atol=1e-5)

model.eval()
with torch.no_grad():
    m = utils.ModelManager(model, x)
    m.create_linalg_module(); m.write_bytecode_to_file()
    ok = m.execute_and_compare(options=utils.VECTOR_EXT_OPTIONS[ext], **tol)
print(f"{op} {sys.argv[2:]} matched: {ok}")
sys.exit(0 if ok else 1)
