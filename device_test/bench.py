"""Compile one matmul-like kernel, run it, and check it against PyTorch.

usage: python bench.py linear <M> <K> <N> <sme|sve> [f32|f16]   torch Linear, M rows
       python bench.py conv1d <M> <K> <N> <sme|sve> [f32|f16]   GPT-2's layer (torch.addmm)
       python bench.py attn   <heads> <seq> <dim> <sme|sve> [f32|f16]   (q @ k^T) @ v
       python bench.py triton <M> <K> <N> <sme|sve> [f32|f16]   blocked Triton matmul, 32x64x16 blocks
Run it from an empty directory. On the phone set TRITON_ARM64_BENCHMARK=1 and
TRITON_ARM64_BENCHMARK_ITERATIONS for timings (benchmark.log).
"""
import os, sys
import torch

op, a, b, c, ext = sys.argv[1], *map(int, sys.argv[2:5]), sys.argv[5]
dtype = torch.float16 if sys.argv[6:7] == ["f16"] else torch.float32
torch.manual_seed(0)
rand = lambda *shape: torch.randint(-3, 4, shape).to(dtype)


def run_torch(model, x):
    sys.path.insert(0, os.path.join(os.environ["ARM64_BACKEND_PATH"], "python/torch-mlir"))
    import utils
    with torch.no_grad():
        m = utils.ModelManager(model.eval(), x)
        m.create_linalg_module(); m.write_bytecode_to_file()
        return m.execute_and_compare(options=utils.VECTOR_EXT_OPTIONS[ext], rtol=1e-2, atol=1e-2)


class Layer(torch.nn.Module):
    def __init__(self, conv1d, K, N):
        super().__init__(); self.conv1d = conv1d
        self.weight = torch.nn.Parameter(rand(K, N) if conv1d else rand(N, K))
        self.bias = torch.nn.Parameter(rand(N))
    def forward(self, x):
        if self.conv1d:
            # As in Hugging Face: [batch, seq, K] is flattened for the addmm.
            out = x.size()[:-1] + (self.weight.size(1),)
            return torch.addmm(self.bias, x.view(-1, x.size(-1)), self.weight).view(out)
        return torch.nn.functional.linear(x, self.weight, self.bias)


class Attention(torch.nn.Module):
    def __init__(self, H, S, D):
        super().__init__()
        self.k = torch.nn.Parameter(rand(1, H, S, D)); self.v = torch.nn.Parameter(rand(1, H, S, D))
    def forward(self, q):
        # Scaled as in GPT-2, and clamped so that fp16 stays in range.
        return (q @ self.k.transpose(-1, -2)).mul(0.125).clamp(-4, 4) @ self.v


def run_triton(M, K, N):
    import triton, triton.language as tl
    from triton.backends.qcom_arm64_backend.driver import ARM64CPUDriver
    triton.runtime.driver.set_active(ARM64CPUDriver(ext))

    @triton.jit
    def matmul_kernel(a_ptr, b_ptr, c_ptr, M, N, K, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
        rm = tl.program_id(0) * BM + tl.arange(0, BM)
        rn = tl.program_id(1) * BN + tl.arange(0, BN)
        acc = tl.zeros((BM, BN), dtype=tl.float32)
        for k in range(0, tl.cdiv(K, BK)):
            rk = k * BK + tl.arange(0, BK)
            a = tl.load(a_ptr + rm[:, None] * K + rk[None, :], mask=(rm[:, None] < M) & (rk[None, :] < K), other=0.0)
            b = tl.load(b_ptr + rk[:, None] * N + rn[None, :], mask=(rk[:, None] < K) & (rn[None, :] < N), other=0.0)
            acc = tl.dot(a, b, acc)
        tl.store(c_ptr + rm[:, None] * N + rn[None, :], acc, mask=(rm[:, None] < M) & (rn[None, :] < N))

    x, y, z = rand(M, K), rand(K, N), torch.empty((M, N), dtype=torch.float32)
    matmul_kernel[(triton.cdiv(M, 32), triton.cdiv(N, 64))](x, y, z, M, N, K, BM=32, BN=64, BK=16)
    return torch.equal(z, x.float() @ y.float())


if op == "triton":
    ok = run_triton(a, b, c)
elif op == "attn":
    ok = run_torch(Attention(a, b, c), rand(1, a, b, c))
else:
    ok = run_torch(Layer(op == "conv1d", b, c), rand(1, a, b) if op == "conv1d" else rand(a, b))
print(f"{' '.join(sys.argv[1:])} matched: {ok}")
sys.exit(0 if ok else 1)
