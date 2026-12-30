"""GPT-2 fp16 (2 layers) on one target, checked against PyTorch.

usage: python gpt2.py <sme|sve> ["prompt"]     default prompt: 7 tokens. "Hello" is 1 token.
"""
import os, sys
import torch

ext, prompt = sys.argv[1], (sys.argv[2] if len(sys.argv) > 2 else None)
# torch-mlir only finds persistent buffers in the exported model.
_reg = torch.nn.Module.register_buffer
torch.nn.Module.register_buffer = lambda self, n, t, persistent=True: _reg(self, n, t, persistent=True)
from triton.backends.qcom_arm64_backend.torch_mlir_launcher import TorchMLIRLauncher
_run = TorchMLIRLauncher.run_torch_mlir
TorchMLIRLauncher.run_torch_mlir = lambda self, path, inputs, name, options, *a, **k: \
    _run(self, path, inputs, name, dict(options, vector_ext=ext), *a, **k)

path = os.path.join(os.environ["ARM64_BACKEND_PATH"], "python/torch-mlir/gpt2lmheadmodel.py")
source = open(path).read()
default = "What is nature of our existence?"
assert default in source
exec(compile(source.replace(default, prompt or default), path, "exec"), {"__name__": "__main__"})
print("gpt2 matched: True")   # the script asserts on a mismatch
