# usage: python gpt2_target.py <sve|sme|neon> $ARM64_BACKEND_PATH/python/torch-mlir/gpt2lmheadmodel.py
# Runs the GPT-2 script for the given target: forces options["vector_ext"] in the torch-mlir
# launcher, and makes GPT-2's non-persistent buffers persistent.
import runpy, sys, torch
ext, script = sys.argv[1], sys.argv[2]
_orig = torch.nn.Module.register_buffer
torch.nn.Module.register_buffer = lambda self, n, t, persistent=True: _orig(self, n, t, persistent=True)
from triton.backends.qcom_arm64_backend.torch_mlir_launcher import TorchMLIRLauncher
_run = TorchMLIRLauncher.run_torch_mlir
def run(self, path, inputs, func_name, options, *a, **k):
    return _run(self, path, inputs, func_name, dict(options, vector_ext=ext), *a, **k)
TorchMLIRLauncher.run_torch_mlir = run
sys.argv = [script]
runpy.run_path(script, run_name="__main__")
