"""Find which part of a big torch model our compiler gets wrong: run every submodule on its own.

The whole model compiles into ONE function, so a crash or mismatch there says nothing about where.
This runs the model once on the host with forward hooks, keeps the real inputs of every submodule,
then compiles and runs each submodule alone through torch-mlir + our pipeline and compares it with
torch. Each case runs in its own directory (<outdir>/<nn>_<module path>/), so with
TRITON_ARM64_SAVE_TEMPS=1 every stage of a failing case is kept there.

usage: python bisect_modules.py <outdir> [sve|sme|neon] [options]
  --model gpt2            the model (only gpt2 for now; add a builder in MODELS)
  --layers 2              transformer layers to keep (GPT-2: config.n_layer)
  --dtype f16|f32         model dtype (gpt2lmheadmodel.py uses f16)
  --match REGEX           only modules whose path or class matches, e.g. 'lm_head|mlp'
  --all                   also run duplicates (same class and input shapes)
  --tol 1e-2              rtol and atol
Run it with the env of the build under test sourced. Under qemu set QEMU_CPU=max,sme_fa64=off.
"""
import argparse, os, re, sys, traceback
import torch

ap = argparse.ArgumentParser()
ap.add_argument("outdir")
ap.add_argument("ext", nargs="?", default="sve")
ap.add_argument("--model", default="gpt2")
ap.add_argument("--layers", type=int, default=2)
ap.add_argument("--dtype", default="f16")
ap.add_argument("--match", default="")
ap.add_argument("--all", action="store_true")
ap.add_argument("--tol", type=float, default=1e-2)
args = ap.parse_args()

sys.path.insert(0, os.path.join(os.environ["ARM64_BACKEND_PATH"], "python/torch-mlir"))
import utils

dtype = {"f16": torch.float16, "f32": torch.float32}[args.dtype]


def gpt2():
    # GPT-2's attn.bias / masked_bias are non-persistent buffers, which torch-mlir's frozen
    # import cannot find; make them persistent (same trick as gpt2_target.py).
    orig = torch.nn.Module.register_buffer
    torch.nn.Module.register_buffer = lambda self, n, t, persistent=True: orig(self, n, t, persistent=True)
    from transformers import GPT2LMHeadModel, GPT2Tokenizer, GPT2Config
    name = "openai-community/gpt2"
    config = GPT2Config.from_pretrained(name)
    config.n_layer = args.layers
    model = GPT2LMHeadModel.from_pretrained(name, config=config, torch_dtype=dtype)
    ids = GPT2Tokenizer.from_pretrained(name)("What is nature of our existence?", return_tensors="pt")["input_ids"]
    return model, (ids,)


MODELS = {"gpt2": gpt2}
model, inputs = MODELS[args.model]()
model.eval()

# 1. One host run with hooks: the first call of each module that takes only tensors.
captured = {}  # path -> (module, inputs)
def hook(path):
    def fn(mod, a, kw):
        if path in captured:
            return
        if any(v is not None for v in kw.values()):
            return  # needs keyword inputs (masks, caches): not runnable alone
        if not a or not all(isinstance(x, torch.Tensor) for x in a):
            return
        captured[path] = (mod, tuple(x.detach().clone() for x in a))
    return fn
for path, mod in model.named_modules():
    if path:
        mod.register_forward_pre_hook(hook(path), with_kwargs=True)
with torch.no_grad():
    model(*inputs)

# 2. Pick the cases: one per (class, input shapes, dtypes) unless --all.
cases, seen = [], set()
for path, (mod, ins) in captured.items():
    cls = mod.__class__.__name__
    if args.match and not re.search(args.match, f"{path} {cls}"):
        continue
    if not list(mod.parameters()) and not list(mod.children()) and cls in ("Dropout",):
        continue  # identity at eval
    key = (cls, tuple((tuple(x.shape), x.dtype) for x in ins))
    if key in seen and not args.all:
        continue
    seen.add(key)
    cases.append((path, mod, ins))
print(f"{len(cases)} cases (of {len(captured)} runnable modules)")

# 3. Run each case alone.
os.makedirs(args.outdir, exist_ok=True)
top = os.getcwd()
results = []
for i, (path, mod, ins) in enumerate(cases):
    cls = mod.__class__.__name__
    shapes = " ".join("x".join(map(str, x.shape)) for x in ins)
    d = os.path.join(args.outdir, f"{i:02d}_{path.replace('.', '_')}")
    os.makedirs(d, exist_ok=True)
    os.chdir(d)
    status, info = "?", ""
    try:
        with torch.no_grad():
            m = utils.ModelManager(mod, *ins)
            m.create_linalg_module(); m.write_bytecode_to_file()
            ref = mod(*ins)
            ok = m.execute_and_compare(options=utils.VECTOR_EXT_OPTIONS[args.ext],
                                       rtol=args.tol, atol=args.tol, reference=ref)
        status = "ok" if ok else "MISMATCH"
    except Exception as e:
        status = "ERROR"
        info = str(e).strip().splitlines()[-1][:160] if str(e).strip() else type(e).__name__
        with open("error.txt", "w") as f:
            traceback.print_exc(file=f)
    os.chdir(top)
    results.append((status, path, cls, shapes, info))
    print(f"[{status:8}] {path:40} {cls:16} {shapes}  {info}", flush=True)

print("\nsummary:")
for status, path, cls, shapes, info in results:
    if status != "ok":
        print(f"  {status:8} {path} ({cls}, {shapes}) -> {args.outdir}/...{path.replace('.', '_')}  {info}")
bad = sum(r[0] != "ok" for r in results)
print(f"{len(results) - bad} ok, {bad} not ok")
sys.exit(1 if bad else 0)
