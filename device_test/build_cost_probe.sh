#!/usr/bin/env bash
# build_cost_probe.sh [OUT]: build cost_probe.c as a static AArch64 exe. Needs a sourced cpu-mlir env.
set -euo pipefail
D=$(cd "$(dirname "$0")" && pwd); TC=$ARM64_TOOLCHAIN_DIR
$LLVM_BINARY_DIR/clang -O2 -Wall --target=aarch64-linux-gnu -march=armv8.5a+sve2+sme \
  --sysroot=$TC/aarch64-none-linux-gnu/libc --gcc-toolchain=$TC -static $D/cost_probe.c -o "${1:-cost_probe}"
echo "built ${1:-cost_probe}"
