#!/usr/bin/env bash
# run_ab.sh <env-A.sh> <env-B.sh> <cases file> [out dir]
# Runs every case on build A and then on build B, back to back, and prints the timings.
# A case is one line of arguments for bench.py, or "gpt2 <sme|sve> [prompt]".
set -u
A=$(realpath "$1") B=$(realpath "$2") CASES=$(realpath "$3") OUT=$(realpath -m "${4:-ab_$(date +%m%d_%H%M)}")
DT=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
export TRITON_ARM64_BENCHMARK=${TRITON_ARM64_BENCHMARK:-1} TRITON_ARM64_BENCHMARK_ITERATIONS=${TRITON_ARM64_BENCHMARK_ITERATIONS:-50}
# Without this the driver works in a temporary directory and benchmark.log is lost.
export TRITON_ARM64_SAVE_TEMPS=1
while read -r -u 9 line; do
  [[ -z $line || $line == \#* ]] && continue
  for v in A B; do
    d=$OUT/$v/${line// /_}; mkdir -p "$d"
    (source "${!v}" > /dev/null; cd "$d"; set -- $line
     if [[ $1 == gpt2 ]]; then python "$DT/gpt2.py" "${@:2}"; else python "$DT/bench.py" "$@"; fi) > "$d/run.log" 2>&1 < /dev/null
    printf '%s  %-34s %s\n' "$v" "$line" "$(grep -o 'matched: .*' "$d/run.log" | tail -1 || true)"
    grep -q "matched: True" "$d/run.log" || { echo "   FAILED, see $d/run.log"; }
    [ -f "$d/benchmark.log" ] && sed 's/^/     /' "$d/benchmark.log"
  done
done 9< "$CASES" | tee "$OUT.txt"
