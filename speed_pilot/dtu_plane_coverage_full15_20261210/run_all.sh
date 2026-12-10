#!/usr/bin/env bash
set -euo pipefail
# One sequential lane per GPU; no process on another user's GPU is stopped.
gpu=${1:?GPU index required}; shift
scans=("$@")
if ((${#scans[@]}==0)); then scans=(24 37 40 55 63 65 69 83 97 105 106 110 114 118 122); fi
here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
for scan in "${scans[@]}"; do
 bash "$here/run.sh" "$gpu" "$scan"
 bash "$here/eval.sh" "$gpu" "$scan"
done
