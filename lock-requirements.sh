#!/usr/bin/env bash
# Regenerates a service's requirements.txt (the lock) from its requirements.in.
# Needs `uv`. Run from anywhere:
#
#   ./lock-requirements.sh                     # every service below
#   ./lock-requirements.sh text-service        # just one
#
# All services lock for Python 3.12, the version every image runs.
#
# torch is never locked: which build to install (CUDA 12.6 for the backend
# image, CPU-only for text-service, the default wheel on a Mac) is a
# per-platform choice a universal lock can't express. requirements.in pins
# torch/torchvision so everything else resolves against that exact pair, and
# this script then leaves them -- plus the CUDA runtime wheels PyPI's torch
# drags in -- out of requirements.txt. Install torch first, then
# `pip install --no-deps -r requirements.txt`.
set -euo pipefail
root="$(cd "$(dirname "$0")" && pwd)"
services=("$@")
[ ${#services[@]} -gt 0 ] || services=(landing-page/scripts text-service paco-classifier-service)

common=(--universal --python-version 3.12 --quiet)
full=$(mktemp)
trap 'rm -f "$full"' EXIT

for svc in "${services[@]}"; do
  dir="$root/$svc"
  [ -f "$dir/requirements.in" ] || { echo "no requirements.in in $svc" >&2; exit 1; }
  cd "$dir"
  # First pass with everything, only to learn which torch/CUDA packages this
  # resolution pulls in -- their names change between torch releases
  # (nvidia-*-cu12 -> nvidia-*/-cu13, cuda-toolkit, cuda-bindings, ...), and
  # `uv --no-emit-package` takes exact names, not globs. nvidia-ml-py is kept:
  # it's ultralytics' own pure-Python NVML binding, not a torch runtime wheel.
  uv pip compile requirements.in -o "$full" "${common[@]}" --no-header
  names=()
  while read -r name; do
    names+=("$name")
  done < <(grep -oE '^(torch|torchvision|torchaudio|triton|nvidia-[a-z0-9-]+|cuda-[a-z0-9-]+)==' "$full" \
             | sed 's/==$//' | grep -vx 'nvidia-ml-py' || true)
  excludes=()
  for name in "${names[@]}"; do excludes+=(--no-emit-package "$name"); done
  uv pip compile requirements.in -o requirements.txt "${common[@]}" "${excludes[@]}" \
    --custom-compile-command "./lock-requirements.sh $svc"
  echo "$svc: wrote requirements.txt${names[*]:+ (left out: ${names[*]})}"
done
