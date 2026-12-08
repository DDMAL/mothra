#!/usr/bin/env bash
# Regenerates requirements.txt (the lock) from requirements.in. Run from
# anywhere; needs `uv`. See requirements.in's header for why torch and its
# CUDA runtime wheels are left out of the lock.
set -euo pipefail
cd "$(dirname "$0")"

common=(--universal --python-version 3.12 --quiet)
full=$(mktemp)
trap 'rm -f "$full"' EXIT

# First pass with everything, only to learn which CUDA runtime packages this
# torch release pulls in from PyPI -- their names change between releases
# (nvidia-*-cu12 -> nvidia-*/-cu13, cuda-toolkit, cuda-bindings, ...), and
# `uv --no-emit-package` takes exact names, not globs. nvidia-ml-py is kept:
# it's ultralytics' own (pure-Python NVML binding), not a torch runtime wheel.
uv pip compile requirements.in -o "$full" "${common[@]}" --no-header
names=(torch torchvision)
while read -r name; do
  names+=("$name")
done < <(grep -oE '^(nvidia-[a-z0-9-]+|cuda-[a-z0-9-]+|triton)==' "$full" \
           | sed 's/==$//' | grep -vx 'nvidia-ml-py')

excludes=()
for name in "${names[@]}"; do excludes+=(--no-emit-package "$name"); done

uv pip compile requirements.in -o requirements.txt "${common[@]}" "${excludes[@]}"
echo "wrote requirements.txt (left out: ${names[*]})"
