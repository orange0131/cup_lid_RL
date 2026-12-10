#!/usr/bin/env bash
# Scope the Blackwell-compatible libraries to this command; never modify system libraries.
set -euo pipefail
repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cudnn_lib="${EXPO_CUDNN_LIB_DIR:-$repo_root/.deploy/blackwell-runtime/nvidia/cudnn/lib}"
cuda_lib="${EXPO_CUDA_LIB_DIR:-/usr/local/cuda-12.8/lib64}"
nccl_lib="${EXPO_NCCL_LIB_DIR:-$repo_root/.deploy/blackwell-nccl/nvidia/nccl/lib}"
if [[ $# -eq 0 ]]; then
  printf '%s\n' 'Usage: bash scripts/lemon/with_blackwell_runtime.sh COMMAND [ARG ...]' >&2
  exit 2
fi
preload_libs=("$nccl_lib/libnccl.so.2" "$cudnn_lib/libcudnn.so.9" "$cuda_lib/libcublasLt.so.12" "$cuda_lib/libcublas.so.12" "$cuda_lib/libcudart.so.12" "$cuda_lib/libnvrtc.so.12")
for library in "${preload_libs[@]}"; do
  if [[ ! -f "$library" ]]; then
    printf 'Missing Blackwell runtime library: %s\nSee docs/lemon_offline_validation.md for setup.\n' "$library" >&2
    exit 1
  fi
done
# torch 2.7.1 from PyPI has DT_RPATH to cu126 libraries; LD_LIBRARY_PATH alone is insufficient.
preload_joined="$(IFS=:; printf '%s' "${preload_libs[*]}")"
export LD_PRELOAD="$preload_joined${LD_PRELOAD:+:$LD_PRELOAD}"
export LD_LIBRARY_PATH="$nccl_lib:$cudnn_lib:$cuda_lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export NCCL_SOCKET_IFNAME="${NCCL_SOCKET_IFNAME:-lo}"
export JAX_COMPILATION_CACHE_DIR="${JAX_COMPILATION_CACHE_DIR:-$repo_root/.deploy/jax-cache-cudnn98}"
exec "$@"
