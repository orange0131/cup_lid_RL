#!/usr/bin/env bash
EXPO_PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export EXPO_SFT_CHECKPOINT="${EXPO_SFT_CHECKPOINT:-/mnt/data/users/junyu/workspace/code/tomato-openpi/checkpoints/pi05_single_franka_cap_fullft_v1_20hz_b256/junyu_junyu_cap_fullft_v1_20hz_b256_s42_run01_1022_200310/7499}"
export EXPO_DATASET="${EXPO_DATASET:-/mnt/data/users/junyu/workspace/code/tomato-openpi/data/cup_grasping_v1}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-7,1,2,3,4}"
export OPENPI_DATA_HOME="${OPENPI_DATA_HOME:-/mnt/data/users/zhaohuan/.cache/openpi}"
export JAX_COMPILATION_CACHE_DIR="${JAX_COMPILATION_CACHE_DIR:-$EXPO_PROJECT_ROOT/.deploy/jax-cache-cudnn98}"
export NCCL_SOCKET_IFNAME="${NCCL_SOCKET_IFNAME:-lo}"
export PYTHONUNBUFFERED=1
