#!/usr/bin/env bash
set -euo pipefail
source_host="${1:-user@192.168.10.202}"
destination="${2:-data/models/wuji_head_duet16d_20261013}"
mkdir -p "$destination"
rsync -a --partial --info=progress2 --exclude=.venv --exclude=.cloud_known_hosts \
  --exclude=logs --exclude=__pycache__ \
  "$source_host:/data/models/wuji_head_duet16d_20261013/" "$destination/"
