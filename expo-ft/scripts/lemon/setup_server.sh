#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
if [[ ! -d expo_ft/agents/vla/openpi/.git ]]; then
 git clone --branch expo_ft https://github.com/pd-perry/openpi.git expo_ft/agents/vla/openpi
 git -C expo_ft/agents/vla/openpi checkout 46407a41183b037313a383ff679683f2773b766d
fi
if [[ "$(git -C expo_ft/agents/vla/openpi rev-parse HEAD)" != 46407a41183b037313a383ff679683f2773b766d ]]; then
 printf '%s\n' 'Unexpected OpenPI revision; inspect local changes before selecting the tested EXPO fork.' >&2
 exit 1
fi
uv sync
printf '%s\n' 'Activate .venv/bin/activate, then run scripts.lemon.preflight and scripts.lemon.smoke_model.'
