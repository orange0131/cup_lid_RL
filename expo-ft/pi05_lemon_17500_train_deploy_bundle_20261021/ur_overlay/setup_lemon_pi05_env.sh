#!/usr/bin/env bash
set -euo pipefail

root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
openpi_root="${OPENPI_ROOT:-/home/descfly/hmj/pi05}"
test -f "$openpi_root/pyproject.toml" || {
  echo "OpenPI directory not found: $openpi_root" >&2
  exit 1
}

test -x "$openpi_root/.venv/bin/python" || {
  echo "OpenPI virtual environment not found: $openpi_root/.venv" >&2
  exit 1
}
exec "$openpi_root/.venv/bin/python" "$root/tools/check_lemon_pi05_env.py"
