#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
env_dir="$root/.venv-intel"
if [[ ! -x "$env_dir/bin/python" ]]; then
    uv venv --python 3.12 "$env_dir"
fi
uv pip sync --python "$env_dir/bin/python" "$root/scripts/intel-requirements.lock"
uv pip check --python "$env_dir/bin/python"
