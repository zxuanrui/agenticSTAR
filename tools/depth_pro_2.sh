#!/usr/bin/env bash
# Run Apple Depth Pro 2 in its isolated uv environment.
# Input and output paths remain relative to the caller's working directory.
set -euo pipefail

AGENTSTAR_HOME="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEPTH_PRO_2_HOME="$AGENTSTAR_HOME/third_party/ml-depth-pro-2"

if [[ ! -f "$DEPTH_PRO_2_HOME/pyproject.toml" ]]; then
  printf 'error: Depth Pro 2 is not deployed at %s\n' "$DEPTH_PRO_2_HOME" >&2
  exit 1
fi

source "$AGENTSTAR_HOME/env.sh"
export UV_CACHE_DIR="$AGENTSTAR_RUNTIME/cache/uv"
export UV_PYTHON_INSTALL_DIR="$AGENTSTAR_RUNTIME/uv/python"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

if [[ $# -eq 0 ]]; then
  set -- --help
fi

exec uv run --frozen --project "$DEPTH_PRO_2_HOME" depth-pro-2 "$@"
