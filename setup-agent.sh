#!/usr/bin/env bash
# Provision the selected AgentSTAR backend without changing global agent state.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=env.sh
source "$HERE/env.sh"
AGENT="${1:-codex}"
case "$AGENT" in
  codex | aiflow | chatgpt)
    if [[ "$AGENT" == "chatgpt" ]]; then
      ARTSCRIPT_CODEX_AUTH=chatgpt
      ARTSCRIPT_CODEX_PROVIDER=openai
      export ARTSCRIPT_CODEX_AUTH ARTSCRIPT_CODEX_PROVIDER
    elif [[ "$ARTSCRIPT_CODEX_PROVIDER" == "aiflow" ]]; then
      if [[ -z "${AIFLOW_API_KEY:-}" && -f "${DSH_HOME:-$HOME/.dsh}/.credentials.yaml" ]]; then
        # Import only the named DSH credential; never print or copy it into docs.
        AIFLOW_API_KEY="$(python3 - "${DSH_HOME:-$HOME/.dsh}/.credentials.yaml" <<'PY'
import sys
import yaml
with open(sys.argv[1]) as stream:
    credentials = yaml.safe_load(stream)
print(credentials["refs"]["AIFLOW_API_KEY"])
PY
)"
        export AIFLOW_API_KEY
      fi
      if [[ -z "${AIFLOW_API_KEY:-}" ]]; then
        printf 'No DSH AIFLOW_API_KEY found; export it and rerun: ./setup-agent.sh aiflow\n' >&2
        exit 2
      fi
    elif [[ -z "${OPENAI_API_KEY:-}" ]]; then
      printf 'Set OPENAI_API_KEY in the current shell, then rerun: ./setup-agent.sh codex\n' >&2
      exit 2
    fi
    "$HERE/tools/install_codex_bwrap.sh" \
      --project "$HERE" --blender "$BLENDER_DIR" --mamba-root "$MAMBA_ROOT_PREFIX" \
      --codex-state "$XDG_STATE_HOME/codex-articulated/codex-home" \
      --install-dir "$AGENTSTAR_RUNTIME/bin"
    unset AIFLOW_API_KEY OPENAI_API_KEY
    ;;
  claude)
    if [[ -z "${ANTHROPIC_API_KEY:-}" ]]; then
      printf 'Set ANTHROPIC_API_KEY in the current shell, then rerun: ./setup-agent.sh claude\n' >&2
      exit 2
    fi
    "$HERE/tools/install_claude_bwrap.sh" \
      --project "$HERE" --blender "$BLENDER_DIR" --mamba-root "$MAMBA_ROOT_PREFIX" \
      --claude-state "$XDG_STATE_HOME/claude-articulated/claude-home" \
      --install-dir "$AGENTSTAR_RUNTIME/bin"
    ;;
  *)
    printf 'usage: ./setup-agent.sh aiflow|codex|chatgpt|claude\n' >&2
    exit 2
    ;;
esac
printf '\nBackend ready. Start the example with:\n'
printf '  cd %q && source ./env.sh\n' "$HERE"
printf '  agentstar-run --agent codex --timeout-hours 4 examples/garden_shears/capture:0\n'
