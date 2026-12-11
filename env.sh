#!/usr/bin/env bash
# AgentSTAR-local environment. This file contains no credentials.
AGENTSTAR_HOME="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)" || return 1
if [[ "$AGENTSTAR_HOME" != "/data2/tom/code/ObjectRT/modules/object_reconstruction/AgentSTAR" ]]; then
  printf 'error: this deployment is pinned to /data2/tom/code/ObjectRT/modules/object_reconstruction/AgentSTAR; got %s\n' "$AGENTSTAR_HOME" >&2
  return 1 2>/dev/null || exit 1
fi
export AGENTSTAR_HOME
export AGENTSTAR_RUNTIME="$AGENTSTAR_HOME/.runtime"
export PATH="$AGENTSTAR_RUNTIME/bin:$HOME/.local/bin:$PATH"
export MAMBA_ROOT_PREFIX="$AGENTSTAR_RUNTIME/mamba"
export BLENDER_DIR="$AGENTSTAR_RUNTIME/blender"
export BLENDER="$BLENDER_DIR/blender"
export HF_HOME="$AGENTSTAR_RUNTIME/cache/huggingface"
# The default huggingface.co endpoint times out on this host; the mirror serves
# the same public yyfz233/Pi3X repository. Override before sourcing if needed.
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export HF_HUB_ETAG_TIMEOUT="${HF_HUB_ETAG_TIMEOUT:-30}"
export HF_HUB_DOWNLOAD_TIMEOUT="${HF_HUB_DOWNLOAD_TIMEOUT:-60}"
# The mirror's Xet relay stalls on this host; use its regular HTTP file route.
export HF_HUB_DISABLE_XET="${HF_HUB_DISABLE_XET:-1}"
export XDG_CACHE_HOME="$AGENTSTAR_RUNTIME/cache"
export XDG_CONFIG_HOME="$AGENTSTAR_RUNTIME/config"
export XDG_STATE_HOME="$AGENTSTAR_RUNTIME/state"
export ARTSCRIPT_RUNS_ROOT="$AGENTSTAR_HOME/runs"
# Reuse the DSH ArcheBase provider; the key is imported by setup-agent.sh.
export ARTSCRIPT_CODEX_PROVIDER="${ARTSCRIPT_CODEX_PROVIDER:-aiflow}"
export ARTSCRIPT_CODEX_MODEL="${ARTSCRIPT_CODEX_MODEL:-gpt-6.1-sol}"
export ARTSCRIPT_AIFLOW_BASE_URL="${ARTSCRIPT_AIFLOW_BASE_URL:-https://aiflow.archebase.ai/v1}"
export CODEX_EGRESS_STATE_DIR="$AGENTSTAR_RUNTIME/state/codex-egress"
export CLAUDE_EGRESS_STATE_DIR="$AGENTSTAR_RUNTIME/state/claude-egress"
# The upstream launcher requires uid 0 for its network namespace. Keep the
# privilege change inside this wrapper; never run the reconstruction as root.
agentstar-sandbox() {
  if [[ $# -eq 0 ]]; then
    printf 'usage: agentstar-sandbox tools/codex-articulated [ARGS...]\n' >&2
    return 2
  fi
  sudo -n -E env "PATH=$PATH" "$@"
}

# Run the upstream supervisor with the same local paths and sandbox privilege.
agentstar-run() {
  if [[ $# -eq 0 ]]; then
    printf 'usage: agentstar-run --agent codex|claude [run_kf.sh OPTIONS] CAPTURE:GPU\n' >&2
    return 2
  fi
  cd "$AGENTSTAR_HOME" || return 1
  sudo -n -E env "PATH=$PATH" "$AGENTSTAR_HOME/tools/run_kf.sh" "$@"
  # run.sh scaffolds as root for netns setup, but the sandbox writes as this user.
  sudo -n chown -R "$(id -u):$(id -g)" "$AGENTSTAR_HOME/runs"
}
