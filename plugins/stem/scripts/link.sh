#!/usr/bin/env bash
# stem link CLI. Runs the GitHub version that belongs to this plugin version, through uvx, or a local checkout
# when STEM_SRC points at one (with a .venv). `mcp` starts or updates the background daemon itself.
REPO="${STEM_REPO:-git+https://github.com/Malek1414/stem@v0.3.0}"
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export STEM_LINK_SH="$DIR/link.sh"
[[ -f "$DIR/notify.py" ]] && export STEM_NOTIFY="$DIR/notify.py"
if [[ -n "$STEM_SRC" && -x "$STEM_SRC/.venv/bin/python" ]]; then
  export PYTHONPATH="$STEM_SRC"
  exec "$STEM_SRC/.venv/bin/python" -m link "$@"
fi
# Apps started from the Dock do not have the shell's PATH.
export PATH="$PATH:$HOME/.local/bin:$HOME/.cargo/bin:/opt/homebrew/bin:/usr/local/bin"
command -v uvx >/dev/null || { echo "stem needs uv: https://docs.astral.sh/uv/" >&2; exit 1; }
exec uvx -q --python ">=3.12" --from "$REPO" stem "$@"
