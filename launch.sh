#!/usr/bin/env bash
# launch.sh - Hull Resistance GUI on Linux/macOS (same options as launch.bat):
#   ./launch.sh | --doctor | --test | --cli <args> | --offline
# First run installs uv (if missing), a Python 3.12 if none is found, and every
# package into ./.venv; later runs only install what is missing.
set -euo pipefail
export PYTHONUTF8=1          # UTF-8 files and console everywhere (reports contain superscripts, arrows and minus signs)
cd "$(dirname "$0")"
EXTRAS="--all-extras"
MODE=gui
# a project inside a cloud-synced folder keeps its 1 GB environment outside it
if [ -z "${UV_PROJECT_ENVIRONMENT:-}" ] && printf "%s" "$PWD" | grep -qiE "OneDrive|Dropbox|Google Drive|iCloud"; then
    export UV_PROJECT_ENVIRONMENT="${XDG_DATA_HOME:-$HOME/.local/share}/hullres/.venv"
    echo "[launch] the project is in a synced folder: the Python environment is kept in $UV_PROJECT_ENVIRONMENT"
fi
SYNC_FLAGS=""
ARGS=()
while [ $# -gt 0 ]; do
    case "$1" in
        --offline) SYNC_FLAGS="--frozen --offline --no-index --find-links wheels" ;;
        --doctor)  MODE=doctor ;;
        --test)    MODE=test ;;
        --cli)     MODE=cli ;;
        *)         ARGS+=("$1") ;;
    esac
    shift
done
if ! command -v uv >/dev/null 2>&1; then
    if [ -x "$HOME/.local/bin/uv" ]; then
        export PATH="$HOME/.local/bin:$PATH"
    else
        echo "[launch] installing uv (one-time) ..."
        curl -LsSf https://astral.sh/uv/install.sh | sh
        export PATH="$HOME/.local/bin:$PATH"
    fi
fi
VENV="${UV_PROJECT_ENVIRONMENT:-.venv}"
PY="$VENV/bin/python"
MARKER="$VENV/.hullres_checked"
[ -d "$VENV" ] || echo "[launch] first run: creating .venv and installing all packages (a few minutes) ..."
# shellcheck disable=SC2086
uv sync $EXTRAS $SYNC_FLAGS
if [ ! -f "$MARKER" ]; then
    if "$PY" -m hullres_gui.doctor --quick; then
        touch "$MARKER"
    fi
fi
case "$MODE" in
    # --no-sync: a plain "uv run" would re-sync without the extras and remove them again
    doctor) exec uv run --no-sync hullres-doctor ;;
    test)   exec uv run --no-sync python tests/gui_driver.py ;;
    # ${ARGS[@]+"${ARGS[@]}"}: an empty array is an "unbound variable" under set -u in bash < 4.4
    cli)    exec uv run --no-sync hullres-run ${ARGS[@]+"${ARGS[@]}"} ;;
    *)      exec uv run --no-sync hullres-gui ${ARGS[@]+"${ARGS[@]}"} ;;
esac
