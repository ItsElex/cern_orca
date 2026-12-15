#!/usr/bin/env bash
# Run as the desktop user. Never launches the live twin or a robot client.
set -euo pipefail
cd "$(dirname "$0")/.."
envdir="$HOME/Projects/ORCA/orca"
python="${ORCA_BOOTSTRAP_PYTHON:-python3.12}"
"$python" -c 'import sys, platform; assert sys.version_info[:2] == (3,12) and platform.machine() == "x86_64"'
if [[ -e "$envdir" && ! -f "$envdir/.cern-orca-ubuntu" ]]; then
  echo "Existing environment at $envdir. Leaving it unchanged." >&2
  exit 1
fi
if [[ ! -f "$envdir/.cern-orca-ubuntu" ]]; then
  "$python" -m venv "$envdir"
  touch "$envdir/.cern-orca-ubuntu"
fi
py="$envdir/bin/python"
args=()
if [[ -n "${ORCA_WHEELS:-}" ]]; then
  args=(--no-index --find-links "$ORCA_WHEELS")
fi
"$py" -m pip install "${args[@]}" -r migration/requirements.txt
"$py" -m pip check
"$py" -B -c 'from mujoco.studio import app; from workbench_dynamixel import sim_plugin, viewer_plugin'
"$py" -B -m unittest tests.test_motion_editor tests.test_rj45 tests.test_bottle
ORCA_PYTHON="$py" bash desktop/install_motion_editor.sh
echo "Ready. Search Applications for ORCA Motion Editor."
