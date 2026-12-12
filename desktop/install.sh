#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

mkdir -p "$HOME/.local/bin" \
         "$HOME/.local/share/applications" \
         "$HOME/.local/share/icons/hicolor/scalable/apps"

install -m 755 "$HERE/ur5-orca-control" "$HOME/.local/bin/ur5-orca-control"
install -m 644 "$HERE/ur5-orca-control.svg" "$HOME/.local/share/icons/hicolor/scalable/apps/ur5-orca-control.svg"
install -m 644 "$HERE/ur5-orca-control.desktop" "$HOME/.local/share/applications/ur5-orca-control.desktop"

if command -v update-desktop-database >/dev/null 2>&1; then
  update-desktop-database "$HOME/.local/share/applications"
fi
echo "Installed 'UR5 ORCA Control' into Applications."
