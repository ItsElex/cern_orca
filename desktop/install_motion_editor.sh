#!/usr/bin/env bash
# Install a user-local Linux launcher for the offline motion editor.
set -eu
root="$(cd "$(dirname "$0")/.." && pwd)"
python="${ORCA_PYTHON:-$HOME/Projects/ORCA/orca/bin/python}"
data="${XDG_DATA_HOME:-$HOME/.local/share}"
id=orca-motion-editor
launcher="$HOME/.local/bin/$id"
icon="$data/icons/hicolor/scalable/apps/$id.svg"
entry="$data/applications/$id.desktop"
"$python" -B -c 'import mujoco, numpy'
mkdir -p "$(dirname "$launcher")" "$(dirname "$entry")" "$(dirname "$icon")"
install -m 644 "$root/desktop/$id.svg" "$icon"
{
  echo '#!/usr/bin/env bash'
  printf 'root=%q\npython=%q\n' "$root" "$python"
  cat <<'LAUNCH'
url=http://127.0.0.1:8808/
ready() {
  curl --noproxy '*' -fs --max-time 1 "$url" | grep -q 'ORCA · Motion editor'
}
if ! ready; then
  systemd-run --user --collect --unit=orca-motion-editor --working-directory="$root" \
    "$python" -B "$root/motion_editor.py" --no-browser
  for ((i=0;i<100;i++)); do
    ready && break
    sleep .2
  done
  if ! ready; then
    notify-send 'ORCA Motion Editor' 'Could not start the editor on port 8808. Check journalctl --user -u orca-motion-editor.'
    exit 1
  fi
fi
for browser in vivaldi chromium google-chrome-stable google-chrome brave; do
  if command -v "$browser" >/dev/null; then
    exec "$browser" --app="$url" --class=orca-motion-editor --name=orca-motion-editor \
      --user-data-dir="${XDG_DATA_HOME:-$HOME/.local/share}/orca-motion-editor/browser" \
      --no-first-run --no-default-browser-check
  fi
done
exec xdg-open "$url"
LAUNCH
} > "$launcher"
chmod 755 "$launcher"
cat > "$entry" <<ENTRY
[Desktop Entry]
Type=Application
Name=ORCA Motion Editor
GenericName=Robot waypoint editor
Comment=Edit and simulate UR5 and ORCA Hand trajectories offline
Exec="$launcher"
Icon=$icon
Terminal=false
StartupWMClass=vivaldi-127.0.0.1__-Default
Categories=Science;Engineering;
Keywords=UR5;ORCA;Hand;Robot;MuJoCo;Motion;Waypoint;CERN;Simulation;
ENTRY
desktop-file-validate "$entry"
update-desktop-database "$data/applications"
echo "Installed $entry"
