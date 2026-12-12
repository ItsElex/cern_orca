#!/usr/bin/env python3
"""Cross-platform installer that turns `ur5_gui.py` + `digital_twin.py` into a desktop application.

Supports:
  - Arch Linux / Linux (freedesktop `.desktop` app in Applications menu + `~/.local/bin/ur5-orca-control`)
  - Windows 10 / 11 (Start Menu & Desktop `.lnk` shortcuts + hidden-console `.pyw` standalone app launcher)

Usage:
  python3 install_app.py                                    # Auto-detect paths & install
  python3 install_app.py --ip 172.31.1.148                  # Set default UR5 CB3 IP
  python3 install_app.py --twin-python /path/to/mujoco/py   # Specify Python with mujoco-studio
  python3 install_app.py --uninstall                        # Remove installed app entry & launchers
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import platform
import shutil
import struct
import subprocess
import sys

REPO_DIR = Path(__file__).resolve().parent
APP_NAME = 'UR5 ORCA Control'
APP_ID = 'ur5-orca-control'

ICON_SVG = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 128 128">
  <defs>
    <linearGradient id="bg" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#142033"/>
      <stop offset="100%" stop-color="#0b111c"/>
    </linearGradient>
    <linearGradient id="arm" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#38bdf8"/>
      <stop offset="100%" stop-color="#2563eb"/>
    </linearGradient>
  </defs>
  <rect width="128" height="128" rx="26" fill="url(#bg)" stroke="#2c3e5a" stroke-width="4"/>
  <rect x="26" y="96" width="44" height="12" rx="5" fill="#475569"/>
  <path d="M48 96 L42 62 L74 36 L96 46" fill="none" stroke="url(#arm)" stroke-width="11" stroke-linecap="round" stroke-linejoin="round"/>
  <circle cx="48" cy="96" r="8" fill="#e2e8f0" stroke="#1e293b" stroke-width="3"/>
  <circle cx="42" cy="62" r="8" fill="#e2e8f0" stroke="#1e293b" stroke-width="3"/>
  <circle cx="74" cy="36" r="8" fill="#e2e8f0" stroke="#1e293b" stroke-width="3"/>
  <circle cx="96" cy="46" r="7" fill="#38d97c" stroke="#0f172a" stroke-width="2.5"/>
  <path d="M101 41 L110 34 M103 47 L113 46 M101 52 L109 58" stroke="#38d97c" stroke-width="3.5" stroke-linecap="round"/>
  <text x="86" y="107" fill="#94a3b8" font-family="sans-serif" font-size="14" font-weight="700" text-anchor="middle">UR5</text>
</svg>
"""


def _has_mujoco_studio(py_exe: Path) -> bool:
  if not py_exe.exists():
    return False
  try:
    r = subprocess.run(
        [str(py_exe), '-c', 'import mujoco, mujoco.studio'],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        timeout=8,
    )
    return r.returncode == 0
  except Exception:
    return False


def detect_twin_python(explicit: str | None) -> Path:
  if explicit:
    # Keep symlink path intact (do NOT .resolve() — venvs rely on their symlink path to find pyvenv.cfg!)
    return Path(os.path.abspath(os.path.expanduser(explicit)))

  is_win = platform.system() == 'Windows'
  rel_py = Path('Scripts/python.exe') if is_win else Path('bin/python')
  home = Path.home()

  candidates: list[Path] = [
      Path(sys.executable),
      REPO_DIR / '.venv' / rel_py,
      REPO_DIR / 'venv' / rel_py,
      home / 'Projects' / 'ORCA' / 'orca' / rel_py,
      home / 'orca' / rel_py,
  ]
  for env_var in ('VIRTUAL_ENV', 'CONDA_PREFIX'):
    val = os.environ.get(env_var)
    if val:
      candidates.append(Path(val) / (Path('python.exe') if (is_win and env_var == 'CONDA_PREFIX') else rel_py))

  seen: set[str] = set()
  for c in candidates:
    key = str(c)
    if key in seen:
      continue
    seen.add(key)
    if _has_mujoco_studio(c):
      return Path(os.path.abspath(str(c)))

  print('[WARN] Could not find a Python env with `mujoco.studio`; defaulting twin Python to current interpreter.')
  return Path(os.path.abspath(sys.executable))


def _generate_ico_bytes(size: int = 64) -> bytes:
  """Generate a crisp 64x64 32-bit BGRA Windows .ico icon using stdlib only (no Pillow needed)."""
  pixels = bytearray(size * size * 4)

  def put_px(x: int, y: int, r: int, g: int, b: int, a: int = 255) -> None:
    if 0 <= x < size and 0 <= y < size:
      # BMP inside ICO is bottom-up
      idx = ((size - 1 - y) * size + x) * 4
      pixels[idx:idx + 4] = bytes((b, g, r, a))

  def fill_circle(cx: float, cy: float, rad: float, r: int, g: int, b: int) -> None:
    r2 = rad * rad
    for y in range(max(0, int(cy - rad - 1)), min(size, int(cy + rad + 2))):
      for x in range(max(0, int(cx - rad - 1)), min(size, int(cx + rad + 2))):
        if (x - cx) ** 2 + (y - cy) ** 2 <= r2:
          put_px(x, y, r, g, b)

  def draw_seg(x0: float, y0: float, x1: float, y1: float, rad: float, r: int, g: int, b: int) -> None:
    steps = max(1, int(((x1 - x0) ** 2 + (y1 - y0) ** 2) ** 0.5 * 2))
    for i in range(steps + 1):
      t = i / steps
      fill_circle(x0 + t * (x1 - x0), y0 + t * (y1 - y0), rad, r, g, b)

  # Rounded dark navy tile
  corner = size * 0.20
  for y in range(size):
    for x in range(size):
      dx = max(corner - x, 0.0, x - (size - 1 - corner))
      dy = max(corner - y, 0.0, y - (size - 1 - corner))
      if dx * dx + dy * dy <= corner * corner:
        # Subtle gradient
        t = (x + y) / (2.0 * size)
        put_px(x, y, int(20 - 9 * t), int(32 - 15 * t), int(51 - 23 * t), 255)

  s = size / 128.0
  # Pedestal
  for y in range(int(96 * s), int(108 * s)):
    for x in range(int(26 * s), int(70 * s)):
      put_px(x, y, 71, 85, 105)
  # Blue UR5 arm segments
  draw_seg(48 * s, 96 * s, 42 * s, 62 * s, 5.5 * s, 56, 189, 248)
  draw_seg(42 * s, 62 * s, 74 * s, 36 * s, 5.5 * s, 37, 130, 246)
  draw_seg(74 * s, 36 * s, 96 * s, 46 * s, 5.0 * s, 56, 189, 248)
  # White joints
  for jx, jy in ((48, 96), (42, 62), (74, 36)):
    fill_circle(jx * s, jy * s, 7.5 * s, 30, 41, 59)
    fill_circle(jx * s, jy * s, 5.5 * s, 226, 232, 240)
  # Green ORCA Hand
  fill_circle(96 * s, 46 * s, 7.0 * s, 56, 217, 124)
  draw_seg(101 * s, 41 * s, 111 * s, 34 * s, 2.0 * s, 56, 217, 124)
  draw_seg(103 * s, 47 * s, 114 * s, 46 * s, 2.0 * s, 56, 217, 124)
  draw_seg(101 * s, 52 * s, 110 * s, 59 * s, 2.0 * s, 56, 217, 124)

  # ICO header + DIB (BITMAPINFOHEADER) + XOR pixels + AND mask (all 0s)
  and_mask = bytes(((size + 31) // 32) * 4 * size)
  dib_hdr = struct.pack('<IiiHHIIiiII', 40, size, size * 2, 1, 32, 0, len(pixels) + len(and_mask), 0, 0, 0, 0)
  img_data = dib_hdr + bytes(pixels) + and_mask
  ico_hdr = struct.pack('<HHH', 0, 1, 1)
  entry = struct.pack('<BBBBHHII', size if size < 256 else 0, size if size < 256 else 0, 0, 0, 1, 32, len(img_data), 6 + 16)
  return ico_hdr + entry + img_data


# ---------------------------------------------------------------------------
# Linux (Arch / CachyOS / freedesktop) Installer
# ---------------------------------------------------------------------------
def install_linux(twin_py: Path, gui_py: Path, ur5_ip: str, twin_port: int, gui_port: int) -> None:
  home = Path.home()
  bin_dir = home / '.local' / 'bin'
  app_dir = home / '.local' / 'share' / 'applications'
  icon_dir = home / '.local' / 'share' / 'icons' / 'hicolor' / 'scalable' / 'apps'
  for d in (bin_dir, app_dir, icon_dir):
    d.mkdir(parents=True, exist_ok=True)

  launcher_path = bin_dir / APP_ID
  icon_path = icon_dir / f'{APP_ID}.svg'
  desktop_path = app_dir / f'{APP_ID}.desktop'

  icon_path.write_text(ICON_SVG, encoding='utf-8')

  launcher_script = f"""#!/usr/bin/env bash
set -euo pipefail

REPO="{REPO_DIR}"
TWIN_PY="{twin_py}"
GUI_PY="{gui_py}"
CACHE_DIR="${{XDG_CACHE_HOME:-$HOME/.cache}}/{APP_ID}"
mkdir -p "$CACHE_DIR"

TWIN_PORT={twin_port}
GUI_PORT={gui_port}
UR5_IP="${{UR5_IP:-{ur5_ip}}}"

TWIN_PID=""
GUI_PID=""

port_open() {{
  "$GUI_PY" -c "import socket,sys; s=socket.socket(); s.settimeout(0.2); sys.exit(0 if s.connect_ex(('127.0.0.1', int(sys.argv[1])))==0 else 1)" "$1" 2>/dev/null
}}

wait_for_port() {{
  local port="$1" tries=60
  while (( tries-- > 0 )); do
    if port_open "$port"; then return 0; fi
    sleep 0.25
  done
  return 1
}}

cleanup() {{
  [[ -n "$GUI_PID" ]] && kill "$GUI_PID" 2>/dev/null || true
  [[ -n "$TWIN_PID" ]] && kill "$TWIN_PID" 2>/dev/null || true
}}
trap cleanup EXIT INT TERM

if ! port_open "$TWIN_PORT"; then
  "$TWIN_PY" "$REPO/digital_twin.py" --ip "$UR5_IP" --port "$TWIN_PORT" \\
    >"$CACHE_DIR/digital_twin.log" 2>&1 &
  TWIN_PID=$!
fi

if ! port_open "$GUI_PORT"; then
  "$GUI_PY" "$REPO/ur5_gui.py" --ip "$UR5_IP" --port "$GUI_PORT" \\
    --twin-url "http://127.0.0.1:${{TWIN_PORT}}/" \\
    >"$CACHE_DIR/ur5_gui.log" 2>&1 &
  GUI_PID=$!
fi

wait_for_port "$GUI_PORT" || true
wait_for_port "$TWIN_PORT" || true

APP_URL="http://127.0.0.1:${{GUI_PORT}}/"
PROFILE_DIR="$CACHE_DIR/app-profile"

for browser in vivaldi chromium google-chrome-stable google-chrome brave microsoft-edge-stable; do
  if command -v "$browser" >/dev/null 2>&1; then
    "$browser" \\
      --app="$APP_URL" \\
      --user-data-dir="$PROFILE_DIR" \\
      --class={APP_ID} \\
      --ozone-platform-hint=auto \\
      --window-size=1520,920 \\
      >"$CACHE_DIR/window.log" 2>&1
    exit 0
  fi
done

trap - EXIT
xdg-open "$APP_URL"
"""
  launcher_path.write_text(launcher_script, encoding='utf-8')
  launcher_path.chmod(0o755)

  desktop_entry = f"""[Desktop Entry]
Type=Application
Name={APP_NAME}
GenericName=UR5 CB3 & ORCA Hand Control Panel
Comment=Live UR5 CB3 joint monitor, slow waypoint runner, and 3D MuJoCo Digital Twin
Exec={launcher_path}
Icon={icon_path}
Terminal=false
StartupWMClass={APP_ID}
Categories=Science;Engineering;Robotics;
Keywords=UR5;ORCA;Robot;MuJoCo;CRF;Twin;
"""
  desktop_path.write_text(desktop_entry, encoding='utf-8')

  if shutil.which('update-desktop-database'):
    subprocess.run(['update-desktop-database', str(app_dir)], check=False)

  print(f'[Linux] Installed "{APP_NAME}" successfully!')
  print(f'  Launcher : {launcher_path}')
  print(f'  Desktop  : {desktop_path}')
  print(f'  Icon     : {icon_path}')
  print(f'  Twin Py  : {twin_py}')
  print(f'  GUI Py   : {gui_py}')


def uninstall_linux() -> None:
  home = Path.home()
  targets = [
      home / '.local' / 'bin' / APP_ID,
      home / '.local' / 'share' / 'applications' / f'{APP_ID}.desktop',
      home / '.local' / 'share' / 'icons' / 'hicolor' / 'scalable' / 'apps' / f'{APP_ID}.svg',
  ]
  for p in targets:
    if p.exists():
      p.unlink()
      print(f'Removed: {p}')
  if shutil.which('update-desktop-database'):
    subprocess.run(['update-desktop-database', str(home / '.local' / 'share' / 'applications')], check=False)
  print('[Linux] Uninstalled.')


# ---------------------------------------------------------------------------
# Windows 10/11 Installer
# ---------------------------------------------------------------------------
def _windows_launcher_source(twin_py: Path, gui_py: Path, ur5_ip: str, twin_port: int, gui_port: int) -> str:
  return f"""# Auto-generated standalone Windows desktop launcher for {APP_NAME} (no console window)
from __future__ import annotations

import os
from pathlib import Path
import shutil
import socket
import subprocess
import time
import webbrowser

REPO = Path(r"{REPO_DIR}")
TWIN_PY = Path(r"{twin_py}")
GUI_PY = Path(r"{gui_py}")
TWIN_PORT = {twin_port}
GUI_PORT = {gui_port}
UR5_IP = os.environ.get("UR5_IP", "{ur5_ip}")

APP_DATA = Path(os.environ.get("LOCALAPPDATA", str(Path.home()))) / "UR5OrcaControl"
LOG_DIR = APP_DATA / "logs"
PROFILE_DIR = APP_DATA / "app-profile"
LOG_DIR.mkdir(parents=True, exist_ok=True)

CREATE_NO_WINDOW = 0x08000000


def port_open(port: int) -> bool:
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=0.25):
            return True
    except OSError:
        return False


def wait_for_port(port: int, timeout_s: float = 15.0) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if port_open(port):
            return True
        time.sleep(0.25)
    return False


def find_app_browser() -> str | None:
    prog = [
        os.environ.get("PROGRAMFILES(X86)", r"C:\\Program Files (x86)"),
        os.environ.get("PROGRAMFILES", r"C:\\Program Files"),
        os.environ.get("LOCALAPPDATA", ""),
    ]
    candidates = [
        ("Microsoft", "Edge", "Application", "msedge.exe"),
        ("Google", "Chrome", "Application", "chrome.exe"),
        ("Vivaldi", "Application", "vivaldi.exe"),
        ("BraveSoftware", "Brave-Browser", "Application", "brave.exe"),
    ]
    for base in prog:
        if not base:
            continue
        for parts in candidates:
            p = Path(base).joinpath(*parts)
            if p.exists():
                return str(p)
    for exe in ("msedge.exe", "chrome.exe", "vivaldi.exe", "brave.exe"):
        found = shutil.which(exe)
        if found:
            return found
    return None


def main() -> None:
    spawned: list[subprocess.Popen] = []
    twin_log = None
    gui_log = None
    try:
        if not port_open(TWIN_PORT):
            twin_log = open(LOG_DIR / "digital_twin.log", "w", encoding="utf-8")
            spawned.append(
                subprocess.Popen(
                    [str(TWIN_PY), str(REPO / "digital_twin.py"), "--ip", UR5_IP, "--port", str(TWIN_PORT)],
                    cwd=str(REPO),
                    stdout=twin_log,
                    stderr=subprocess.STDOUT,
                    creationflags=CREATE_NO_WINDOW,
                )
            )

        if not port_open(GUI_PORT):
            gui_log = open(LOG_DIR / "ur5_gui.log", "w", encoding="utf-8")
            spawned.append(
                subprocess.Popen(
                    [
                        str(GUI_PY), str(REPO / "ur5_gui.py"),
                        "--ip", UR5_IP, "--port", str(GUI_PORT),
                        "--twin-url", f"http://127.0.0.1:{{TWIN_PORT}}/",
                    ],
                    cwd=str(REPO),
                    stdout=gui_log,
                    stderr=subprocess.STDOUT,
                    creationflags=CREATE_NO_WINDOW,
                )
            )

        wait_for_port(GUI_PORT, 15.0)
        wait_for_port(TWIN_PORT, 15.0)

        url = f"http://127.0.0.1:{{GUI_PORT}}/"
        browser = find_app_browser()
        if browser:
            subprocess.run(
                [
                    browser,
                    f"--app={{url}}",
                    f"--user-data-dir={{PROFILE_DIR}}",
                    "--window-size=1520,920",
                ],
                check=False,
            )
        else:
            webbrowser.open(url)
            spawned.clear()  # Keep background servers alive for default browser tab
    finally:
        for proc in spawned:
            try:
                proc.terminate()
                proc.wait(timeout=2.0)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
        for f in (twin_log, gui_log):
            if f is not None:
                try:
                    f.close()
                except Exception:
                    pass


if __name__ == "__main__":
    main()
"""


def _create_windows_shortcut(lnk_path: Path, target: Path, arguments: str, workdir: Path, icon_path: Path) -> None:
  def esc(s: str) -> str:
    return s.replace("'", "''")

  ps = (
      "$ws = New-Object -ComObject WScript.Shell; "
      f"$sc = $ws.CreateShortcut('{esc(str(lnk_path))}'); "
      f"$sc.TargetPath = '{esc(str(target))}'; "
      f"$sc.Arguments = '{esc(arguments)}'; "
      f"$sc.WorkingDirectory = '{esc(str(workdir))}'; "
      f"$sc.IconLocation = '{esc(str(icon_path))},0'; "
      f"$sc.Description = 'Live UR5 CB3 Control Panel and 3D MuJoCo Digital Twin'; "
      "$sc.Save()"
  )
  subprocess.run(['powershell', '-NoProfile', '-ExecutionPolicy', 'Bypass', '-Command', ps], check=True)


def install_windows(twin_py: Path, gui_py: Path, ur5_ip: str, twin_port: int, gui_port: int) -> None:
  app_data = Path(os.environ.get('LOCALAPPDATA', str(Path.home()))) / 'UR5OrcaControl'
  app_data.mkdir(parents=True, exist_ok=True)

  launcher_pyw = app_data / 'launch_ur5_orca.pyw'
  icon_path = app_data / f'{APP_ID}.ico'

  launcher_pyw.write_text(_windows_launcher_source(twin_py, gui_py, ur5_ip, twin_port, gui_port), encoding='utf-8')
  icon_path.write_bytes(_generate_ico_bytes(64))

  # Prefer pythonw.exe (no console flash) next to gui_py
  pythonw = gui_py.with_name('pythonw.exe')
  target_exe = pythonw if pythonw.exists() else gui_py

  start_menu = Path(os.environ.get('APPDATA', str(Path.home()))) / 'Microsoft' / 'Windows' / 'Start Menu' / 'Programs'
  desktop = Path.home() / 'Desktop'
  created: list[Path] = []
  for folder in (start_menu, desktop):
    if folder.exists():
      lnk = folder / f'{APP_NAME}.lnk'
      _create_windows_shortcut(lnk, target_exe, f'"{launcher_pyw}"', REPO_DIR, icon_path)
      created.append(lnk)

  print(f'[Windows] Installed "{APP_NAME}" successfully!')
  print(f'  Launcher : {launcher_pyw}')
  print(f'  Icon     : {icon_path}')
  for lnk in created:
    print(f'  Shortcut : {lnk}')
  print(f'  Twin Py  : {twin_py}')
  print(f'  GUI Py   : {gui_py}')


def uninstall_windows() -> None:
  start_menu = Path(os.environ.get('APPDATA', str(Path.home()))) / 'Microsoft' / 'Windows' / 'Start Menu' / 'Programs'
  desktop = Path.home() / 'Desktop'
  app_data = Path(os.environ.get('LOCALAPPDATA', str(Path.home()))) / 'UR5OrcaControl'
  for lnk in (start_menu / f'{APP_NAME}.lnk', desktop / f'{APP_NAME}.lnk'):
    if lnk.exists():
      lnk.unlink()
      print(f'Removed: {lnk}')
  if app_data.exists():
    shutil.rmtree(app_data, ignore_errors=True)
    print(f'Removed: {app_data}')
  print('[Windows] Uninstalled.')


def main() -> int:
  ap = argparse.ArgumentParser(description=f'Install {APP_NAME} as a native desktop application (Linux & Windows)')
  ap.add_argument('--ip', default='172.31.1.148', help='Default UR5 CB3 IP address (default: 172.31.1.148)')
  ap.add_argument('--twin-port', type=int, default=8797, help='MuJoCo Digital Twin port (default: 8797)')
  ap.add_argument('--gui-port', type=int, default=8798, help='Control Panel GUI port (default: 8798)')
  ap.add_argument('--twin-python', default=None, help='Path to Python executable with mujoco-studio installed')
  ap.add_argument('--uninstall', action='store_true', help='Uninstall the desktop application entry')
  args = ap.parse_args()

  sys_name = platform.system()
  if args.uninstall:
    if sys_name == 'Windows':
      uninstall_windows()
    elif sys_name == 'Linux':
      uninstall_linux()
    else:
      print(f'Unsupported OS: {sys_name}')
      return 1
    return 0

  gui_py = Path(os.path.abspath(sys.executable))
  twin_py = detect_twin_python(args.twin_python)

  if sys_name == 'Windows':
    install_windows(twin_py, gui_py, args.ip, args.twin_port, args.gui_port)
  elif sys_name == 'Linux':
    install_linux(twin_py, gui_py, args.ip, args.twin_port, args.gui_port)
  else:
    print(f'Unsupported OS: {sys_name}')
    return 1
  return 0


if __name__ == '__main__':
  sys.exit(main())
