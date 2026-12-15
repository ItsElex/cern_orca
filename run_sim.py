#!/usr/bin/env python3
"""Launch the full 5-station Dynamixel Workbench simulation in MuJoCo Studio.

Usage:
  ~/Projects/orca/bin/python run_sim.py                   # Web viewer on http://127.0.0.1:8797
  ~/Projects/orca/bin/python run_sim.py --port 8799       # Custom port
  ~/Projects/orca/bin/python run_sim.py --native          # Native OpenGL window
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
DXL_DIR = HERE / 'workbench_dynamixel'


def check_vendored_assets() -> list[str]:
  missing: list[str] = []
  bottle_ok = any(
      (p / 'bottle_scene.py').exists() and (p / 'bottle_controller.py').exists()
      for p in (HERE / 'vendor' / 'orca-hand-bottle-cap', HERE.parent / 'orca-hand-bottle-cap')
  )
  if not bottle_ok:
    missing.append(
        'vendor/orca-hand-bottle-cap/ (needs bottle_scene.py & bottle_controller.py from orca-hand-bottle-cap)'
    )
  rj45_ok = any(
      (p / 'meshes').exists() and (p / 'textures').exists()
      for p in (
          HERE / 'vendor' / 'rj45_cad',
          HERE.parent / 'orca-hand-rj45-swap' / 'assets' / 'rj45_cad',
      )
  )
  if not rj45_ok:
    missing.append(
        'vendor/rj45_cad/ (needs meshes/ & textures/ from orca-hand-rj45-swap/assets/rj45_cad)'
    )
  return missing


def main() -> int:
  ap = argparse.ArgumentParser(description='Launch full 5-station Dynamixel Workbench MuJoCo simulation')
  ap.add_argument('--port', type=int, default=8797, help='Web Viewer port (default: 8797)')
  ap.add_argument('--native', action='store_true', help='Open native OpenGL window instead of Web Viewer')
  args = ap.parse_args()

  missing = check_vendored_assets()
  if missing:
    print('ERROR: Missing external simulation assets not yet vendored into this repo:', file=sys.stderr)
    for item in missing:
      print(f'  - {item}', file=sys.stderr)
    print(
        '\nCopy those two folders from your Windows PC into vendor/ (or git pull once pushed) and re-run.',
        file=sys.stderr,
    )
    return 1

  for p in (str(DXL_DIR), str(HERE)):
    if p not in sys.path:
      sys.path.insert(0, p)

  import config  # noqa: F401 - register workbench settings before cell loads
  from mujoco.studio import viewer
  from mujoco.studio.web import web_server

  bind = web_server.bind_public_socket
  web_server.bind_public_socket = lambda _host, port=0: bind('127.0.0.1', port)

  plugins = [str(DXL_DIR / 'sim_plugin.py'), str(DXL_DIR / 'viewer_plugin.py')]
  if args.native:
    sys.argv = [sys.argv[0], '--plugins', *plugins]
  else:
    sys.argv = [sys.argv[0], '--plugins', *plugins, '--gfx', 'web', '--port', str(args.port)]
    print(f'Starting 5-station Dynamixel Workbench at http://127.0.0.1:{args.port}/')
  viewer.main()
  return 0


if __name__ == '__main__':
  raise SystemExit(main())
