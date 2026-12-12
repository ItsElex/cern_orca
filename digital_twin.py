#!/usr/bin/env python3
"""Launch the UR5 CB3 + ORCA Hand v2 Real-Time Digital Twin in MuJoCo Studio (clean Dark Mode).

Usage:
  python digital_twin.py                           # Web Viewer @ http://127.0.0.1:8797 (API :8799)
  python digital_twin.py --sim-only                # Offline MuJoCo-only simulation mode (no UR5 needed)
  python digital_twin.py --ip 172.31.1.148         # Custom UR5 IP
  python digital_twin.py --native                  # Native OpenGL desktop window
  python digital_twin.py --orca                    # Also stream live orca_core hand joints
"""
import argparse
import os
import sys

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)

ap = argparse.ArgumentParser(description='Launch UR5 + ORCA Hand Real-Time Digital Twin')
ap.add_argument('--ip', default='172.31.1.148', help='UR5 CB3 IP address (default: 172.31.1.148)')
ap.add_argument('--port', type=int, default=8797, help='Web Viewer port (default: 8797)')
ap.add_argument('--api-port', type=int, default=8799, help='Local JSON control API port (default: 8799)')
ap.add_argument('--sim-only', action='store_true', help='Start in offline MuJoCo simulation mode (no UR5 connection)')
ap.add_argument('--native', action='store_true', help='Use native OpenGL window instead of Web Viewer')
ap.add_argument('--orca', action='store_true', help='Also connect read-only to live ORCA Hand via orca_core')
args = ap.parse_args()

os.environ['DIGITAL_TWIN_UR5_IP'] = args.ip
os.environ['DIGITAL_TWIN_API_PORT'] = str(args.api_port)
os.environ['DIGITAL_TWIN_SIM_ONLY'] = '1' if args.sim_only else '0'
os.environ['DIGITAL_TWIN_ORCA_LIVE'] = '1' if args.orca else '0'

import config  # noqa: E402
from mujoco.studio import app as studio_app  # noqa: E402
from mujoco.studio import launch_passive, messages, plugin, ux, viewer_protocol  # noqa: E402
from mujoco.studio.app import plugins as app_plugins  # noqa: E402
from mujoco.studio.web import web_server  # noqa: E402

bind = web_server.bind_public_socket
web_server.bind_public_socket = lambda _host, port=0: bind('127.0.0.1', port)


class CleanDarkApp(studio_app.App):
  """MuJoCo Studio App forced into Dark Mode with all side panels closed by default."""

  def __init__(self) -> None:
    super().__init__(
        config=app_plugins.Config(
            show_info=False,
            show_profiler=False,
            show_console=False,
            show_options=False,
            show_toolbar=False,
            show_view_gizmo=False,
            show_status_bar=False,
            show_inspector=False,
        )
    )
    self.theme = ux.GuiTheme.DARK

  @messages.handler(priority=messages.Priority.CRITICAL)
  def _on_viewer_init(self, event: plugin.ViewerInitEvent) -> None:
    super()._on_viewer_init(event)
    self.theme = ux.GuiTheme.DARK
    ux.setup_theme(ux.GuiTheme.DARK)
    ux.save_settings(ux.GuiTheme.DARK)


if __name__ == '__main__':
  plugin_path = os.path.join(here, 'digital_twin_plugin.py')
  user_plugins = plugin.load_plugins([plugin_path])
  vcfg = viewer_protocol.ViewerConfig(
      width=1280,
      height=860,
      gfx='opengl' if args.native else 'web',
      http_port=0 if args.native else args.port,
  )
  launch_passive.run(
      vcfg,
      model_path='',
      plugins=[
          CleanDarkApp(),
          *studio_app.SIM_PLUGINS,
          *user_plugins,
      ],
  )
