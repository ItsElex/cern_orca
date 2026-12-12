"""Real-time MuJoCo Studio Digital Twin + Simulation Replay for UR5 CB3 + ORCA Hand v2 + 4-Station Workbench.

Works BOTH:
  - Live Hardware Mode: streams 125 Hz joint angles from physical UR5 CB3 (TCP port 30003, read-only)
  - Offline Sim-Only Mode: replays full Arm + 17-DOF ORCA Hand `waypoints_*.json` with zero hardware needed

Exposes a tiny localhost JSON control API (default port 8799) so `ur5_gui.py` can switch
Live/Sim modes, launch/stop task replays, change speed, jump cameras, and reload waypoints/model.
"""
from __future__ import annotations

import dataclasses
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import os
from pathlib import Path
import queue
import socket
import struct
import sys
import threading
import time
from typing import Any

import mujoco
import numpy as np
from mujoco.studio import messages, plugin

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
  sys.path.insert(0, str(HERE))

import config as cfg  # noqa: E402
import bench  # noqa: E402
import look  # noqa: E402

G = mujoco.mjtGeom

UR5_IP_DEFAULT = os.environ.get('DIGITAL_TWIN_UR5_IP', '172.31.1.148')
UR5_RT_PORT = 30003
USE_ORCA_LIVE = os.environ.get('DIGITAL_TWIN_ORCA_LIVE', '0') == '1'
SIM_ONLY = os.environ.get('DIGITAL_TWIN_SIM_ONLY', '0') == '1'
TWIN_API_PORT = int(os.environ.get('DIGITAL_TWIN_API_PORT', '8799'))

ROBOT_MODES = {
    -1: 'NO_CTRL', 0: 'DISCONN', 1: 'CONFIRM', 2: 'BOOTING',
    3: 'POWER_OFF', 4: 'POWER_ON', 5: 'IDLE', 6: 'BACKDRIVE',
    7: 'RUNNING', 8: 'FW_UPDATE',
}
SAFETY_MODES = {
    1: 'NORMAL', 2: 'REDUCED', 3: 'PROT_STOP', 4: 'RECOVERY',
    5: 'SAFEGUARD', 6: 'SYS_ESTOP', 7: 'ROBOT_ESTOP', 8: 'VIOLATION', 9: 'FAULT',
}

# Exact station coordinates from cern_orca
ROTARY_XY = bench.cell.ROTARY_XY
BOTTLE_Z = bench.T + bench.cell.ROTARY_H + 0.060
DRILL_XY = np.array([0.22, 0.30])
DRILL_Z = bench.T + 0.001
RJ45_XY = np.array([-0.04, 0.27])

SIM_TASKS: list[tuple[str, str, str]] = [
    ('cut', '1. Cable Cut', 'waypoints_cut.json'),
    ('screw', '2. Screwdriver', 'waypoints_screw.json'),
    ('bottle', '3. Bottle Cap', 'waypoints_bottle.json'),
    ('drill', '4. DeWalt Drill', 'waypoints_drill.json'),
    ('rj45', '5. RJ45 Switch', 'waypoints_rj45.json'),
    ('thumbs_up', '6. Thumbs Up', 'waypoints_thumbs_up.json'),
]

CAM_PRESETS: dict[str, tuple[list[float], float, float, float]] = {
    'Wide': ([0.34, 0.08, bench.T + 0.16], 1.25, 310.0, -24.0),
    'Cut': ([*cfg.WIRE_XY, bench.T + cfg.PLATE[2] + cfg.RISER + 0.06], 0.38, 244.0, -18.0),
    'Screw': ([*cfg.BOLT_XY, bench.T + 0.15], 0.38, 420.0, -14.0),
    'Bottle': ([float(ROTARY_XY[0]), float(ROTARY_XY[1]), BOTTLE_Z + 0.06], 0.45, 290.0, -18.0),
    'Drill': ([float(DRILL_XY[0]), float(DRILL_XY[1]), DRILL_Z + 0.14], 0.52, 225.0, -16.0),
    'Thumbs Up': ([0.16, 0.04, bench.T + 0.34], 0.55, 315.0, -10.0),
}

THUMBS_UP_HAND: dict[str, float] = {
    'wrist': 0.0,
    'thumb_cmc': -0.25, 'thumb_abd': 0.45, 'thumb_mcp': -0.10, 'thumb_dip': -0.10,
    'index_abd': 0.0, 'index_mcp': 1.55, 'index_pip': 1.65,
    'middle_abd': 0.0, 'middle_mcp': 1.55, 'middle_pip': 1.65,
    'ring_abd': 0.0, 'ring_mcp': 1.55, 'ring_pip': 1.65,
    'pinky_abd': 0.0, 'pinky_mcp': 1.55, 'pinky_pip': 1.65,
}


# ---------------------------------------------------------------------------
# Self-contained 4-station (+ RJ45 clearance) Workbench Cell
# ---------------------------------------------------------------------------
def _add_bottle_station(spec: mujoco.MjSpec) -> None:
  spec.add_material(name='dt_bottle_alu', rgba=[0.78, 0.82, 0.87, 1.0], metallic=0.75, roughness=0.35)
  spec.add_material(name='dt_bottle_band', rgba=[0.99, 0.44, 0.05, 1.0], metallic=0.12, roughness=0.38)
  spec.add_material(name='dt_bottle_cap', rgba=[0.14, 0.17, 0.22, 1.0], metallic=0.20, roughness=0.40)
  spec.add_material(name='dt_bottle_puck', rgba=[0.20, 0.26, 0.30, 1.0], metallic=0.25, roughness=0.50)

  spec.worldbody.add_geom(
      name='dt_bottle_support', type=G.mjGEOM_CYLINDER,
      pos=[float(ROTARY_XY[0]), float(ROTARY_XY[1]), BOTTLE_Z - 0.030],
      size=[0.031, 0.030, 0.0], material='dt_bottle_puck',
      group=2, contype=0, conaffinity=0,
  )
  body = spec.worldbody.add_body(
      name='dt_bottle_station',
      pos=[float(ROTARY_XY[0]), float(ROTARY_XY[1]), BOTTLE_Z],
  )
  vis = dict(group=2, contype=0, conaffinity=0, mass=0.0)
  body.add_geom(name='dt_canister_vis', type=G.mjGEOM_CYLINDER, pos=[0, 0, 0.036], size=[0.0253, 0.036, 0.0], material='dt_bottle_alu', **vis)
  body.add_geom(name='dt_canister_band', type=G.mjGEOM_CYLINDER, pos=[0, 0, 0.052], size=[0.0256, 0.007, 0.0], material='dt_bottle_band', **vis)
  body.add_geom(name='dt_canister_neck', type=G.mjGEOM_CYLINDER, pos=[0, 0, 0.080], size=[0.0175, 0.009, 0.0], material='dt_bottle_alu', **vis)
  body.add_geom(name='dt_cap_vis', type=G.mjGEOM_CYLINDER, pos=[0, 0, 0.095], size=[0.0205, 0.0105, 0.0], material='dt_bottle_cap', **vis)


def _add_drill_station(spec: mujoco.MjSpec) -> None:
  mesh_dir = HERE / 'meshes'
  if not (mesh_dir / 'dewalt_body.obj').exists():
    return

  mats = {
      'dewalt_yellow': ([0.97, 0.76, 0.04, 1.0], 0.10, 0.34),
      'dewalt_black': ([0.11, 0.12, 0.13, 1.0], 0.08, 0.55),
      'dewalt_charcoal': ([0.20, 0.21, 0.23, 1.0], 0.35, 0.42),
      'dewalt_steel': ([0.72, 0.75, 0.79, 1.0], 0.82, 0.28),
      'dewalt_trigger_mat': ([0.14, 0.15, 0.17, 1.0], 0.06, 0.48),
      'dock_body': ([0.17, 0.19, 0.22, 1.0], 0.12, 0.48),
  }
  for name, (rgba, metallic, roughness) in mats.items():
    spec.add_material(name=name, rgba=rgba, metallic=metallic, roughness=roughness)

  vis_parts = [
      ('dewalt_body', 'dewalt_yellow'),
      ('dewalt_batt_bot', 'dewalt_yellow'),
      ('dewalt_batt_top', 'dewalt_black'),
      ('dewalt_collar', 'dewalt_charcoal'),
      ('dewalt_flange', 'dewalt_steel'),
      ('dewalt_chuck', 'dewalt_charcoal'),
  ]
  for mname, _ in vis_parts:
    spec.add_mesh(name=mname, file=str(mesh_dir / f'{mname}.obj'))
  if (mesh_dir / 'dewalt_trigger.obj').exists():
    spec.add_mesh(name='dewalt_trigger', file=str(mesh_dir / 'dewalt_trigger.obj'))

  drill = spec.worldbody.add_body(name='dt_dewalt_drill', pos=[float(DRILL_XY[0]), float(DRILL_XY[1]), DRILL_Z])
  vis = dict(group=2, contype=0, conaffinity=0, mass=0.0)
  for mname, mat in vis_parts:
    drill.add_geom(name=f'dt_{mname}_vis', type=G.mjGEOM_MESH, meshname=mname, material=mat, **vis)
  if (mesh_dir / 'dewalt_trigger.obj').exists():
    drill.add_geom(
        name='dt_dewalt_trigger_vis', type=G.mjGEOM_MESH, meshname='dewalt_trigger',
        pos=[-0.048, 0.0, 0.130], material='dewalt_trigger_mat', **vis,
    )

  dock_xy = DRILL_XY + np.array([-0.01055, 0.0])
  dock = spec.worldbody.add_body(name='dt_dewalt_dock', pos=[float(dock_xy[0]), float(dock_xy[1]), bench.T])
  px, py, hz, ht = 0.06285, 0.042, 0.012, 0.005
  dock.add_geom(name='dt_dock_px', type=G.mjGEOM_BOX, pos=[+(px + ht), 0, hz], size=[ht, py + 2 * ht, hz], material='dock_body', **vis)
  dock.add_geom(name='dt_dock_nx', type=G.mjGEOM_BOX, pos=[-(px + ht), 0, hz], size=[ht, py + 2 * ht, hz], material='dock_body', **vis)
  dock.add_geom(name='dt_dock_py', type=G.mjGEOM_BOX, pos=[0, +(py + ht), hz], size=[px + 2 * ht, ht, hz], material='dock_body', **vis)
  dock.add_geom(name='dt_dock_ny', type=G.mjGEOM_BOX, pos=[0, -(py + ht), hz], size=[px + 2 * ht, ht, hz], material='dock_body', **vis)


def _add_rj45_clearance(spec: mujoco.MjSpec) -> None:
  spec.add_material(name='dt_rj45_ghost', rgba=[0.15, 0.55, 0.95, 0.25], metallic=0.1, roughness=0.5)
  vis = dict(group=2, contype=0, conaffinity=0, mass=0.0)
  sw = spec.worldbody.add_body(name='dt_rj45_volume', pos=[float(RJ45_XY[0]), float(RJ45_XY[1]), bench.T])
  sw.add_geom(name='dt_rj45_box', type=G.mjGEOM_BOX, pos=[0.0, 0.065, 0.145], size=[0.112, 0.065, 0.022], material='dt_rj45_ghost', **vis)


class DigitalTwinCell(bench.Cell):
  def __init__(self) -> None:
    super().__init__()
    _add_bottle_station(self.spec)
    _add_drill_station(self.spec)
    _add_rj45_clearance(self.spec)
    self.model = self.spec.compile()


# ---------------------------------------------------------------------------
# Background 125 Hz UR5 CB3 Read-Only Telemetry Thread (port 30003)
# ---------------------------------------------------------------------------
class Ur5LiveStream:
  def __init__(self, ip: str, port: int = UR5_RT_PORT, enabled: bool = True) -> None:
    self.ip = ip
    self.port = port
    self._lock = threading.Lock()
    self._stop = threading.Event()
    self.connected = False
    self.q: list[float] | None = None
    self.qd: list[float] = [0.0] * 6
    self.robot_mode = 'SIM_ONLY' if not enabled else 'OFFLINE'
    self.safety_mode = 'SIM' if not enabled else 'UNKNOWN'
    self.rx_hz = 0.0
    self.error = '' if not enabled else 'connecting...'
    if enabled:
      threading.Thread(target=self._run, name='ur5-rt-reader', daemon=True).start()

  @staticmethod
  def _recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
      chunk = sock.recv(n - len(buf))
      if not chunk:
        raise ConnectionError('socket closed')
      buf.extend(chunk)
    return bytes(buf)

  def _run(self) -> None:
    while not self._stop.is_set():
      sock: socket.socket | None = None
      try:
        sock = socket.create_connection((self.ip, self.port), timeout=1.5)
        sock.settimeout(2.0)
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        count, t_win = 0, time.monotonic()
        hz = 0.0
        while not self._stop.is_set():
          hdr = self._recv_exact(sock, 4)
          plen = struct.unpack('!I', hdr)[0]
          if plen < 820 or plen > 4096:
            raise RuntimeError(f'Unexpected packet length {plen}')
          buf = hdr + self._recv_exact(sock, plen - 4)
          q = list(struct.unpack('!6d', buf[252:300]))
          qd = list(struct.unpack('!6d', buf[300:348]))
          rm = int(round(struct.unpack('!d', buf[756:764])[0]))
          sm = int(round(struct.unpack('!d', buf[812:820])[0]))
          count += 1
          now = time.monotonic()
          if now - t_win >= 0.5:
            hz = count / (now - t_win)
            count, t_win = 0, now
          with self._lock:
            self.connected = True
            self.q = q
            self.qd = qd
            self.robot_mode = ROBOT_MODES.get(rm, str(rm))
            self.safety_mode = SAFETY_MODES.get(sm, str(sm))
            self.rx_hz = hz
            self.error = ''
      except Exception as exc:
        with self._lock:
          self.connected = False
          self.robot_mode = 'OFFLINE'
          self.rx_hz = 0.0
          self.error = str(exc)
        time.sleep(1.5)
      finally:
        if sock is not None:
          try:
            sock.close()
          except Exception:
            pass

  def snapshot(self) -> tuple[bool, list[float] | None, list[float], str, str, float, str]:
    with self._lock:
      return (
          self.connected,
          list(self.q) if self.q is not None else None,
          list(self.qd),
          self.robot_mode,
          self.safety_mode,
          self.rx_hz,
          self.error,
      )

  def stop(self) -> None:
    self._stop.set()


class OrcaLiveStream:
  def __init__(self) -> None:
    self.connected = False
    self._lock = threading.Lock()
    self._hand_rad: dict[str, float] | None = None
    self._stop = threading.Event()
    if USE_ORCA_LIVE:
      threading.Thread(target=self._run, name='orca-live-reader', daemon=True).start()

  def _run(self) -> None:
    try:
      from orca_core import OrcaHand  # type: ignore
      hand = OrcaHand()
      ok, _ = hand.connect()
      if not ok:
        return
      with self._lock:
        self.connected = True
      while not self._stop.is_set():
        pos_deg = hand.get_joint_pos(as_list=False)
        if isinstance(pos_deg, dict):
          with self._lock:
            self._hand_rad = {k: math.radians(float(v)) for k, v in pos_deg.items()}
        time.sleep(0.02)
      hand.disconnect()
    except Exception:
      with self._lock:
        self.connected = False

  def get_hand(self) -> tuple[bool, dict[str, float] | None]:
    with self._lock:
      return self.connected, (dict(self._hand_rad) if self._hand_rad else None)


# ---------------------------------------------------------------------------
# Studio IPC Messages (Sim -> Viewer camera jumps)
# ---------------------------------------------------------------------------
@dataclasses.dataclass(frozen=True)
class TwinCameraEvent(messages.Event):
  preset: str = 'Wide'


# ---------------------------------------------------------------------------
# Sim Plugin + Localhost HTTP Control API (:8799)
# ---------------------------------------------------------------------------
class DigitalTwinSimPlugin(plugin.SimPlugin):
  def __init__(self) -> None:
    super().__init__()
    self.c: DigitalTwinCell | None = None
    self.ur5 = Ur5LiveStream(UR5_IP_DEFAULT, enabled=not SIM_ONLY)
    self.orca = OrcaLiveStream()
    self.mode = 'sim' if SIM_ONLY else 'live'
    self.hand_preset = 'open'
    self.sim_speed = 1.0
    self.sim_queue: list[str] = []
    self.sim_wps: list[dict[str, Any]] = []
    self.sim_task_label = ''
    self.sim_wp_idx = 0
    self.sim_seg_t = 0.0
    self.sim_q_start: np.ndarray | None = None
    self.sim_h_start: dict[str, float] = {}
    self.sim_hold_q: np.ndarray | None = None
    self.sim_hold_h: dict[str, float] | None = None
    self.sim_status = 'MuJoCo Sim ready' if SIM_ONLY else 'Live UR5 Twin active'
    self._last_live_q: np.ndarray | None = None
    self._cmd_q: queue.Queue[dict[str, Any]] = queue.Queue()
    self._state_lock = threading.Lock()
    self._pub_state: dict[str, Any] = {
        'mode': self.mode,
        'sim_running': False,
        'sim_task': '',
        'sim_status': self.sim_status,
        'sim_speed': self.sim_speed,
        'hand_preset': self.hand_preset,
        'q_rad': [0.0] * 6,
        'q_deg': [0.0] * 6,
        'qd_deg_s': [0.0] * 6,
        'ur5_connected': False,
    }
    self._start_api_server()

  def _start_api_server(self) -> None:
    sim_plugin = self

    class ApiHandler(BaseHTTPRequestHandler):
      def log_message(self, fmt: str, *args: Any) -> None:
        return

      def _json(self, obj: dict[str, Any], code: int = 200) -> None:
        body = json.dumps(obj).encode('utf-8')
        self.send_response(code)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

      def do_GET(self) -> None:
        if self.path.startswith('/state'):
          with sim_plugin._state_lock:
            self._json(dict(sim_plugin._pub_state))
          return
        self.send_error(HTTPStatus.NOT_FOUND)

      def do_POST(self) -> None:
        if self.path.startswith('/cmd'):
          length = int(self.headers.get('Content-Length', '0'))
          raw = self.rfile.read(length) if length > 0 else b'{}'
          try:
            payload = json.loads(raw.decode('utf-8'))
            sim_plugin._cmd_q.put(payload)
            self._json({'ok': True})
          except Exception as exc:
            self._json({'ok': False, 'error': str(exc)}, 400)
          return
        self.send_error(HTTPStatus.NOT_FOUND)

    def serve() -> None:
      try:
        srv = ThreadingHTTPServer(('127.0.0.1', TWIN_API_PORT), ApiHandler)
        srv.serve_forever()
      except OSError:
        pass  # Already bound by another instance

    threading.Thread(target=serve, name='twin-control-api', daemon=True).start()

  def _zero_hand(self) -> dict[str, float]:
    assert self.c is not None
    return {j: 0.0 for j in self.c.qhand}

  def _current_hand_preset(self) -> dict[str, float]:
    base = self._zero_hand()
    orca_ok, orca_q = self.orca.get_hand()
    if orca_ok and orca_q:
      for j, v in orca_q.items():
        if j in base:
          base[j] = v
      return base
    if self.hand_preset == 'thumbs_up':
      for j, v in THUMBS_UP_HAND.items():
        if j in base:
          base[j] = v
    elif self.hand_preset == 'power_grip':
      for j in base:
        if j.endswith(('_mcp', '_pip', '_dip')):
          base[j] = 1.15
        elif j == 'thumb_abd':
          base[j] = 0.65
    return base

  def _apply_kinematic_pose(self, m: mujoco.MjModel, d: mujoco.MjData, q_arm: np.ndarray, hand: dict[str, float]) -> None:
    assert self.c is not None
    self.c.pose(d, q_arm, hand)
    self.c.command(d, q_arm, hand)
    d.qvel[:] = 0.0
    mujoco.mj_forward(m, d)

  def _load_task_wps(self, key: str) -> tuple[str, list[dict[str, Any]]]:
    assert self.c is not None
    if key == 'home':
      return 'Home', [{'name': 'Home', 'q_arm': self.c.home.tolist(), 'hand': self._zero_hand(), 'duration': 0.8}]
    for k, label, fname in SIM_TASKS:
      if k == key:
        p = HERE / fname
        if p.exists():
          return label, json.loads(p.read_text(encoding='utf-8'))
    return key, []

  def _start_next_sim_task(self, d: mujoco.MjData) -> None:
    assert self.c is not None
    while self.sim_queue:
      key = self.sim_queue.pop(0)
      label, wps = self._load_task_wps(key)
      if wps:
        self.sim_task_label = label
        self.sim_wps = wps
        self.sim_wp_idx = 0
        self.sim_seg_t = 0.0
        self.sim_q_start = d.qpos[self.c.qarm].copy()
        self.sim_h_start = {j: float(d.qpos[self.c.qhand[j]]) for j in self.c.qhand}
        self.sim_status = f'{label}: WP 1/{len(wps)} ({wps[0].get("name", "")})'
        return
    self.sim_wps = []
    self.sim_task_label = ''
    self.sim_status = 'Sim replay finished'

  def _drain_commands(self, m: mujoco.MjModel, d: mujoco.MjData) -> None:
    assert self.c is not None
    while True:
      try:
        cmd = self._cmd_q.get_nowait()
      except queue.Empty:
        break
      action = str(cmd.get('action', ''))
      arg = cmd.get('arg', '')
      if action == 'mode_live':
        self.mode = 'live'
        self.sim_queue.clear()
        self.sim_wps.clear()
        self.sim_task_label = ''
        self.sim_status = 'Live UR5 Twin active'
      elif action == 'mode_sim':
        self.mode = 'sim'
        self.sim_hold_q = d.qpos[self.c.qarm].copy()
        self.sim_hold_h = {j: float(d.qpos[self.c.qhand[j]]) for j in self.c.qhand}
        if not self.sim_wps:
          self.sim_status = 'MuJoCo Sim ready — pick a task'
      elif action == 'play_task':
        self.mode = 'sim'
        self.sim_queue = [str(arg)]
        self.sim_wps.clear()
      elif action == 'play_all':
        self.mode = 'sim'
        self.sim_queue = [k for k, _, _ in SIM_TASKS]
        self.sim_wps.clear()
      elif action == 'stop_sim':
        self.sim_queue.clear()
        self.sim_wps.clear()
        self.sim_task_label = ''
        self.sim_hold_q = d.qpos[self.c.qarm].copy()
        self.sim_hold_h = {j: float(d.qpos[self.c.qhand[j]]) for j in self.c.qhand}
        self.sim_status = 'Sim stopped'
      elif action == 'speed':
        try:
          self.sim_speed = max(0.2, min(4.0, float(arg)))
        except (TypeError, ValueError):
          pass
      elif action == 'hand_preset':
        self.hand_preset = str(arg)
        if self.mode == 'sim' and not self.sim_wps:
          self.sim_hold_h = self._current_hand_preset()
      elif action == 'set_q' and isinstance(arg, list) and len(arg) == 6:
        self.mode = 'sim'
        self.sim_queue.clear()
        self.sim_wps.clear()
        self.sim_hold_q = np.array([float(x) for x in arg], dtype=float)
        if self.sim_hold_h is None:
          self.sim_hold_h = self._current_hand_preset()
        self.sim_status = 'Custom joint pose'
      elif action == 'camera':
        self.handle.send_to_viewer(TwinCameraEvent(preset=str(arg)))
      elif action == 'reload_model':
        self.sim_queue.clear()
        self.sim_wps.clear()
        self.sim_task_label = ''
        self.c = DigitalTwinCell()
        look.studio(self.c.spec, [0.34, 0.08, bench.T + 0.16], 1.25)
        self.handle.set_model(self.c.spec)
        self.sim_status = 'Reloaded MuJoCo scene & waypoints'

  @messages.handler
  def on_load(self, event: messages.LoadModelEvent) -> bool:
    if event.path:
      return False
    self.c = DigitalTwinCell()
    look.studio(self.c.spec, [0.34, 0.08, bench.T + 0.16], 1.25)
    self.handle.set_model(self.c.spec)
    return True

  @messages.handler
  def on_post_model(self, event: messages.PostModelEvent) -> None:
    assert self.c is not None and self.handle.model is not None and self.handle.data is not None
    m, d = self.handle.model, self.handle.data
    mujoco.mj_resetData(m, d)
    _, q_live, _, _, _, _, _ = self.ur5.snapshot()
    q0 = np.array(q_live, dtype=float) if (not SIM_ONLY and q_live is not None) else self.c.home.copy()
    h0 = self._current_hand_preset()
    self.sim_hold_q = q0.copy()
    self.sim_hold_h = dict(h0)
    self._apply_kinematic_pose(m, d, q0, h0)

  def _sync_live_pose(self, m: mujoco.MjModel, d: mujoco.MjData) -> None:
    assert self.c is not None
    conn, q_live, _, _, _, _, _ = self.ur5.snapshot()
    if conn and q_live is not None:
      self._last_live_q = np.array(q_live, dtype=float)
    q = self._last_live_q if self._last_live_q is not None else self.c.home
    self._apply_kinematic_pose(m, d, q, self._current_hand_preset())

  def _step_sim_replay(self, m: mujoco.MjModel, d: mujoco.MjData) -> None:
    assert self.c is not None
    if not self.sim_wps and self.sim_queue:
      self._start_next_sim_task(d)
    if not self.sim_wps:
      if self.sim_hold_q is not None:
        self._apply_kinematic_pose(m, d, self.sim_hold_q, self.sim_hold_h or self._current_hand_preset())
      return
    wp = self.sim_wps[self.sim_wp_idx]
    dur = max(0.15, float(wp.get('duration', 0.6))) / self.sim_speed
    self.sim_seg_t += float(m.opt.timestep)
    alpha = min(1.0, self.sim_seg_t / dur)
    s = alpha * alpha * (3.0 - 2.0 * alpha)

    q_goal = np.array(wp['q_arm'], dtype=float)
    q_cur = self.sim_q_start + s * (q_goal - self.sim_q_start)
    h_goal = wp.get('hand', {})
    h_cur = {}
    for j in self.c.qhand:
      h0 = self.sim_h_start.get(j, 0.0)
      h1 = float(h_goal.get(j, h0))
      h_cur[j] = h0 + s * (h1 - h0)
    self.sim_hold_q = q_cur.copy()
    self.sim_hold_h = dict(h_cur)
    self._apply_kinematic_pose(m, d, q_cur, h_cur)

    if alpha >= 1.0:
      self.sim_wp_idx += 1
      self.sim_seg_t = 0.0
      self.sim_q_start = q_goal.copy()
      self.sim_h_start = dict(h_cur)
      if self.sim_wp_idx >= len(self.sim_wps):
        self._start_next_sim_task(d)
      else:
        nxt = self.sim_wps[self.sim_wp_idx]
        self.sim_status = f'{self.sim_task_label}: WP {self.sim_wp_idx + 1}/{len(self.sim_wps)} ({nxt.get("name", "")})'

  @messages.handler
  def on_pre_step(self, event: messages.PreStepEvent) -> None:
    m, d = self.handle.model, self.handle.data
    if self.c is None or m is None or d is None or m.nq != self.c.model.nq:
      return
    self._drain_commands(m, d)
    if self.mode == 'live':
      self._sync_live_pose(m, d)
    else:
      self._step_sim_replay(m, d)

  @messages.handler
  def on_post_step(self, event: messages.PostStepEvent) -> None:
    m, d = event.model, event.data
    if self.c is None or m.nq != self.c.model.nq:
      return
    if self.mode == 'live':
      self._sync_live_pose(m, d)
    elif self.sim_hold_q is not None:
      self._apply_kinematic_pose(m, d, self.sim_hold_q, self.sim_hold_h or self._current_hand_preset())

    q_cur = d.qpos[self.c.qarm].tolist()
    conn, _, _, _, _, _, _ = self.ur5.snapshot()
    with self._state_lock:
      self._pub_state = {
          'mode': self.mode,
          'sim_running': bool(self.sim_wps or self.sim_queue),
          'sim_task': self.sim_task_label,
          'sim_status': self.sim_status,
          'sim_speed': round(self.sim_speed, 2),
          'hand_preset': self.hand_preset,
          'q_rad': [round(float(x), 5) for x in q_cur],
          'q_deg': [round(math.degrees(float(x)), 2) for x in q_cur],
          'qd_deg_s': [0.0] * 6,
          'ur5_connected': conn,
      }


# ---------------------------------------------------------------------------
# Viewer Plugin (Clean Dark Viewport — zero ImGui menus, handles camera jumps)
# ---------------------------------------------------------------------------
class DigitalTwinViewerPlugin(plugin.ViewerPlugin):
  def __init__(self) -> None:
    super().__init__()
    self.cam_target: str | None = 'Wide'
    self.cam_frames = 0

  @messages.handler
  def on_camera(self, event: TwinCameraEvent) -> None:
    if event.preset in CAM_PRESETS:
      self.cam_target = event.preset
      self.cam_frames = 1

  @messages.handler
  def on_gui(self, event: messages.BuildGuiEvent) -> None:
    if self.cam_target is None or self.cam_target not in CAM_PRESETS:
      return
    at, dist, az, el = CAM_PRESETS[self.cam_target]
    cam = self.viewer.camera
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    if self.cam_frames == 0:
      cam.lookat[:] = at
      cam.distance = dist
      cam.azimuth = az
      cam.elevation = el
      self.cam_target = None
      self.cam_frames = 1
      return
    cam.lookat[:] += 0.22 * (np.array(at) - cam.lookat)
    cam.distance += 0.22 * (dist - cam.distance)
    cam.azimuth += 0.22 * ((az - cam.azimuth + 180.0) % 360.0 - 180.0)
    cam.elevation += 0.22 * (el - cam.elevation)
    self.cam_frames += 1
    if self.cam_frames > 24:
      self.cam_target = None
