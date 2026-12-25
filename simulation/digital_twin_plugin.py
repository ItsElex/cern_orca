"""Real-time MuJoCo Studio Digital Twin + Simulation Replay for UR5 CB3 + ORCA Hand v2 + 4-Station Workbench.

Streams live 125 Hz joint angles from the physical UR5 CB3 (TCP port 30003, 100% read-only)
and optionally live 17-DOF joint angles from ORCA Hand v2 (orca_core), with a 1-click toggle
to replay any verified `waypoints_*.json` task (arm + all 17 hand joints) in the same 3D scene.

Start via: ~/Projects/orca/bin/python digital_twin.py [--ip 172.31.1.148] [--port 8797]
"""
from __future__ import annotations

import dataclasses
import json
import math
import os
from pathlib import Path
import socket
import struct
import sys
import threading
import time
from typing import Any

import mujoco
import numpy as np
from mujoco.studio import messages, plugin
from mujoco.studio.app import plugins as app_plugins

HERE = Path(__file__).resolve().parents[1]
if str(HERE) not in sys.path:
  sys.path.insert(0, str(HERE))

import config as cfg  # noqa: E402
from simulation import bench  # noqa: E402
from simulation import look  # noqa: E402

imgui = app_plugins.imgui
G = mujoco.mjtGeom

UR5_IP_DEFAULT = os.environ.get('DIGITAL_TWIN_UR5_IP', '172.31.1.148')
UR5_RT_PORT = 30003
USE_ORCA_LIVE = os.environ.get('DIGITAL_TWIN_ORCA_LIVE', '0') == '1'

JOINT_NAMES = ('Base', 'Shoulder', 'Elbow', 'Wrist1', 'Wrist2', 'Wrist3')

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
RJ45_PORT_Z = bench.T + 0.145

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
  """Lightweight exact-dimension Bottle Cap station on the rotary table."""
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
  # Canister body (50.6 mm OD x 74 mm) + CERN orange accent ring + neck + cap (41 mm OD x 21 mm)
  body.add_geom(name='dt_canister_vis', type=G.mjGEOM_CYLINDER, pos=[0, 0, 0.036], size=[0.0253, 0.036, 0.0], material='dt_bottle_alu', **vis)
  body.add_geom(name='dt_canister_band', type=G.mjGEOM_CYLINDER, pos=[0, 0, 0.052], size=[0.0256, 0.007, 0.0], material='dt_bottle_band', **vis)
  body.add_geom(name='dt_canister_neck', type=G.mjGEOM_CYLINDER, pos=[0, 0, 0.080], size=[0.0175, 0.009, 0.0], material='dt_bottle_alu', **vis)
  body.add_geom(name='dt_cap_vis', type=G.mjGEOM_CYLINDER, pos=[0, 0, 0.095], size=[0.0205, 0.0105, 0.0], material='dt_bottle_cap', **vis)


def _add_drill_station(spec: mujoco.MjSpec) -> None:
  """Mount the local DeWalt DCD791 CAD drill & dock from cern_orca/meshes/."""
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
      'dock_rim': ([0.96, 0.76, 0.05, 1.0], 0.10, 0.35),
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

  # Dock outline
  dock_xy = DRILL_XY + np.array([-0.01055, 0.0])
  dock = spec.worldbody.add_body(name='dt_dewalt_dock', pos=[float(dock_xy[0]), float(dock_xy[1]), bench.T])
  px, py, hz, ht = 0.06285, 0.042, 0.012, 0.005
  dock.add_geom(name='dt_dock_px', type=G.mjGEOM_BOX, pos=[+(px + ht), 0, hz], size=[ht, py + 2 * ht, hz], material='dock_body', **vis)
  dock.add_geom(name='dt_dock_nx', type=G.mjGEOM_BOX, pos=[-(px + ht), 0, hz], size=[ht, py + 2 * ht, hz], material='dock_body', **vis)
  dock.add_geom(name='dt_dock_py', type=G.mjGEOM_BOX, pos=[0, +(py + ht), hz], size=[px + 2 * ht, ht, hz], material='dock_body', **vis)
  dock.add_geom(name='dt_dock_ny', type=G.mjGEOM_BOX, pos=[0, -(py + ht), hz], size=[px + 2 * ht, ht, hz], material='dock_body', **vis)


def _add_rj45_clearance(spec: mujoco.MjSpec) -> None:
  """Subtle translucent keep-out visual for Station 5 (RJ45 Switch)."""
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
  """Persistent read-only reader on UR5 RT port 30003. Zero commands ever sent."""

  def __init__(self, ip: str, port: int = UR5_RT_PORT) -> None:
    self.ip = ip
    self.port = port
    self._lock = threading.Lock()
    self._stop = threading.Event()
    self.connected = False
    self.q: list[float] | None = None
    self.qd: list[float] = [0.0] * 6
    self.robot_mode = 'OFFLINE'
    self.safety_mode = 'UNKNOWN'
    self.rx_hz = 0.0
    self.error = ''
    self._thread = threading.Thread(target=self._run, name='ur5-rt-reader', daemon=True)
    self._thread.start()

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
        sock = socket.create_connection((self.ip, self.port), timeout=2.0)
        sock.settimeout(2.0)
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        count = 0
        t_win = time.monotonic()
        while not self._stop.is_set():
          hdr = self._recv_exact(sock, 4)
          plen = struct.unpack('!I', hdr)[0]
          if plen < 820 or plen > 4096:
            raise RuntimeError(f'Unexpected packet length {plen}')
          body = self._recv_exact(sock, plen - 4)
          buf = hdr + body
          q = list(struct.unpack('!6d', buf[252:300]))
          qd = list(struct.unpack('!6d', buf[300:348]))
          rm = int(round(struct.unpack('!d', buf[756:764])[0]))
          sm = int(round(struct.unpack('!d', buf[812:820])[0]))
          count += 1
          now = time.monotonic()
          dt = now - t_win
          hz = self.rx_hz
          if dt >= 0.5:
            hz = count / dt
            count = 0
            t_win = now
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
        time.sleep(1.0)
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
  """Optional read-only live ORCA Hand joint reader via orca_core."""

  def __init__(self) -> None:
    self.connected = False
    self.error = 'not enabled'
    self._lock = threading.Lock()
    self._hand_rad: dict[str, float] | None = None
    self._stop = threading.Event()
    if USE_ORCA_LIVE:
      threading.Thread(target=self._run, name='orca-live-reader', daemon=True).start()

  def _run(self) -> None:
    try:
      from orca_core import OrcaHand  # type: ignore
      hand = OrcaHand()
      ok, msg = hand.connect()
      if not ok:
        with self._lock:
          self.error = str(msg)
        return
      with self._lock:
        self.connected = True
        self.error = ''
      from hardware import crf_orca_coordinator as coord
      orca_real = coord._load_orca_real()
      while not self._stop.is_set():
        raw_pos = hand.get_joint_position() if hasattr(hand, 'get_joint_position') else hand.get_joint_pos(as_list=False)
        pos_deg = raw_pos.as_dict() if hasattr(raw_pos, 'as_dict') else raw_pos
        if isinstance(pos_deg, dict):
          with self._lock:
            self._hand_rad = {
                k: math.radians((-float(v)) if k in orca_real.FLIPPED else float(v))
                for k, v in pos_deg.items() if v is not None
            }
        time.sleep(0.02)
      hand.disconnect()
    except Exception as exc:
      with self._lock:
        self.connected = False
        self.error = str(exc)

  def get_hand(self) -> tuple[bool, dict[str, float] | None]:
    with self._lock:
      return self.connected, (dict(self._hand_rad) if self._hand_rad else None)


# ---------------------------------------------------------------------------
# Studio IPC Messages
# ---------------------------------------------------------------------------
@dataclasses.dataclass(frozen=True)
class TwinCommandEvent(messages.Event):
  action: str       # 'mode_live' | 'mode_sim' | 'play_task' | 'play_all' | 'stop_sim' | 'hand_preset' | 'speed'
  arg: str = ''


@dataclasses.dataclass(frozen=True)
class TwinStatusSnapshot(messages.Snapshot):
  mode: str = 'live'                # 'live' | 'sim'
  ur5_ip: str = UR5_IP_DEFAULT
  ur5_connected: bool = False
  ur5_robot_mode: str = 'OFFLINE'
  ur5_safety_mode: str = 'UNKNOWN'
  ur5_hz: float = 0.0
  ur5_error: str = ''
  orca_connected: bool = False
  hand_preset: str = 'open'
  sim_speed: float = 1.0
  sim_status: str = 'Idle'
  q_arm_deg_json: str = '[]'
  max_qd_deg_s: float = 0.0


# ---------------------------------------------------------------------------
# Sim Plugin
# ---------------------------------------------------------------------------
class DigitalTwinSimPlugin(plugin.SimPlugin):
  def __init__(self) -> None:
    super().__init__()
    self.c: DigitalTwinCell | None = None
    self.ur5 = Ur5LiveStream(UR5_IP_DEFAULT)
    self.orca = OrcaLiveStream()
    self.mode = 'live'
    self.hand_preset = 'open'
    self.sim_speed = 1.0
    self.sim_queue: list[str] = []
    self.sim_wps: list[dict[str, Any]] = []
    self.sim_task_label = ''
    self.sim_wp_idx = 0
    self.sim_seg_t = 0.0
    self.sim_q_start: np.ndarray | None = None
    self.sim_h_start: dict[str, float] = {}
    self.sim_status = 'Live UR5 Twin active (read-only)'
    self.ticks = 0
    self._last_live_q: np.ndarray | None = None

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
    for k, label, fname in SIM_TASKS:
      if k == key:
        p = HERE / 'trajectories' / 'combined' / fname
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
    q0 = np.array(q_live, dtype=float) if q_live is not None else self.c.home.copy()
    self._apply_kinematic_pose(m, d, q0, self._current_hand_preset())

  @messages.handler
  def on_command(self, e: TwinCommandEvent) -> None:
    if e.action == 'mode_live':
      self.mode = 'live'
      self.sim_queue.clear()
      self.sim_wps.clear()
      self.sim_status = 'Live UR5 Twin active (read-only)'
    elif e.action == 'mode_sim':
      self.mode = 'sim'
      if not self.sim_wps:
        self.sim_status = 'Sim Replay — pick a task below'
    elif e.action == 'play_task':
      self.mode = 'sim'
      self.sim_queue = [e.arg]
      self.sim_wps.clear()
    elif e.action == 'play_all':
      self.mode = 'sim'
      self.sim_queue = [k for k, _, _ in SIM_TASKS]
      self.sim_wps.clear()
    elif e.action == 'stop_sim':
      self.sim_queue.clear()
      self.sim_wps.clear()
      self.sim_status = 'Sim paused'
    elif e.action == 'hand_preset':
      self.hand_preset = e.arg
    elif e.action == 'speed':
      try:
        self.sim_speed = max(0.25, min(4.0, float(e.arg)))
      except ValueError:
        pass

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
      return
    wp = self.sim_wps[self.sim_wp_idx]
    dur = max(0.15, float(wp.get('duration', 0.6))) / self.sim_speed
    self.sim_seg_t += float(m.opt.timestep)
    alpha = min(1.0, self.sim_seg_t / dur)
    # Smoothstep easing for clean motion
    s = alpha * alpha * (3.0 - 2.0 * alpha)

    q_goal = np.array(wp['q_arm'], dtype=float)
    q_cur = self.sim_q_start + s * (q_goal - self.sim_q_start)
    h_goal = wp.get('hand', {})
    h_cur = {}
    for j in self.c.qhand:
      h0 = self.sim_h_start.get(j, 0.0)
      h1 = float(h_goal.get(j, h0))
      h_cur[j] = h0 + s * (h1 - h0)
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
    if self.mode == 'live':
      self._sync_live_pose(m, d)
    else:
      self._step_sim_replay(m, d)

  @messages.handler
  def on_post_step(self, event: messages.PostStepEvent) -> None:
    m, d = event.model, event.data
    if self.c is None or m.nq != self.c.model.nq:
      return
    # Re-pin kinematic state after mj_step so live/replay pose stays crisp with zero sag
    if self.mode == 'live':
      self._sync_live_pose(m, d)
    elif self.sim_wps or self.sim_q_start is not None:
      pass

    self.ticks += 1
    if self.ticks % 12 == 0:
      conn, q_live, qd_live, rmode, smode, hz, err = self.ur5.snapshot()
      orca_ok, _ = self.orca.get_hand()
      q_disp = q_live if (self.mode == 'live' and q_live is not None) else d.qpos[self.c.qarm].tolist()
      q_deg = [round(math.degrees(x), 1) for x in q_disp]
      max_qd = math.degrees(max((abs(v) for v in qd_live), default=0.0)) if conn else 0.0
      self.handle.send_to_viewer(TwinStatusSnapshot(
          mode=self.mode,
          ur5_ip=self.ur5.ip,
          ur5_connected=conn,
          ur5_robot_mode=rmode,
          ur5_safety_mode=smode,
          ur5_hz=round(hz, 1),
          ur5_error=err[:80],
          orca_connected=orca_ok,
          hand_preset=self.hand_preset,
          sim_speed=self.sim_speed,
          sim_status=self.sim_status,
          q_arm_deg_json=json.dumps(q_deg),
          max_qd_deg_s=round(max_qd, 1),
      ))


# ---------------------------------------------------------------------------
# Viewer Plugin (Clean Viewport — sets initial camera, zero ImGui menus)
# ---------------------------------------------------------------------------
class DigitalTwinViewerPlugin(plugin.ViewerPlugin):
  def __init__(self) -> None:
    super().__init__()
    self.cam_initialized = False

  @messages.handler
  def on_gui(self, event: messages.BuildGuiEvent) -> None:
    if not self.cam_initialized:
      at, dist, az, el = CAM_PRESETS['Wide']
      cam = self.viewer.camera
      cam.type = mujoco.mjtCamera.mjCAMERA_FREE
      cam.lookat[:] = at
      cam.distance = dist
      cam.azimuth = az
      cam.elevation = el
      self.cam_initialized = True
