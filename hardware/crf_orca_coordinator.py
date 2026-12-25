#!/usr/bin/env python3
"""Safety-first coordinator bridging UR5 CB3 (Direct TCP or CRF) and orca_core (ORCA Hand v2).

Backends:
  --backend direct (DEFAULT): Direct UR5 TCP ports 30002/30003 (zero CRF server needed).
  --backend crf             : Optional CERN CRF URPathFollowerPoint TCP/JSON server (port 9001).

ORCA Hand v2 connects via orcahand/orca_core (Mode 5 current_based_position).

Examples:
  # 1. Offline dry run (no hardware/sockets needed — validates waypoints, ROM, preset)
  python hardware/crf_orca_coordinator.py --task waypoints_bottle.json --dry-run --offline

  # 2. Read-only live dry run (DEFAULT — zero motion! Checks live UR5 q_arm vs waypoints)
  python hardware/crf_orca_coordinator.py --task waypoints_thumbs_up.json --ur5-ip 172.31.1.148 --dry-run

  # 3. Arm-only step-by-step test at 15% speed (press Enter before every waypoint)
  python hardware/crf_orca_coordinator.py --task waypoints_thumbs_up.json --arm-only --step-by-step --speed-scale 0.15

  # 4. Hand-only test at gentle 300 mA
  python hardware/crf_orca_coordinator.py --task waypoints_thumbs_up.json --hand-only --step-by-step --max-current-ma 300

  # 5. Full arm + hand step-by-step test (Direct TCP, zero CRF)
  python hardware/crf_orca_coordinator.py --task waypoints_drill.json --step-by-step --speed-scale 0.20

  # 6. Optional CRF backend
  python hardware/crf_orca_coordinator.py --task waypoints_drill.json --backend crf --host 127.0.0.1 --port 9001 --step-by-step
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import socket
import struct
import sys
import time
from typing import Any

try:
  from hardware import ur5_slow_move as ur5_direct
except ImportError:
  import ur5_slow_move as ur5_direct  # type: ignore

JSON_PACKET_TYPE = 801
SYNC_BYTES = b'~~~~~~'

# Conservative UR5 CB3 joint velocity/accel bounds (rad/s, rad/s^2)
# Never send <= 0 or > UR5.json limits (CRF silently falls back to 1.5 rad/s / 10 rad/s^2!)
BASE_VEL_RAD_S = [0.25, 0.25, 0.30, 0.35, 0.35, 0.35]
BASE_ACC_RAD_S2 = [0.60, 0.60, 0.60, 0.80, 0.80, 0.80]

# Per-task verified XC330 Goal Current presets (mA, orca_core hardware max = 910 mA)
TASK_CURRENT_PRESETS_MA: dict[str, dict[str, float] | float] = {
    'thumbs_up': 300.0,
    'rj45': 350.0,
    'cut': 550.0,
    'screw': 550.0,
    'drill': {
        'thumb_cmc': 550.0, 'thumb_abd': 550.0, 'thumb_mcp': 550.0, 'thumb_dip': 550.0,
        'index_abd': 350.0, 'index_mcp': 350.0, 'index_pip': 350.0,
        'middle_abd': 550.0, 'middle_mcp': 550.0, 'middle_pip': 550.0,
        'ring_abd': 550.0, 'ring_mcp': 550.0, 'ring_pip': 550.0,
        'pinky_abd': 550.0, 'pinky_mcp': 550.0, 'pinky_pip': 550.0,
    },
    'bottle': 750.0,  # Matched to sim (750 mA @ mu=1.0); watch motor temp on sustained holds!
}


def _recv_exact(sock: socket.socket, n: int) -> bytes:
  buf = bytearray()
  while len(buf) < n:
    chunk = sock.recv(n - len(buf))
    if not chunk:
      raise ConnectionError('CRF TCP socket closed by server')
    buf.extend(chunk)
  return bytes(buf)


class DirectUr5Client:
  """Direct UR5 CB3 TCP client (ports 30003 RT telemetry + 30002 URScript movej/stopj)."""

  def __init__(self, ip: str = ur5_direct.DEFAULT_UR5_IP, timeout_s: float = 3.0):
    self.ip = ip
    self.timeout_s = timeout_s
    self.vel = 0.12
    self.acc = 0.225
    self._armed = False
    # Passive connectivity check on port 30003 (zero motion)
    self._last_state = ur5_direct.read_rt_state(self.ip, timeout_s=self.timeout_s)

  def get_joint_positions(self) -> list[float]:
    self._last_state = ur5_direct.read_rt_state(self.ip, timeout_s=self.timeout_s)
    return [float(x) for x in self._last_state['q']]

  def lock_control(self) -> dict[str, Any]:
    st = ur5_direct.read_rt_state(self.ip, timeout_s=self.timeout_s)
    ur5_direct.check_safety(st)
    self._armed = True
    return st

  def set_profile_limits(self, speed_scale: float) -> None:
    s = max(0.05, min(float(speed_scale), 1.0))
    self.vel = round(max(ur5_direct.MIN_VEL_RAD_S, min(0.80 * s, ur5_direct.MAX_VEL_RAD_S)), 4)
    self.acc = round(max(ur5_direct.MIN_ACC_RAD_S2, min(1.50 * s, ur5_direct.MAX_ACC_RAD_S2)), 4)

  def move_joints(self, q_rad: list[float], timeout_s: float = 60.0) -> None:
    ur5_direct.movej_blocking(self.ip, q_rad, vel=self.vel, acc=self.acc, timeout_s=timeout_s)

  def soft_stop(self) -> None:
    ur5_direct.stop_ur5(self.ip)

  def close(self) -> None:
    if self._armed:
      self.soft_stop()
      self._armed = False


class CrfUr5Client:
  """Thin TCP/JSON client for CRF URPathFollowerPoint (JSON_PACKET_TYPE = 801)."""

  def __init__(self, host: str = '127.0.0.1', port: int = 9001, priority: int = 1, timeout_s: float = 5.0):
    self.host = host
    self.port = port
    self.priority = priority
    self.sock = socket.create_connection((host, port), timeout=timeout_s)
    self.sock.settimeout(timeout_s)
    self.locked = False

  def send(self, payload: dict[str, Any]) -> dict[str, Any]:
    body = json.dumps(payload).encode('utf-8')
    ts, wid = 0, 0
    crc = (JSON_PACKET_TYPE + len(body) + ts + wid) % 255
    hdr = struct.pack('<HIqBB', JSON_PACKET_TYPE, len(body), ts, wid, crc)
    self.sock.sendall(SYNC_BYTES + hdr + body)

    sync = b''
    while sync != SYNC_BYTES:
      sync = (sync + _recv_exact(self.sock, 1))[-6:]
    _, length, _, _, _ = struct.unpack('<HIqBB', _recv_exact(self.sock, 16))
    return json.loads(_recv_exact(self.sock, length).decode('utf-8'))

  def get_status(self) -> dict[str, Any]:
    rep = self.send({'command': 'getStatus'})
    return rep.get('message', rep)

  def get_joint_positions(self) -> list[float]:
    st = self.get_status()
    q = st.get('jointPositions', [])
    if len(q) != 6:
      raise RuntimeError(f'Unexpected jointPositions from CRF getStatus: {st}')
    return [float(x) for x in q]

  def lock_control(self) -> dict[str, Any]:
    rep = self.send({'command': 'lockControl', 'priority': self.priority})
    self.locked = True
    return rep

  def set_profile_limits(self, speed_scale: float) -> None:
    s = max(0.05, min(float(speed_scale), 1.0))
    vel = [round(max(0.04, min(v * s, 0.8)), 4) for v in BASE_VEL_RAD_S]
    acc = [round(max(0.10, min(a * s, 1.5)), 4) for a in BASE_ACC_RAD_S2]
    self.send({'command': 'setProfileVelocity', 'priority': self.priority, 'type': 'joints', 'data': vel})
    self.send({'command': 'setProfileAcceleration', 'priority': self.priority, 'type': 'joints', 'data': acc})

  def move_joints(
      self,
      q_rad: list[float],
      timeout_s: float = 30.0,
      poll_hz: float = 20.0,
      pos_tol_rad: float = 0.005,
      settle_timeout_s: float = 3.0,
  ) -> None:
    if len(q_rad) != 6:
      raise ValueError(f'Expected 6 UR5 joints, got {len(q_rad)}')
    # Skip appendPath if arm is already at target (e.g. hand-only grasp/trigger waypoint)
    q_now = self.get_joint_positions()
    if max(abs(a - b) for a, b in zip(q_now, q_rad)) < 1e-4:
      return

    self.send({
        'command': 'appendPath',
        'priority': self.priority,
        'type': 'joints',
        'data': [[float(x) for x in q_rad]],
    })
    t0 = time.monotonic()
    dt = 1.0 / poll_hz
    # Give PathFollower one 8ms tick to mark trajectory active
    time.sleep(0.05)
    while time.monotonic() - t0 < timeout_s:
      st = self.get_status()
      if not st.get('isTrajectoryRunning', False):
        break
      time.sleep(dt)
    else:
      self.soft_stop()
      raise TimeoutError(f'UR5 move timed out after {timeout_s:.1f}s — sent softStop!')

    # PathFollower's isTrajectoryRunning only checks spline clock, not PID tracking error.
    # Wait until max(|q_act - q_goal|) < pos_tol_rad before closing the ORCA Hand!
    t_settle = time.monotonic()
    err = float('inf')
    while time.monotonic() - t_settle < settle_timeout_s:
      q_act = self.get_joint_positions()
      err = max(abs(a - b) for a, b in zip(q_act, q_rad))
      if err <= pos_tol_rad:
        return
      time.sleep(dt)
    self.soft_stop()
    raise RuntimeError(
        f'UR5 failed to settle within {math.degrees(pos_tol_rad):.2f} deg '
        f'(residual={math.degrees(err):.2f} deg) — aborting before hand closure!'
    )

  def soft_stop(self) -> None:
    try:
      self.send({'command': 'softStop', 'priority': self.priority})
    except Exception:
      pass

  def unlock_control(self) -> None:
    if self.locked:
      try:
        self.send({'command': 'unlockControl', 'priority': self.priority})
      except Exception:
        pass
      self.locked = False

  def close(self) -> None:
    self.soft_stop()
    self.unlock_control()
    try:
      self.sock.close()
    except Exception:
      pass


JOINT_TO_MOTOR_ID: dict[str, int] = {
    'wrist': 1, 'index_pip': 2, 'index_mcp': 3, 'index_abd': 4,
    'middle_abd': 5, 'ring_abd': 6, 'ring_mcp': 7, 'ring_pip': 8,
    'middle_pip': 9, 'middle_mcp': 10, 'pinky_pip': 11, 'pinky_mcp': 12,
    'pinky_abd': 13, 'thumb_abd': 14, 'thumb_mcp': 15, 'thumb_dip': 16,
    'thumb_cmc': 17,
}
MOTOR_ID_TO_JOINT: dict[int, str] = {v: k for k, v in JOINT_TO_MOTOR_ID.items()}
MOTOR_ORDERED_JOINTS: tuple[str, ...] = tuple(MOTOR_ID_TO_JOINT[i] for i in range(1, 18))


def _normalize_motor_currents(raw: Any) -> dict[str, float]:
  """Normalize upstream orca_core 4d7cd9a get_motor_current() output -> {joint_name: mA}."""
  if isinstance(raw, dict):
    out: dict[str, float] = {}
    for k, v in raw.items():
      if isinstance(k, int) and k in MOTOR_ID_TO_JOINT:
        out[MOTOR_ID_TO_JOINT[k]] = float(v)
      elif isinstance(k, str) and k.isdigit() and int(k) in MOTOR_ID_TO_JOINT:
        out[MOTOR_ID_TO_JOINT[int(k)]] = float(v)
      else:
        out[str(k)] = float(v)
    return out
  if hasattr(raw, '__len__') and len(raw) == len(MOTOR_ORDERED_JOINTS):
    return {j: float(v) for j, v in zip(MOTOR_ORDERED_JOINTS, raw)}
  raise RuntimeError(f'Unexpected get_motor_current() payload: {type(raw).__name__}')


def _normalize_joint_positions(raw: Any) -> dict[str, float]:
  """Normalize orca_core 0.14.0 OrcaJointPositions, dict, or 17-element sequence -> {joint_name: deg}."""
  if hasattr(raw, 'as_dict') and callable(raw.as_dict):
    raw = raw.as_dict()
  if isinstance(raw, dict):
    return {str(k): float(v) for k, v in raw.items() if v is not None}
  if hasattr(raw, '__len__') and len(raw) == len(MOTOR_ORDERED_JOINTS):
    return {j: float(v) for j, v in zip(MOTOR_ORDERED_JOINTS, raw)}
  raise RuntimeError(f'Unexpected joint position payload: {type(raw).__name__}')


def safe_stop(ur5: Any, orca: Any, holding: bool = False) -> None:
  """Shared drop-proof emergency/abnormal stop: stop UR5 first, then ORCA Hand (isolated)."""
  if ur5 is not None:
    try:
      ur5.soft_stop()
    except Exception as exc:
      print(f'  [WARN] UR5 soft_stop failed: {exc}')
  if orca is not None:
    try:
      if hasattr(orca, 'stop'):
        orca.stop(holding=holding)
    except Exception as exc:
      print(f'  [WARN] ORCA Hand stop failed: {exc}')


class OrcaHandBridge:
  """Thin wrapper around orcahand/orca_core OrcaHand (Mode 5 current_based_position).

  Starts DISARMED by default: call arm(current_limit) to set Mode 5 + current limits BEFORE
  enabling motor torque. Compatible with upstream orca_core 4d7cd9a APIs.
  """

  def __init__(
      self,
      model_path: str | None = None,
      dry_run: bool = False,
      auto_arm: bool = False,
      hand_instance: Any = None,
  ):
    self.dry_run = dry_run
    self.armed = False
    self.stopped = False
    self.last_commanded_deg: dict[str, float] = {j: 0.0 for j in MOTOR_ORDERED_JOINTS}
    self.current_limits_ma: dict[str, float] = {j: 350.0 for j in MOTOR_ORDERED_JOINTS}
    self.hand = hand_instance
    if self.hand is None:
      try:
        from orca_core import OrcaHand  # type: ignore
      except ImportError as exc:
        raise RuntimeError(
            'orca_core is not installed in this Python environment. '
            'Activate your orca_core venv or run with --arm-only.'
        ) from exc
      self.hand = OrcaHand(model_path) if model_path else OrcaHand()
      ok, msg = self.hand.connect()
      if not ok:
        raise RuntimeError(f'Failed to connect ORCA Hand: {msg}')
    if auto_arm and not dry_run:
      self.arm(350.0)

  def arm(self, limit_ma: float | dict[str, float] | None = None) -> None:
    """Safe arming order: set Mode 5 and current limits FIRST, then enable torque."""
    if self.dry_run or self.hand is None:
      return
    self.hand.set_control_mode('current_based_position')
    if limit_ma is not None:
      self.set_current_limit(limit_ma)
    else:
      self.set_current_limit(dict(self.current_limits_ma))
    self.hand.enable_torque()
    self.armed = True
    self.stopped = False

  def set_current_limit(self, limit_ma: float | dict[str, float]) -> None:
    if not hasattr(self, 'current_limits_ma'):
      self.current_limits_ma = {j: 350.0 for j in MOTOR_ORDERED_JOINTS}
    if isinstance(limit_ma, dict):
      for j, v in limit_ma.items():
        if j in self.current_limits_ma:
          self.current_limits_ma[j] = max(50.0, min(float(v), 880.0))
    else:
      val = max(50.0, min(float(limit_ma), 880.0))
      for j in self.current_limits_ma:
        self.current_limits_ma[j] = val

    if self.dry_run or self.hand is None:
      return
    if isinstance(limit_ma, dict):
      # Upstream orca_core 4d7cd9a expects a motor-ordered sequence (IDs 1..17); fall back to dict if needed
      ordered = [self.current_limits_ma[j] for j in MOTOR_ORDERED_JOINTS]
      try:
        self.hand.set_max_current(ordered)
      except TypeError:
        self.hand.set_max_current(dict(self.current_limits_ma))
    else:
      self.hand.set_max_current(max(50.0, min(float(limit_ma), 880.0)))

  def _write_joint_pos(self, pos_deg: dict[str, float]) -> None:
    """Write joint angles (deg) via orca_core 0.14.0 set_joint_positions() or legacy set_joint_pos()."""
    if hasattr(self.hand, 'set_joint_positions'):
      self.hand.set_joint_positions(dict(pos_deg), num_steps=1, step_size=0.0)
    else:
      self.hand.set_joint_pos(dict(pos_deg), num_steps=1, step_size=0.0)

  def get_joint_positions_deg(self) -> dict[str, float]:
    """Read real measured joint positions (deg) from the physical ORCA Hand."""
    if self.hand is None:
      raise RuntimeError('ORCA Hand is not connected')
    if hasattr(self.hand, 'get_joint_position'):
      raw = self.hand.get_joint_position()
    else:
      try:
        raw = self.hand.get_joint_pos(as_list=False)
      except TypeError:
        raw = self.hand.get_joint_pos()
    return _normalize_joint_positions(raw)

  def get_motor_currents_ma(self) -> dict[str, float]:
    """Read real motor currents (mA) mapped to joint names (never fabricates 0 mA on error)."""
    if self.hand is None:
      raise RuntimeError('ORCA Hand is not connected')
    raw = self.hand.get_motor_current()
    return _normalize_motor_currents(raw)

  def command_hand_deg(
      self,
      pos_deg: dict[str, float],
      ramp_s: float = 0.0,
      hz: float = 25.0,
  ) -> None:
    if self.dry_run or self.hand is None:
      return
    if not getattr(self, 'armed', False):
      raise RuntimeError('ORCA Hand is DISARMED — call arm() before commanding motion')
    if not hasattr(self, 'last_commanded_deg'):
      self.last_commanded_deg = {j: 0.0 for j in MOTOR_ORDERED_JOINTS}
    self.stopped = False
    if ramp_s > 0.05:
      start_deg = dict(self.last_commanded_deg)
      steps = max(2, round(ramp_s * hz))
      dt = ramp_s / steps
      for k in range(1, steps + 1):
        if self.stopped:
          return
        u = k / steps
        s = u * u * (3.0 - 2.0 * u)
        interp = {
            j: start_deg.get(j, float(v)) + s * (float(v) - start_deg.get(j, float(v)))
            for j, v in pos_deg.items()
        }
        self._write_joint_pos(interp)
        self.last_commanded_deg.update(interp)
        time.sleep(dt)
    else:
      self._write_joint_pos(pos_deg)
      self.last_commanded_deg.update(pos_deg)

  def command_hand_rad(
      self,
      hand_rad: dict[str, float],
      ramp_s: float = 0.0,
      hz: float = 25.0,
  ) -> None:
    if self.dry_run or self.hand is None:
      return
    pos_deg = sim_hand_rad_to_real_deg(hand_rad)
    self.command_hand_deg(pos_deg, ramp_s=ramp_s, hz=hz)

  def stop(self, holding: bool = False, hold_current_ma: float = 200.0) -> None:
    """Drop-proof stop: freeze last target at safe holding current if holding, else hold measured pose."""
    self.stopped = True
    if self.dry_run or self.hand is None or not self.armed:
      return
    if holding:
      # Keep last commanded target so preload doesn't collapse and drop a held tool/bottle
      self.set_current_limit(min(float(hold_current_ma), 350.0))
      self._write_joint_pos(self.last_commanded_deg)
    else:
      try:
        meas = self.get_joint_positions_deg()
        self._write_joint_pos(meas)
        self.last_commanded_deg.update(meas)
      except Exception:
        pass
      self.set_current_limit(150.0)

  def disable_torque(self) -> None:
    """Explicit separate torque-off (will drop any held object!)."""
    self.armed = False
    self.stopped = True
    if self.dry_run or self.hand is None:
      return
    if hasattr(self.hand, 'disable_torque'):
      self.hand.disable_torque()

  def get_summary(self) -> str:
    if self.hand is None:
      return ''
    try:
      cur = self.get_motor_currents_ma()
      if cur:
        pk = max(abs(v) for v in cur.values())
        tot = sum(abs(v) for v in cur.values())
        return f'ORCA Hand: peak={pk:.0f}mA total={tot:.0f}mA'
    except Exception as exc:
      return f'ORCA Hand: [TELEMETRY FAULT: {exc}]'
    return ''

  def close(self) -> None:
    if self.hand is not None:
      try:
        self.hand.disconnect()
      except Exception:
        pass
      self.armed = False


def _load_orca_real():
  skill_dir = str(Path(__file__).resolve().parents[1] / 'vendor' / 'skill')
  if skill_dir not in sys.path:
    sys.path.insert(0, skill_dir)
  import real as orca_real  # type: ignore
  return orca_real


def sim_hand_rad_to_real_deg(hand_rad: dict[str, float]) -> dict[str, float]:
  """Convert MuJoCo hand targets (rad) to clamped orca_core hardware angles (deg)."""
  orca_real = _load_orca_real()
  raw_deg = orca_real.to_real({j: float(v) for j, v in hand_rad.items()})
  clamped: dict[str, float] = {}
  for j, deg in raw_deg.items():
    if j in orca_real.ROM_DEG:
      lo, hi = orca_real.ROM_DEG[j]
      clamped[j] = max(lo, min(hi, float(deg)))
    else:
      clamped[j] = float(deg)
  return clamped


def resolve_task_path(task: str, calibrated: bool = False) -> Path:
  """Resolve a trajectory path. With calibrated=True, requires trajectories/calibrated/<task>."""
  p = Path(task)
  repo_root = Path(__file__).resolve().parents[1]
  if calibrated:
    cand = repo_root / 'trajectories' / 'calibrated' / p.name
    if cand.exists():
      return cand
    raise FileNotFoundError(
        f'Calibrated task file not found: {cand} (run hardware/calibrate_bench.py first)'
    )
  if p.exists():
    return p
  if p.name == task:
    for sub in ('simulation', 'combined'):
      cand = repo_root / 'trajectories' / sub / task
      if cand.exists():
        return cand
  raise FileNotFoundError(
      f'Task file not found: {task!r} (searched exact path, trajectories/simulation/, trajectories/combined/)'
  )


def validate_waypoints(wps: list[dict[str, Any]], rom_tol_deg: float = 0.05) -> list[str]:
  """Validate waypoint structure, UR5 joint limits, durations, and ORCA hardware ROM."""
  errors: list[str] = []
  if not isinstance(wps, list) or not wps:
    return ['Waypoint list is empty']

  orca_real = _load_orca_real()
  ur5_lim = 2.0 * math.pi
  for idx, w in enumerate(wps, 1):
    nm = w.get('name', f'wp_{idx}')
    q_arm = w.get('q_arm')
    if not isinstance(q_arm, list) or len(q_arm) != 6:
      errors.append(f'WP[{idx}] {nm}: q_arm must have 6 floats')
    else:
      for j, val in enumerate(q_arm):
        if not isinstance(val, (int, float)) or not math.isfinite(val):
          errors.append(f'WP[{idx}] {nm}: q_arm[{j}] is non-finite ({val})')
        elif abs(float(val)) > ur5_lim:
          errors.append(f'WP[{idx}] {nm}: q_arm[{j}]={val:.3f} rad exceeds +/-2*pi')

    dur = w.get('duration', 0.5)
    if not isinstance(dur, (int, float)) or not math.isfinite(dur) or float(dur) <= 0.0:
      errors.append(f'WP[{idx}] {nm}: invalid duration ({dur})')

    hand = w.get('hand')
    if isinstance(hand, dict):
      raw_deg = orca_real.to_real({k: float(v) for k, v in hand.items()})
      for j, deg in raw_deg.items():
        if not math.isfinite(deg):
          errors.append(f'WP[{idx}] {nm}: hand[{j}] is non-finite')
        elif j in orca_real.ROM_DEG:
          lo, hi = orca_real.ROM_DEG[j]
          if deg < lo - rom_tol_deg or deg > hi + rom_tol_deg:
            errors.append(f'WP[{idx}] {nm}: hand[{j}]={deg:.2f} deg outside ROM [{lo:.2f}, {hi:.2f}]')
  return errors


def _infer_preset(task_path: Path, override_ma: float | None) -> float | dict[str, float]:
  if override_ma is not None:
    return float(override_ma)
  stem = task_path.stem.lower()
  for key, val in TASK_CURRENT_PRESETS_MA.items():
    if key in stem:
      return val
  return 350.0


def main(argv: list[str] | None = None) -> int:
  ap = argparse.ArgumentParser(description='UR5 CB3 (Direct TCP or CRF) + orca_core ORCA Hand v2 Coordinator')
  ap.add_argument('--task', required=True, help='Path to waypoints_*.json (e.g. waypoints_thumbs_up.json)')
  ap.add_argument('--backend', choices=('direct', 'crf'), default='direct',
                  help='UR5 transport: direct TCP 30002/30003 (default) or CERN CRF server')
  ap.add_argument('--ur5-ip', default=ur5_direct.DEFAULT_UR5_IP,
                  help=f'UR5 IP for --backend direct (default: {ur5_direct.DEFAULT_UR5_IP})')
  ap.add_argument('--host', default='127.0.0.1', help='CRF URPathFollowerPoint host for --backend crf (default: 127.0.0.1)')
  ap.add_argument('--port', type=int, default=9001, help='CRF URPathFollowerPoint TCP port for --backend crf (default: 9001)')
  ap.add_argument('--orca-model', default=None, help='Optional orca_core model path (e.g. models/v2/orcahand-right)')
  ap.add_argument('--hand-backend', choices=('usb', 'crf'), default='usb',
                  help='ORCA Hand transport: usb (direct orca_core, default) or crf (OrcaHandPoint TCP)')
  ap.add_argument('--hand-host', default='127.0.0.1', help='CRF OrcaHandPoint host for --hand-backend crf (default: 127.0.0.1)')
  ap.add_argument('--hand-port', type=int, default=9002, help='CRF OrcaHandPoint TCP port for --hand-backend crf (default: 9002)')
  ap.add_argument('--speed-scale', type=float, default=0.15, help='UR5 speed scale 0.05..1.0 (default: 0.15 = 15%%)')
  ap.add_argument('--max-current-ma', type=float, default=None, help='Override XC330 Goal Current (mA) for all fingers')
  ap.add_argument('--arm-only', action='store_true', help='Only connect/command UR5 (skip orca_core)')
  ap.add_argument('--hand-only', action='store_true', help='Only connect/command ORCA Hand via orca_core (skip UR5)')
  ap.add_argument('--offline', action='store_true', help='Offline dry-run: validate waypoints/ROM/preset with zero TCP/USB connections')
  ap.add_argument('--calibrated', action='store_true', help='Load bench-calibrated trajectory from trajectories/calibrated/')
  ap.add_argument('--continuous', action='store_true',
                  help='Coordinated arm+hand motion without inter-waypoint pauses (virtual CRF sim only until closure waypoints are interlocked)')
  ap.add_argument('--ramp-hand', action='store_true',
                  help='Stream smoothstep finger ramps over each waypoint duration (opt-in)')
  mode = ap.add_mutually_exclusive_group()
  mode.add_argument('--dry-run', action='store_true', help='Read-only check: connect, compare live state, ZERO motion (default)')
  mode.add_argument('--step-by-step', action='store_true', help='Prompt before EVERY waypoint (recommended for bringup)')
  mode.add_argument('--run', action='store_true', help='Execute full waypoint sequence continuously')
  args = ap.parse_args(argv)

  if args.offline:
    args.dry_run = True
  elif not (args.dry_run or args.step_by_step or args.run):
    args.dry_run = True

  if args.continuous and not args.run:
    ap.error('--continuous can only be used with --run (after verifying safe --step-by-step bring-up)')
  if args.continuous and (args.backend == 'direct' or args.host not in ('127.0.0.1', 'localhost')):
    ap.error('--continuous is blocked on real UR5 hardware until closure waypoints are interlocked (use --step-by-step or --run without --continuous)')

  task_path = resolve_task_path(args.task, calibrated=args.calibrated)
  wps: list[dict[str, Any]] = json.loads(task_path.read_text(encoding='utf-8'))
  errors = validate_waypoints(wps)
  cur_limit = _infer_preset(task_path, args.max_current_ma)
  mode_label = 'OFFLINE DRY-RUN' if args.offline else ('DRY-RUN' if args.dry_run else ('STEP' if args.step_by_step else 'RUN'))
  print(f'Loaded {len(wps)} waypoints from {task_path} | backend={args.backend.upper()} | mode={mode_label}')
  print(f'UR5 speed_scale={args.speed_scale:.2f} | XC330 current preset={cur_limit}')

  if errors:
    print(f'\n[VALIDATION FAILED] {len(errors)} issue(s) found:')
    for err in errors:
      print(f'  - {err}')
    return 1

  if args.offline:
    print('\n[OFFLINE DRY-RUN COMPLETE] Zero hardware connections, zero motion. Waypoints verified:')
    for i, w in enumerate(wps, 1):
      qd = [round(math.degrees(x), 1) for x in w['q_arm']]
      print(f'  [{i:2d}/{len(wps)}] {w["name"]:22s} dur={w.get("duration", 0.5):.2f}s | q_arm(deg)={qd}')
    return 0

  ur5: DirectUr5Client | CrfUr5Client | None = None
  orca: Any = None
  try:
    if not args.hand_only:
      if args.backend == 'direct':
        ur5 = DirectUr5Client(ip=args.ur5_ip)
        print(f'Connected to UR5 directly at {args.ur5_ip} (ports 30002/30003)')
      else:
        ur5 = CrfUr5Client(host=args.host, port=args.port)
        print(f'Connected to CRF UR5 at {args.host}:{args.port}')
      q_live = ur5.get_joint_positions()
      q_deg = [round(math.degrees(x), 2) for x in q_live]
      print(f'  Live UR5 q_arm (deg): {q_deg}')
      if wps:
        wp0_deg = [round(math.degrees(x), 2) for x in wps[0]['q_arm']]
        max_diff = max(abs(a - b) for a, b in zip(q_deg, wp0_deg))
        print(f'  WP[1] {wps[0]["name"]} (deg): {wp0_deg}  (max joint delta = {max_diff:.1f} deg)')

    if not args.arm_only:
      if args.hand_backend == 'crf':
        try:
          from hardware.crf_orca_hand_point import CrfOrcaHandClient
        except ImportError:
          from crf_orca_hand_point import CrfOrcaHandClient  # type: ignore
        orca = CrfOrcaHandClient(host=args.hand_host, port=args.hand_port, dry_run=args.dry_run)
        print(f'Connected to CRF OrcaHandPoint at {args.hand_host}:{args.hand_port}.', orca.get_summary())
      else:
        orca = OrcaHandBridge(model_path=args.orca_model, dry_run=args.dry_run)
        print('Connected to ORCA Hand v2 via orca_core.', orca.get_summary())

    if args.dry_run:
      print('\n[DRY-RUN COMPLETE] Zero motion commanded. Waypoints verified:')
      for i, w in enumerate(wps, 1):
        qd = [round(math.degrees(x), 1) for x in w['q_arm']]
        print(f'  [{i:2d}/{len(wps)}] {w["name"]:22s} dur={w.get("duration", 0.5):.2f}s | q_arm(deg)={qd}')
      return 0

    if ur5 is not None:
      ur5.lock_control()
      ur5.set_profile_limits(args.speed_scale)
    if orca is not None:
      orca.set_current_limit(cur_limit)
      if hasattr(orca, 'arm'):
        orca.arm()

    holding = False
    for i, w in enumerate(wps, 1):
      nm = w['name']
      q_arm = [float(x) for x in w['q_arm']]
      q_deg = [round(math.degrees(x), 1) for x in q_arm]
      dur = max(0.05, float(w.get('duration', 0.5)))

      if args.step_by_step:
        ans = input(f'\n[{i}/{len(wps)}] {nm} (q_deg={q_deg}) -> [Enter]=go, [s]=softStop, [q]=quit: ').strip().lower()
        if ans in ('s', 'q'):
          safe_stop(ur5, orca, holding=holding)
          print('Sent safe_stop to UR5 + ORCA Hand — aborting sequence.')
          break

      print(f'-> [{i}/{len(wps)}] {nm} (dur={dur:.2f}s)')
      ramp_s = dur if args.ramp_hand else 0.0
      if args.continuous and ur5 is not None and orca is not None and 'hand' in w:
        import threading
        errs: list[Exception] = []
        def _run_hand(hand_cmd=w['hand']):
          try:
            orca.command_hand_rad(hand_cmd)
          except Exception as exc:
            errs.append(exc)
        t_hand = threading.Thread(target=_run_hand, daemon=True)
        t_hand.start()
        ur5.move_joints(q_arm)
        t_hand.join()
        if errs:
          raise errs[0]
      else:
        # Safety-first bring-up mode: move arm & verify PID <= 0.005 rad before closing hand
        if ur5 is not None:
          ur5.move_joints(q_arm)
        if orca is not None and 'hand' in w:
          if ramp_s > 0.0 and hasattr(orca, 'command_hand_rad'):
            try:
              orca.command_hand_rad(w['hand'], ramp_s=ramp_s)
            except TypeError:
              orca.command_hand_rad(w['hand'])
          else:
            orca.command_hand_rad(w['hand'])
          # Heuristic holding tracker for drop-proof safe_stop
          mcp_vals = [float(w['hand'].get(j, 0.0)) for j in ('index_mcp', 'middle_mcp', 'ring_mcp')]
          holding = (sum(mcp_vals) / max(1, len(mcp_vals))) >= 0.45
          if not args.continuous and ramp_s <= 0.0:
            time.sleep(min(1.5, max(0.25, dur)))
        elif ur5 is None and not args.continuous:
          time.sleep(dur)
      if orca is not None:
        print('  ', orca.get_summary())

    print('\nSequence finished cleanly.')
    return 0
  except KeyboardInterrupt:
    print('\n[Ctrl+C] Sending safe_stop to UR5 + ORCA Hand!')
    safe_stop(ur5, orca, holding=locals().get('holding', False))
    return 130
  except Exception as exc:
    print(f'\n[ABORT] {exc} — sending safe_stop to UR5 + ORCA Hand!')
    safe_stop(ur5, orca, holding=locals().get('holding', False))
    raise
  finally:
    if ur5 is not None:
      ur5.close()
    if orca is not None:
      orca.close()


if __name__ == '__main__':
  sys.exit(main())
