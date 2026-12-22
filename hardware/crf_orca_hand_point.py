#!/usr/bin/env python3
"""CRF-compatible OrcaHandCommunicationPoint TCP/JSON server (PacketType 801).

Speaks CERN CRF's exact PacketSocket framing (`~~~~~~` + 16-byte `<HIqBB` header + JSON body)
with PriorityAccessCommunicationPoint semantics (`lockControl`, `unlockControl`, `getStatus`)
so ANY CRF arm client (UR5, KUKA, Kinova, etc.) can control the ORCA Hand v2.1 uniformly.

Backends:
  --backend mock     : Lightweight in-memory 17-DOF ORCA Hand (zero USB / zero MuJoCo; instant CI tests)
  --backend sim      : MuJoCo + OrcaDynamixelController 17-motor simulation (offline physics + currents)
  --backend hardware : Physical ORCA Hand v2.1 via orcahand/orca_core (Mode 5 current_based_position)

Examples:
  # 1. Start offline simulated CRF OrcaHandPoint on port 9002
  python hardware/crf_orca_hand_point.py --backend sim --port 9002

  # 2. Start physical ORCA Hand CRF server on port 9002
  python hardware/crf_orca_hand_point.py --backend hardware --port 9002
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
import socket
import socketserver
import struct
import sys
import threading
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
  sys.path.insert(0, str(ROOT))

from hardware import crf_orca_coordinator as coord

JSON_PACKET_TYPE = coord.JSON_PACKET_TYPE  # 801
SYNC_BYTES = coord.SYNC_BYTES              # b'~~~~~~'
MAX_CURRENT_MA = 880.0

ORCA_JOINTS = (
    'wrist',
    'thumb_cmc', 'thumb_abd', 'thumb_mcp', 'thumb_dip',
    'index_abd', 'index_mcp', 'index_pip',
    'middle_abd', 'middle_mcp', 'middle_pip',
    'ring_abd', 'ring_mcp', 'ring_pip',
    'pinky_abd', 'pinky_mcp', 'pinky_pip',
)

# Simple IGripper-compatible 0..100% power-grasp interpolation targets (sim rad)
_GRIPPER_CLOSE_RAD = {
    'thumb_cmc': -0.55, 'thumb_abd': 0.25, 'thumb_mcp': 0.85, 'thumb_dip': 0.90,
    'index_mcp': 1.25, 'index_pip': 1.25,
    'middle_mcp': 1.30, 'middle_pip': 1.30,
    'ring_mcp': 1.30, 'ring_pip': 1.30,
    'pinky_mcp': 1.30, 'pinky_pip': 1.30,
}


def pack_crf_json(payload: dict[str, Any]) -> bytes:
  body = json.dumps(payload, allow_nan=False).encode('utf-8')
  ts, wid = 0, 0
  crc = (JSON_PACKET_TYPE + len(body) + ts + wid) % 255
  hdr = struct.pack('<HIqBB', JSON_PACKET_TYPE, len(body), ts, wid, crc)
  return SYNC_BYTES + hdr + body


def recv_crf_json(sock: socket.socket) -> dict[str, Any]:
  sync = b''
  while sync != SYNC_BYTES:
    sync = (sync + coord._recv_exact(sock, 1))[-6:]
  _, length, _, _, _ = struct.unpack('<HIqBB', coord._recv_exact(sock, 16))
  return json.loads(coord._recv_exact(sock, length).decode('utf-8'))


def _clamp_deg_dict(deg_map: dict[str, float]) -> dict[str, float]:
  orca_real = coord._load_orca_real()
  out: dict[str, float] = {}
  for j, v in deg_map.items():
    if j in orca_real.ROM_DEG:
      lo, hi = orca_real.ROM_DEG[j]
      out[j] = max(lo, min(hi, float(v)))
    else:
      out[j] = float(v)
  return out


class MockOrcaBackend:
  """In-memory 17-DOF ORCA Hand backend for fast offline CRF testing."""

  def __init__(self) -> None:
    self.positions_deg: dict[str, float] = {j: 0.0 for j in ORCA_JOINTS}
    self.commanded_positions_deg: dict[str, float] = {j: 0.0 for j in ORCA_JOINTS}
    self.current_limits_ma: dict[str, float] = {j: 350.0 for j in ORCA_JOINTS}
    self.percentage_pos: float = 0.0
    self.stopped: bool = False
    self.armed: bool = True

  def arm(self, limits: float | dict[str, float] | None = None) -> None:
    if limits is not None:
      self.set_current_limits(limits)
    self.armed = True
    self.stopped = False

  def disable_torque(self) -> None:
    self.armed = False
    self.stopped = True

  def set_current_limits(self, limits: float | dict[str, float]) -> None:
    if isinstance(limits, dict):
      for j, v in limits.items():
        if j in self.current_limits_ma:
          self.current_limits_ma[j] = max(50.0, min(float(v), MAX_CURRENT_MA))
    else:
      val = max(50.0, min(float(limits), MAX_CURRENT_MA))
      for j in self.current_limits_ma:
        self.current_limits_ma[j] = val

  def set_joint_positions_deg(self, pos_deg: dict[str, float]) -> None:
    if not self.armed:
      raise RuntimeError('ORCA Hand backend is DISARMED (call arm first)')
    self.stopped = False
    for j, v in _clamp_deg_dict(pos_deg).items():
      if j in self.positions_deg:
        self.commanded_positions_deg[j] = v
        self.positions_deg[j] = v

  def set_percentage_pos(self, pct: float) -> None:
    s = max(0.0, min(100.0, float(pct))) / 100.0
    self.percentage_pos = s * 100.0
    rad = {j: _GRIPPER_CLOSE_RAD.get(j, 0.0) * s for j in ORCA_JOINTS}
    self.set_joint_positions_deg(coord.sim_hand_rad_to_real_deg(rad))

  def stop(self, holding: bool = False, hold_current_ma: float = 200.0) -> None:
    self.stopped = True

  def get_status(self) -> dict[str, Any]:
    return {
        'backend': 'mock',
        'armed': self.armed,
        'jointPositionsDeg': dict(self.positions_deg),
        'commandedPositionsDeg': dict(self.commanded_positions_deg),
        'currentLimitsMa': dict(self.current_limits_ma),
        'motorCurrentsMa': {j: 0.0 for j in ORCA_JOINTS},
        'telemetryTimestampS': time.time(),
        'telemetryValid': True,
        'telemetryError': '',
        'percentagePosition': self.percentage_pos,
        'stopped': self.stopped,
    }

  def close(self) -> None:
    pass


class SimOrcaBackend(MockOrcaBackend):
  """MuJoCo + OrcaDynamixelController backend for physics-backed offline CRF testing."""

  def __init__(self) -> None:
    super().__init__()
    import mujoco
    from simulation import rj45_workshop
    from workbench_dynamixel import dynamixel_model as dxl

    self._mj = mujoco
    self.cell = rj45_workshop.Cell()
    self.model = self.cell.model
    self.data = mujoco.MjData(self.model)
    self.motors = dxl.OrcaDynamixelController(self.cell, model=self.model)
    self.cell.pose(self.data, self.cell.home, {j: 0.0 for j in ORCA_JOINTS})
    mujoco.mj_forward(self.model, self.data)
    self._sync_telemetry()

  def _deg_to_sim_rad(self, pos_deg: dict[str, float]) -> dict[str, float]:
    orca_real = coord._load_orca_real()
    out: dict[str, float] = {}
    for j, deg in pos_deg.items():
      sign = -1.0 if j in orca_real.FLIPPED else 1.0
      out[j] = math.radians(float(deg) * sign)
    return out

  def _sync_telemetry(self) -> None:
    orca_real = coord._load_orca_real()
    sim_q = {j: float(self.data.qpos[self.cell.qhand[j]]) for j in ORCA_JOINTS}
    self.positions_deg = {j: round(v, 3) for j, v in orca_real.to_real(sim_q).items()}
    telem = self.motors.get_telemetry(self.data)
    self._currents_ma = {row.joint: round(row.present_current_ma, 1) for row in telem}

  def set_current_limits(self, limits: float | dict[str, float]) -> None:
    super().set_current_limits(limits)
    groups = {}
    for g in ('thumb', 'index', 'middle', 'ring', 'pinky'):
      vals = [v for j, v in self.current_limits_ma.items() if j.startswith(g + '_')]
      groups[g] = min(vals) if vals else 350.0
    self.motors.set_group_currents(groups)

  def set_joint_positions_deg(self, pos_deg: dict[str, float]) -> None:
    super().set_joint_positions_deg(pos_deg)
    sim_rad = self._deg_to_sim_rad(self.positions_deg)
    for j, val in sim_rad.items():
      if j in self.cell.uhand:
        self.data.ctrl[self.cell.uhand[j]] = val
    # Step 150 ms of MuJoCo physics so fingers settle to commanded pose
    steps = max(1, round(0.15 / self.model.opt.timestep))
    for _ in range(steps):
      self._mj.mj_step(self.model, self.data)
    self._sync_telemetry()

  def get_status(self) -> dict[str, Any]:
    st = super().get_status()
    st['backend'] = 'sim'
    st['motorCurrentsMa'] = dict(self._currents_ma)
    return st


class HardwareOrcaBackend(MockOrcaBackend):
  """Physical ORCA Hand v2.1 backend via orca_core (Mode 5 current_based_position).

  Starts DISARMED (zero torque) until arm() is explicitly called.
  """

  def __init__(self, model_path: str | None = None, bridge: coord.OrcaHandBridge | None = None) -> None:
    super().__init__()
    self.armed = False
    self.bridge = bridge or coord.OrcaHandBridge(model_path=model_path, dry_run=False, auto_arm=False)

  def arm(self, limits: float | dict[str, float] | None = None) -> None:
    if limits is not None:
      super().set_current_limits(limits)
    self.bridge.arm(dict(self.current_limits_ma))
    self.armed = True
    self.stopped = False

  def disable_torque(self) -> None:
    self.bridge.disable_torque()
    self.armed = False
    self.stopped = True

  def set_current_limits(self, limits: float | dict[str, float]) -> None:
    super().set_current_limits(limits)
    self.bridge.set_current_limit(dict(self.current_limits_ma))

  def set_joint_positions_deg(self, pos_deg: dict[str, float]) -> None:
    if not self.armed:
      raise RuntimeError('HardwareOrcaBackend is DISARMED — call arm before commanding motion')
    super().set_joint_positions_deg(pos_deg)
    self.bridge.command_hand_deg(dict(self.commanded_positions_deg))

  def stop(self, holding: bool = False, hold_current_ma: float = 200.0) -> None:
    self.stopped = True
    self.bridge.stop(holding=holding, hold_current_ma=hold_current_ma)

  def get_status(self) -> dict[str, Any]:
    st = super().get_status()
    st['backend'] = 'hardware'
    st['armed'] = self.armed
    st['telemetryTimestampS'] = time.time()
    errors: list[str] = []
    try:
      meas = self.bridge.get_joint_positions_deg()
      st['jointPositionsDeg'] = {k: round(float(v), 3) for k, v in meas.items()}
      self.positions_deg.update(st['jointPositionsDeg'])
    except Exception as exc:
      errors.append(f'pos: {exc}')
    try:
      cur = self.bridge.get_motor_currents_ma()
      st['motorCurrentsMa'] = {k: round(float(v), 1) for k, v in cur.items()}
    except Exception as exc:
      st['motorCurrentsMa'] = {}
      errors.append(f'cur: {exc}')
    st['telemetryValid'] = len(errors) == 0
    st['telemetryError'] = '; '.join(errors)
    return st

  def close(self) -> None:
    self.bridge.close()
    self.armed = False


class OrcaHandManager:
  """Priority-access manager mirroring CERN CRF GripperManager."""

  def __init__(self, backend: MockOrcaBackend) -> None:
    self.backend = backend
    self._lock = threading.Lock()
    self._owner_priority: int | None = None
    self._owner_conn_id: int | None = None

  def _check_priority(self, priority: int) -> str | None:
    if self._owner_priority is None:
      return 'Control is not locked (call lockControl first)'
    if int(priority) != self._owner_priority:
      return f'Control locked by priority {self._owner_priority}, not {priority}'
    return None

  def handle(self, req: dict[str, Any], conn_id: int | None = None) -> dict[str, Any]:
    cmd = req.get('command', '')
    with self._lock:
      if cmd == 'getStatus':
        st = self.backend.get_status()
        st['lockedPriority'] = self._owner_priority
        return {'command': 'reply', 'replyCommand': cmd, 'message': st}

      if cmd == 'lockControl':
        prio = int(req.get('priority', 1))
        if self._owner_priority is None or prio <= self._owner_priority:
          self._owner_priority = prio
          self._owner_conn_id = conn_id
          return {'command': 'reply', 'replyCommand': cmd, 'message': True}
        return {'command': 'error', 'replyCommand': cmd, 'message': f'Locked by higher priority {self._owner_priority}'}

      if cmd == 'unlockControl':
        prio = int(req.get('priority', 1))
        if self._owner_priority == prio:
          self._owner_priority = None
          self._owner_conn_id = None
          return {'command': 'reply', 'replyCommand': cmd, 'message': True}
        return {'command': 'error', 'replyCommand': cmd, 'message': 'Not lock owner'}

      if cmd in ('arm', 'disableTorque', 'setJointPositions', 'setCurrentLimits', 'setPosition', 'stop'):
        prio = int(req.get('priority', 1))
        err = self._check_priority(prio)
        if err is not None:
          return {'command': 'error', 'replyCommand': cmd, 'message': err}

        try:
          if cmd == 'arm':
            self.backend.arm(req.get('limits_ma'))
          elif cmd == 'disableTorque':
            self.backend.disable_torque()
          elif cmd == 'setCurrentLimits':
            self.backend.set_current_limits(req['limits_ma'])
          elif cmd == 'setJointPositions':
            units = req.get('units', 'rad')
            pos = req['positions']
            deg = coord.sim_hand_rad_to_real_deg(pos) if units == 'rad' else _clamp_deg_dict(pos)
            self.backend.set_joint_positions_deg(deg)
          elif cmd == 'setPosition':
            self.backend.set_percentage_pos(float(req['percentagePos']))
          elif cmd == 'stop':
            self.backend.stop(
                holding=bool(req.get('holding', False)),
                hold_current_ma=float(req.get('holdCurrentMa', 200.0)),
            )
          return {'command': 'reply', 'replyCommand': cmd, 'message': True}
        except Exception as exc:
          return {'command': 'error', 'replyCommand': cmd, 'message': str(exc)}

      return {'command': 'error', 'replyCommand': cmd, 'message': f'Unknown command: {cmd}'}

  def on_socket_closed(self, conn_id: int | None = None) -> None:
    """Only stop & unlock if the disconnecting socket actually owned the control lock."""
    with self._lock:
      if conn_id is None or (self._owner_conn_id is not None and conn_id == self._owner_conn_id):
        self.backend.stop(holding=False)
        self._owner_priority = None
        self._owner_conn_id = None

  def on_all_sockets_closed(self) -> None:
    self.on_socket_closed(conn_id=None)


class _OrcaPointHandler(socketserver.BaseRequestHandler):
  def handle(self) -> None:
    manager: OrcaHandManager = self.server.manager  # type: ignore[attr-defined]
    conn_id = id(self.request)
    try:
      while True:
        req = recv_crf_json(self.request)
        rep = manager.handle(req, conn_id=conn_id)
        self.request.sendall(pack_crf_json(rep))
    except (ConnectionError, OSError):
      pass
    finally:
      manager.on_socket_closed(conn_id=conn_id)


class OrcaHandPointServer(socketserver.ThreadingTCPServer):
  allow_reuse_address = True
  daemon_threads = True

  def __init__(self, addr: tuple[str, int], backend: MockOrcaBackend):
    self.manager = OrcaHandManager(backend)
    super().__init__(addr, _OrcaPointHandler)


class CrfOrcaHandClient:
  """Thin CRF TCP/JSON client for OrcaHandPointServer (same framing as CrfUr5Client)."""

  def __init__(self, host: str = '127.0.0.1', port: int = 9002, priority: int = 1,
               dry_run: bool = False, timeout_s: float = 5.0):
    self.host = host
    self.port = port
    self.priority = priority
    self.dry_run = dry_run
    self.sock = socket.create_connection((host, port), timeout=timeout_s)
    self.sock.settimeout(timeout_s)
    self.locked = False
    if not dry_run:
      self.lock_control()

  def send(self, payload: dict[str, Any]) -> dict[str, Any]:
    self.sock.sendall(pack_crf_json(payload))
    return recv_crf_json(self.sock)

  def lock_control(self) -> dict[str, Any]:
    rep = self.send({'command': 'lockControl', 'priority': self.priority})
    if rep.get('command') == 'error':
      raise RuntimeError(f'CRF OrcaHand lockControl failed: {rep.get("message")}')
    self.locked = True
    return rep

  def arm(self, limit_ma: float | dict[str, float] | None = None) -> None:
    if self.dry_run:
      return
    rep = self.send({'command': 'arm', 'priority': self.priority, 'limits_ma': limit_ma})
    if rep.get('command') == 'error':
      raise RuntimeError(f'CRF OrcaHand arm failed: {rep.get("message")}')

  def stop(self, holding: bool = False, hold_current_ma: float = 200.0) -> None:
    if self.dry_run:
      return
    try:
      self.send({
          'command': 'stop',
          'priority': self.priority,
          'holding': bool(holding),
          'holdCurrentMa': float(hold_current_ma),
      })
    except Exception:
      pass

  def disable_torque(self) -> None:
    if self.dry_run:
      return
    rep = self.send({'command': 'disableTorque', 'priority': self.priority})
    if rep.get('command') == 'error':
      raise RuntimeError(f'CRF OrcaHand disableTorque failed: {rep.get("message")}')

  def set_current_limit(self, limit_ma: float | dict[str, float]) -> None:
    if self.dry_run:
      return
    rep = self.send({'command': 'setCurrentLimits', 'priority': self.priority, 'limits_ma': limit_ma})
    if rep.get('command') == 'error':
      raise RuntimeError(f'CRF OrcaHand setCurrentLimits failed: {rep.get("message")}')

  def command_hand_rad(self, hand_rad: dict[str, float]) -> None:
    if self.dry_run:
      return
    rep = self.send({
        'command': 'setJointPositions',
        'priority': self.priority,
        'units': 'rad',
        'positions': {j: float(v) for j, v in hand_rad.items()},
    })
    if rep.get('command') == 'error':
      raise RuntimeError(f'CRF OrcaHand setJointPositions failed: {rep.get("message")}')

  def set_percentage_pos(self, pct: float) -> None:
    if self.dry_run:
      return
    rep = self.send({'command': 'setPosition', 'priority': self.priority, 'percentagePos': float(pct)})
    if rep.get('command') == 'error':
      raise RuntimeError(f'CRF OrcaHand setPosition failed: {rep.get("message")}')

  def get_status(self) -> dict[str, Any]:
    rep = self.send({'command': 'getStatus'})
    return rep.get('message', rep)

  def get_summary(self) -> str:
    try:
      st = self.get_status()
      cur = st.get('motorCurrentsMa', {})
      if isinstance(cur, dict) and cur:
        pk = max(abs(float(v)) for v in cur.values())
        tot = sum(abs(float(v)) for v in cur.values())
        return f'CRF ORCA ({st.get("backend", "?")}): peak={pk:.0f}mA total={tot:.0f}mA'
    except Exception:
      pass
    return ''

  def close(self) -> None:
    if self.locked:
      try:
        self.send({'command': 'stop', 'priority': self.priority})
        self.send({'command': 'unlockControl', 'priority': self.priority})
      except Exception:
        pass
      self.locked = False
    try:
      self.sock.close()
    except Exception:
      pass


def main(argv: list[str] | None = None) -> int:
  ap = argparse.ArgumentParser(description='CERN CRF-compatible OrcaHandCommunicationPoint TCP/JSON server')
  ap.add_argument('--host', default='127.0.0.1', help='Bind address (default: 127.0.0.1)')
  ap.add_argument('--port', type=int, default=9002, help='TCP port (default: 9002)')
  ap.add_argument('--backend', choices=('mock', 'sim', 'hardware'), default='sim',
                  help='Hand backend: sim (MuJoCo, default), mock (in-memory), or hardware (orca_core USB)')
  ap.add_argument('--orca-model', default=None, help='Optional orca_core model path for --backend hardware')
  args = ap.parse_args(argv)

  if args.backend == 'mock':
    backend: MockOrcaBackend = MockOrcaBackend()
  elif args.backend == 'sim':
    backend = SimOrcaBackend()
  else:
    backend = HardwareOrcaBackend(model_path=args.orca_model)

  with OrcaHandPointServer((args.host, args.port), backend) as srv:
    print(f'CRF OrcaHandPoint ({args.backend}) listening on {args.host}:{srv.server_address[1]}', flush=True)
    try:
      srv.serve_forever()
    except KeyboardInterrupt:
      print('\nShutting down CRF OrcaHandPoint.')
    finally:
      backend.close()
  return 0


if __name__ == '__main__':
  sys.exit(main())
