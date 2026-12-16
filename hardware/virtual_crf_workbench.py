#!/usr/bin/env python3
"""Physics-in-the-loop Virtual CRF Workbench (shared MuJoCo 5-station scene).

Runs TWO authentic CERN CRF TCP/JSON Packet-801 servers backed by ONE shared MuJoCo
simulation (`rj45_workshop.Cell` + `OrcaDynamixelController`):
  - Arm server  (default port 9001): CRF RobotPathFollowerPoint (`getStatus`, `lockControl`, `appendPath`, `softStop`, ...)
  - Hand server (default port 9002): CRF OrcaHandPoint (`getStatus`, `lockControl`, `setCurrentLimits`, `setJointPositions`, `setPosition`, `stop`)

Any arm-agnostic CRF client (such as `hardware/crf_orca_coordinator.py --backend crf --hand-backend crf`)
drives real MuJoCo contacts, wire cutting, bolt screwing, drill lifting/triggering, and RJ45 unplug/replug
exclusively through live CRF TCP sockets!

Example:
  # Terminal 1: Start Virtual CRF Workbench (ports 9001 + 9002)
  python hardware/virtual_crf_workbench.py

  # Terminal 2: Run any workbench task through CRF TCP
  python hardware/crf_orca_coordinator.py --task waypoints_cut.json --backend crf --hand-backend crf --run
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path
import sys
import threading
from typing import Any

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
  sys.path.insert(0, str(ROOT))

from hardware import crf_orca_coordinator as coord
from hardware import crf_orca_hand_point as hand_pt
from hardware import crf_ur5_sim_point as arm_pt
from simulation import bench, rj45_workshop
from workbench_dynamixel import dynamixel_model as dxl


class SharedMuJoCoWorkbench:
  """Thread-safe MuJoCo 5-station workbench shared between CRF Arm and CRF Hand servers."""

  def __init__(self, initial_q_arm: list[float] | None = None, realtime: bool = False) -> None:
    self.lock = threading.Lock()
    self.realtime = realtime
    self.cell = rj45_workshop.Cell()
    self.model = self.cell.model
    self.data = mujoco.MjData(self.model)
    self.motors = dxl.OrcaDynamixelController(self.cell, model=self.model)
    self.reset(initial_q_arm)

  def reset(self, initial_q_arm: list[float] | None = None,
            initial_hand: dict[str, float] | None = None) -> None:
    with self.lock:
      mujoco.mj_resetData(self.model, self.data)
      rj45_workshop.reset_workpiece(self.model, self.data)
      q0 = self.cell.home if initial_q_arm is None else np.asarray(initial_q_arm, dtype=float)
      h0 = {j: 0.0 for j in hand_pt.ORCA_JOINTS} if initial_hand is None else dict(initial_hand)
      self.cell.pose(self.data, q0, h0)
      mujoco.mj_forward(self.model, self.data)
      self.wire_cut = False
      self.drill_z0 = float(self.data.body('dewalt_drill').xpos[2])
      self.peak_drill_lift_mm = 0.0
      self.peak_drill_trigger_mm = 0.0
      self.peak_rj45_pull_mm = 0.0
      self.current_limits_ma: dict[str, float] = {j: 350.0 for j in hand_pt.ORCA_JOINTS}
      self.percentage_pos = 0.0
      self.hand_stopped = False

  def _step_once(self) -> None:
    mujoco.mj_step(self.model, self.data)
    if bench.update(self.model, self.data):
      self.wire_cut = True
    lift_mm = (float(self.data.body('dewalt_drill').xpos[2]) - self.drill_z0) * 1000.0
    trig_mm = float(self.data.joint('dewalt_trigger_slide').qpos[0]) * 1000.0
    self.peak_drill_lift_mm = max(self.peak_drill_lift_mm, lift_mm)
    self.peak_drill_trigger_mm = max(self.peak_drill_trigger_mm, trig_mm)
    rj = rj45_workshop.rj45_metrics(self.model, self.data)
    self.peak_rj45_pull_mm = max(self.peak_rj45_pull_mm, float(rj['pull_mm']))

  def _step_smooth(self, ctrl_idx, start: np.ndarray, tgt: np.ndarray, steps: int) -> None:
    import time
    chunk = 16  # ~16 ms sim chunks so 30-60 FPS passive viewer sees smooth motion
    t0 = time.monotonic()
    for k in range(1, steps + 1):
      u = bench.cell.smooth(k / steps)
      self.data.ctrl[ctrl_idx] = start + u * (tgt - start)
      self._step_once()
      if self.realtime and (k % chunk == 0 or k == steps):
        self.lock.release()
        try:
          target_wall = t0 + k * self.model.opt.timestep
          rem = target_wall - time.monotonic()
          if rem > 0:
            time.sleep(rem)
        finally:
          self.lock.acquire()

  def move_arm_to(self, q_target: list[float], max_vel: float = 0.8) -> None:
    tgt = np.asarray(q_target, dtype=float)
    with self.lock:
      start = np.asarray(self.data.ctrl[self.cell.uarm], dtype=float).copy()
      dq = float(np.max(np.abs(tgt - start)))
      dur = max(0.08, min(1.0, dq / max(0.25, float(max_vel))))
      steps = max(1, round(dur / self.model.opt.timestep))
      self._step_smooth(self.cell.uarm, start, tgt, steps)
      for _ in range(40):
        if float(np.max(np.abs(self.data.qpos[self.cell.qarm] - tgt))) <= 0.004:
          break
        self._step_once()

  def set_hand_current_limits(self, limits: float | dict[str, float]) -> None:
    with self.lock:
      if isinstance(limits, dict):
        for j, v in limits.items():
          if j in self.current_limits_ma:
            self.current_limits_ma[j] = max(50.0, min(float(v), hand_pt.MAX_CURRENT_MA))
      else:
        val = max(50.0, min(float(limits), hand_pt.MAX_CURRENT_MA))
        for j in self.current_limits_ma:
          self.current_limits_ma[j] = val
      groups = {}
      for g in ('thumb', 'index', 'middle', 'ring', 'pinky'):
        vals = [v for j, v in self.current_limits_ma.items() if j.startswith(g + '_')]
        groups[g] = min(vals) if vals else 350.0
      self.motors.set_group_currents(groups)

  def move_hand_deg(self, pos_deg: dict[str, float], duration_s: float = 0.45) -> None:
    clamped = hand_pt._clamp_deg_dict(pos_deg)
    orca_real = coord._load_orca_real()
    with self.lock:
      self.hand_stopped = False
      uhand = [self.cell.uhand[j] for j in hand_pt.ORCA_JOINTS]
      start = np.asarray(self.data.ctrl[uhand], dtype=float).copy()
      tgt = start.copy()
      for i, j in enumerate(hand_pt.ORCA_JOINTS):
        if j in clamped:
          sign = -1.0 if j in orca_real.FLIPPED else 1.0
          tgt[i] = math.radians(clamped[j] * sign)
      dq_hand = float(np.max(np.abs(tgt - start)))
      dur = 0.01 if dq_hand < 1e-4 else duration_s
      steps = max(1, round(dur / self.model.opt.timestep))
      self._step_smooth(uhand, start, tgt, steps)

  def get_arm_positions(self) -> list[float]:
    with self.lock:
      return [float(x) for x in self.data.qpos[self.cell.qarm]]

  def get_hand_status(self) -> dict[str, Any]:
    orca_real = coord._load_orca_real()
    with self.lock:
      sim_q = {j: float(self.data.qpos[self.cell.qhand[j]]) for j in hand_pt.ORCA_JOINTS}
      pos_deg = {j: round(v, 3) for j, v in orca_real.to_real(sim_q).items()}
      telem = self.motors.get_telemetry(self.data)
      currents = {row.joint: round(row.present_current_ma, 1) for row in telem}
      return {
          'backend': 'mujoco-workbench',
          'jointPositionsDeg': pos_deg,
          'currentLimitsMa': dict(self.current_limits_ma),
          'motorCurrentsMa': currents,
          'percentagePosition': self.percentage_pos,
          'stopped': self.hand_stopped,
      }

  def get_metrics(self) -> dict[str, Any]:
    with self.lock:
      rj = rj45_workshop.rj45_metrics(self.model, self.data)
      return {
          'wire_cut': self.wire_cut,
          'bolt_turn_deg': round(math.degrees(float(self.data.joint('sw_screw').qpos[0])), 1),
          'peak_drill_lift_mm': round(self.peak_drill_lift_mm, 1),
          'peak_drill_trigger_mm': round(self.peak_drill_trigger_mm, 1),
          'rj45_peak_pull_mm': round(self.peak_rj45_pull_mm, 1),
          'rj45_pull_mm': round(float(rj['pull_mm']), 2),
          'rj45_seated': bool(rj['seated_c0']),
      }


class _WorkbenchArmManager(arm_pt.Ur5Manager):
  """Ur5Manager subclass that drives SharedMuJoCoWorkbench on appendPath."""

  def __init__(self, wb: SharedMuJoCoWorkbench) -> None:
    super().__init__()
    self.wb = wb
    self._status['backend'] = 'mujoco-workbench'

  def handle(self, req: dict[str, Any], client: Any = None) -> dict[str, Any]:
    cmd = req.get('command', '')
    if cmd == 'getStatus':
      self._status['jointPositions'] = self.wb.get_arm_positions()
      return super().handle(req, client)
    if cmd == 'appendPath':
      rep = super().handle(req, client)
      if rep.get('command') == 'reply':
        pvel = self._status.get('profileVelocity') or [0.8]
        vel = max(pvel) if max(pvel) > 0.0 else 0.8
        for q_pt in req['data']:
          self.wb.move_arm_to([float(x) for x in q_pt], max_vel=vel)
        self._status['jointPositions'] = self.wb.get_arm_positions()
      return rep
    return super().handle(req, client)


class _WorkbenchHandBackend(hand_pt.MockOrcaBackend):
  """OrcaHand backend delegating all motion/currents to SharedMuJoCoWorkbench."""

  def __init__(self, wb: SharedMuJoCoWorkbench) -> None:
    super().__init__()
    self.wb = wb

  def set_current_limits(self, limits: float | dict[str, float]) -> None:
    self.wb.set_hand_current_limits(limits)

  def set_joint_positions_deg(self, pos_deg: dict[str, float]) -> None:
    self.wb.move_hand_deg(pos_deg)

  def set_percentage_pos(self, pct: float) -> None:
    s = max(0.0, min(100.0, float(pct))) / 100.0
    self.wb.percentage_pos = s * 100.0
    rad = {j: hand_pt._GRIPPER_CLOSE_RAD.get(j, 0.0) * s for j in hand_pt.ORCA_JOINTS}
    self.wb.move_hand_deg(coord.sim_hand_rad_to_real_deg(rad))

  def stop(self) -> None:
    self.wb.hand_stopped = True

  def get_status(self) -> dict[str, Any]:
    return self.wb.get_hand_status()


class VirtualCrfWorkbench:
  """Context manager running both CRF Arm + CRF Hand TCP servers on one shared MuJoCo scene."""

  def __init__(self, host: str = '127.0.0.1', arm_port: int = 9001, hand_port: int = 9002,
               initial_q_arm: list[float] | None = None, realtime: bool = False) -> None:
    self.wb = SharedMuJoCoWorkbench(initial_q_arm=initial_q_arm, realtime=realtime)
    self.arm_srv = arm_pt.Ur5SimPointServer((host, arm_port))
    self.arm_srv.manager = _WorkbenchArmManager(self.wb)
    self.hand_srv = hand_pt.OrcaHandPointServer((host, hand_port), _WorkbenchHandBackend(self.wb))
    self.arm_port = self.arm_srv.server_address[1]
    self.hand_port = self.hand_srv.server_address[1]
    self._threads: list[threading.Thread] = []

  def start(self) -> None:
    for srv in (self.arm_srv, self.hand_srv):
      t = threading.Thread(target=srv.serve_forever, daemon=True)
      t.start()
      self._threads.append(t)

  def close(self) -> None:
    for srv in (self.arm_srv, self.hand_srv):
      srv.shutdown()
      srv.server_close()

  def __enter__(self) -> VirtualCrfWorkbench:
    self.start()
    return self

  def __exit__(self, *_exc) -> None:
    self.close()


def main(argv: list[str] | None = None) -> int:
  ap = argparse.ArgumentParser(description='Physics-in-the-loop Virtual CRF Workbench (Arm 9001 + ORCA Hand 9002)')
  ap.add_argument('--host', default='127.0.0.1')
  ap.add_argument('--arm-port', type=int, default=9001)
  ap.add_argument('--hand-port', type=int, default=9002)
  ap.add_argument('--view', action='store_true', help='Open live 3D MuJoCo passive viewer while CRF servers run')
  args = ap.parse_args(argv)

  with VirtualCrfWorkbench(host=args.host, arm_port=args.arm_port, hand_port=args.hand_port, realtime=args.view) as cell:
    print(f'Virtual CRF Workbench ready | Arm={args.host}:{cell.arm_port} | ORCA Hand={args.host}:{cell.hand_port}', flush=True)
    try:
      if args.view:
        import time
        import mujoco.viewer
        with mujoco.viewer.launch_passive(cell.wb.model, cell.wb.data) as viewer:
          while viewer.is_running():
            with cell.wb.lock:
              viewer.sync()
            time.sleep(1.0 / 30.0)
      else:
        threading.Event().wait()
    except KeyboardInterrupt:
      print('\nShutting down Virtual CRF Workbench.')
  return 0


if __name__ == '__main__':
  sys.exit(main())
