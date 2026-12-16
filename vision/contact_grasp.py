"""Motor-current contact detection & vision-guided grasp state machine for ORCA Hand v2.1."""
from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from simulation import bench
from vision import stereo_servoing as vs
from vision.stereo_gantry import StereoWorkbenchCell
from workbench_dynamixel import dynamixel_model as dxl

ROOT = Path(__file__).resolve().parents[1]


@dataclass
class ContactGraspResult:
  status: str  # 'CONTACT_CONFIRMED' | 'MISSED_GRASP' | 'JAM_DETECTED'
  contacted_joints: list[str] = field(default_factory=list)
  peak_currents_ma: dict[str, float] = field(default_factory=dict)
  contact_time_s: float | None = None


def close_until_contact(
    cell: StereoWorkbenchCell,
    data: mujoco.MjData,
    motors: dxl.OrcaDynamixelController,
    q_arm: list[float] | np.ndarray,
    hand_start: dict[str, float],
    hand_target: dict[str, float],
    watch_joints: tuple[str, ...] = ('middle_mcp', 'ring_mcp', 'pinky_mcp', 'thumb_mcp'),
    contact_ma: float = 200.0,
    min_stall_rad: float = 0.20,
    min_contact_joints: int = 2,
    debounce_s: float = 0.02,
    jam_ma: float = 820.0,
    jam_s: float = 0.25,
    duration_s: float = 0.80,
    q_arm_start: list[float] | np.ndarray | None = None,
) -> ContactGraspResult:
  """Close ORCA fingers while monitoring XC330 current + joint tracking stall (q_tgt - q_act).

  Contact requires BOTH motor current >= contact_ma AND mechanical stall (q_target - q_actual >= min_stall_rad)
  on >= min_contact_joints fingers at the end of closure, cleanly separating a real grasped object
  from closing into empty air.
  """
  dt = float(cell.model.opt.timestep)
  steps = max(1, round(duration_s / dt))
  debounce_steps = max(1, round(debounce_s / dt))
  jam_steps = max(1, round(jam_s / dt))

  q_arm_tgt = np.asarray(q_arm, dtype=float)
  q_arm_0 = q_arm_tgt if q_arm_start is None else np.asarray(q_arm_start, dtype=float)
  uhand = [cell.uhand[j] for j in cell.uhand]
  h_names = list(cell.uhand)
  h0 = np.array([float(hand_start.get(j, 0.0)) for j in h_names], dtype=float)
  h1 = np.array([float(hand_target.get(j, 0.0)) for j in h_names], dtype=float)

  streak: dict[str, int] = {j: 0 for j in watch_joints}
  jam_streak: dict[str, int] = {j: 0 for j in h_names}
  contacted: set[str] = set()
  peak_ma: dict[str, float] = {j: 0.0 for j in h_names}
  contact_time_s: float | None = None

  for k in range(1, steps + 1):
    u = bench.cell.smooth(k / steps)
    data.ctrl[cell.uarm] = q_arm_0 + u * (q_arm_tgt - q_arm_0)
    data.ctrl[uhand] = h0 + u * (h1 - h0)
    mujoco.mj_step(cell.model, data)

    telem = motors.get_telemetry(data)
    cur_map = {row.joint: abs(float(row.present_current_ma)) for row in telem}
    for j, ma in cur_map.items():
      if j in peak_ma and ma > peak_ma[j]:
        peak_ma[j] = ma
      if j != 'wrist':
        if ma >= jam_ma:
          jam_streak[j] = jam_streak.get(j, 0) + 1
          if jam_streak[j] >= jam_steps:
            data.ctrl[uhand] = h0
            return ContactGraspResult(
                status='JAM_DETECTED',
                contacted_joints=sorted(contacted),
                peak_currents_ma={j: round(v, 1) for j, v in peak_ma.items()},
                contact_time_s=contact_time_s,
            )
        else:
          jam_streak[j] = 0

    for j in watch_joints:
      cmd_val = float(data.ctrl[cell.uhand[j]])
      act_val = float(data.qpos[cell.qhand[j]])
      if cur_map.get(j, 0.0) >= contact_ma and (cmd_val - act_val) >= min_stall_rad:
        streak[j] += 1
        if streak[j] >= debounce_steps:
          contacted.add(j)
      else:
        streak[j] = 0

    if contact_time_s is None and len(contacted) >= min_contact_joints:
      contact_time_s = round(k * dt, 3)

  # Final verification: fingers must remain mechanically stalled against the object at end of closure
  still_holding = [
      j for j in watch_joints
      if (float(hand_target.get(j, 0.0)) - float(data.qpos[cell.qhand[j]])) >= min_stall_rad
      and peak_ma.get(j, 0.0) >= contact_ma
  ]
  status = 'CONTACT_CONFIRMED' if len(still_holding) >= min_contact_joints else 'MISSED_GRASP'
  return ContactGraspResult(
      status=status,
      contacted_joints=sorted(still_holding),
      peak_currents_ma={j: round(v, 1) for j, v in peak_ma.items()},
      contact_time_s=contact_time_s if status == 'CONTACT_CONFIRMED' else None,
  )


def run_vision_contact_drill(
    cell: StereoWorkbenchCell,
    data: mujoco.MjData,
    nominal_drill_xyz: np.ndarray,
    contact_ma: float = 140.0,
) -> dict[str, Any]:
  """Full Vision -> Approach -> Current-Contact -> Lift+Trigger state machine for the DeWalt drill."""
  motors = dxl.OrcaDynamixelController(cell, model=cell.model)
  motors.set_group_currents(dxl.task_group_currents('drill'))

  # 1. Overhead stereo RGB localization
  loc = vs.localize_target_3d(cell, data, target='drill')
  delta_est = loc['xyz_m'] - nominal_drill_xyz
  delta_est[2] = 0.0

  # 2. IK-retarget drill waypoints using ONLY stereo estimate
  wps = json.loads((ROOT / 'trajectories' / 'combined' / 'waypoints_drill.json').read_text(encoding='utf-8'))
  servoed = vs.retarget_trajectory_xyz(cell, wps, delta_est, start_name='Pre-Grasp', end_name='Retreat')

  # 3. Execute approach waypoints up to the grasp closure waypoint
  controls = [*cell.uarm, *cell.uhand.values()]
  positions = [*cell.qarm, *cell.qhand.values()]
  cell.pose(data, servoed[0]['q_arm'], servoed[0]['hand'])
  mujoco.mj_forward(cell.model, data)
  z0 = float(data.body('dewalt_drill').xpos[2])
  start = data.qpos[positions].copy()

  names = [w['name'] for w in servoed]
  # Find the grasp closure waypoint ('Grasp' or first closing waypoint before 'Lift')
  grasp_idx = next((i for i, n in enumerate(names) if 'grasp' in n.lower() and 'pre' not in n.lower()), 4)

  for i in range(grasp_idx):
    p = servoed[i]
    tgt = np.array([*p['q_arm'], *(p['hand'][n] for n in cell.uhand)])
    steps = max(1, round(p['duration'] / cell.model.opt.timestep))
    for k in range(1, steps + 1):
      data.ctrl[controls] = start + bench.cell.smooth(k / steps) * (tgt - start)
      mujoco.mj_step(cell.model, data)
    start = tgt

  # 4. Close fingers with XC330 current + tracking-stall contact detection
  grasp_wp = servoed[grasp_idx]
  prev_wp = servoed[grasp_idx - 1]
  contact_res = close_until_contact(
      cell, data, motors,
      q_arm=grasp_wp['q_arm'],
      q_arm_start=prev_wp['q_arm'],
      hand_start=prev_wp['hand'],
      hand_target=grasp_wp['hand'],
      contact_ma=contact_ma,
      duration_s=float(grasp_wp['duration']),
  )

  if contact_res.status != 'CONTACT_CONFIRMED':
    return {
        'delta_est_mm': (delta_est * 1000.0).tolist(),
        'contact': contact_res,
        'aborted': True,
        'peak_lift_mm': 0.0,
        'peak_trigger_mm': 0.0,
    }

  # 5. Contact confirmed -> preserve full commanded grip preload into Lift + Trigger + Return
  start = np.array([*grasp_wp['q_arm'], *(grasp_wp['hand'][n] for n in cell.uhand)])
  peak_lift = 0.0
  peak_trig = 0.0
  for p in servoed[grasp_idx + 1:]:
    tgt = np.array([*p['q_arm'], *(p['hand'][n] for n in cell.uhand)])
    steps = max(1, round(p['duration'] / cell.model.opt.timestep))
    for k in range(1, steps + 1):
      data.ctrl[controls] = start + bench.cell.smooth(k / steps) * (tgt - start)
      mujoco.mj_step(cell.model, data)
      peak_lift = max(peak_lift, (float(data.body('dewalt_drill').xpos[2]) - z0) * 1000.0)
      peak_trig = max(peak_trig, float(data.joint('dewalt_trigger_slide').qpos[0]) * 1000.0)
    start = tgt

  return {
      'delta_est_mm': (delta_est * 1000.0).tolist(),
      'contact': contact_res,
      'aborted': False,
      'peak_lift_mm': round(peak_lift, 1),
      'peak_trigger_mm': round(peak_trig, 1),
  }
