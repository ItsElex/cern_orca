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
    min_contact_joints: int = 3,
    require_thumb: bool = True,
    debounce_s: float = 0.02,
    jam_ma: float | None = None,
    jam_limit_frac: float = 0.90,
    jam_s: float = 0.25,
    max_contact_vel_rad_s: float = 0.25,
    duration_s: float = 0.80,
    q_arm_start: list[float] | np.ndarray | None = None,
) -> ContactGraspResult:
  """Close ORCA fingers while monitoring XC330 current + joint tracking stall + low velocity.

  Contact requires sustained end-of-closure current >= contact_ma, mechanical stall
  (q_target - q_actual >= min_stall_rad), AND low joint velocity (|q_dot| <= max_contact_vel_rad_s)
  on >= min_contact_joints fingers — never counting early acceleration spikes.
  Jam guard is phase-aware & relative to each joint's active current limit (>= jam_limit_frac * lim)
  on non-watched fingers during closing (avoiding false trips on legitimate grasp preload).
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
  dof_adr = {j: int(cell.model.jnt_dofadr[cell.model.actuator_trnid[cell.uhand[j], 0]]) for j in h_names}
  watch_set = set(watch_joints)

  streak: dict[str, int] = {j: 0 for j in watch_joints}
  jam_streak: dict[str, int] = {j: 0 for j in h_names}
  contacted: set[str] = set()
  peak_ma: dict[str, float] = {j: 0.0 for j in h_names}
  last_ma: dict[str, float] = {j: 0.0 for j in h_names}
  contact_time_s: float | None = None

  for k in range(1, steps + 1):
    u = bench.cell.smooth(k / steps)
    data.ctrl[cell.uarm] = q_arm_0 + u * (q_arm_tgt - q_arm_0)
    data.ctrl[uhand] = h0 + u * (h1 - h0)
    mujoco.mj_step(cell.model, data)

    telem = motors.get_telemetry(data)
    cur_map = {row.joint: abs(float(row.present_current_ma)) for row in telem}
    lim_map = {row.joint: abs(float(row.goal_current_ma)) for row in telem}
    for j, ma in cur_map.items():
      if j in last_ma:
        last_ma[j] = ma
      if j in peak_ma and ma > peak_ma[j]:
        peak_ma[j] = ma
      # Phase-aware relative jam guard: unexpected stall on non-watched/non-wrist joints
      # OR explicit jam_ma overload on any non-wrist joint
      if j != 'wrist':
        eff_jam_ma = float(jam_ma) if jam_ma is not None else max(300.0, jam_limit_frac * lim_map.get(j, 550.0))
        qvel = abs(float(data.qvel[dof_adr[j]])) if j in dof_adr else 0.0
        qerr = abs(float(data.ctrl[cell.uhand[j]]) - float(data.qpos[cell.qhand[j]]))
        is_unexpected_jam = (j not in watch_set) and (ma >= eff_jam_ma) and (qvel <= 0.05) and (qerr >= 0.30)
        is_hard_overload = (jam_ma is not None) and (ma >= float(jam_ma))
        if is_unexpected_jam or is_hard_overload:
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
      qvel = abs(float(data.qvel[dof_adr[j]])) if j in dof_adr else 0.0
      if cur_map.get(j, 0.0) >= contact_ma and (cmd_val - act_val) >= min_stall_rad and qvel <= max_contact_vel_rad_s:
        streak[j] += 1
        if streak[j] >= debounce_steps:
          contacted.add(j)
      else:
        streak[j] = 0

    if contact_time_s is None and len(contacted) >= min_contact_joints:
      contact_time_s = round(k * dt, 3)

  # Final verification: require end-of-closure sustained current + stall + low velocity
  # (never rely on latched early acceleration peak_ma!)
  still_holding = [
      j for j in watch_joints
      if (float(hand_target.get(j, 0.0)) - float(data.qpos[cell.qhand[j]])) >= min_stall_rad
      and last_ma.get(j, 0.0) >= contact_ma
      and abs(float(data.qvel[dof_adr[j]])) <= max_contact_vel_rad_s
  ]
  has_thumb = (not require_thumb) or ('thumb_mcp' in still_holding)
  status = 'CONTACT_CONFIRMED' if (len(still_holding) >= min_contact_joints and has_thumb) else 'MISSED_GRASP'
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
    contact_ma: float = 200.0,
    max_retries: int = 2,
    on_waypoint: Any = None,
) -> dict[str, Any]:
  """Closed-loop PBVS + XC330 Current/Stall Contact Recovery for the DeWalt drill.

  1. Initial stereo localization -> IK retarget.
  2. Mid-approach PBVS re-check at 'Reach' (before arm occludes overhead cameras) -> live IK update.
  3. Close fingers with XC330 current + tracking-stall contact detection.
  4. On MISSED_GRASP, open hand -> retract to Home -> re-localize -> retry (up to max_retries).
  5. On CONTACT_CONFIRMED, proceed with Lift + Trigger + Return.
  """
  motors = dxl.OrcaDynamixelController(cell, model=cell.model)
  motors.set_group_currents(dxl.task_group_currents('drill'))

  wps_nom = json.loads((ROOT / 'trajectories' / 'combined' / 'waypoints_drill.json').read_text(encoding='utf-8'))
  names = [w['name'] for w in wps_nom]
  reach_idx = names.index('Reach')
  grasp_idx = next((i for i, n in enumerate(names) if 'grasp' in n.lower() and 'pre' not in n.lower()), 4)

  controls = [*cell.uarm, *cell.uhand.values()]
  positions = [*cell.qarm, *cell.qhand.values()]

  def _glide(start_q: np.ndarray, wp: dict[str, Any]) -> np.ndarray:
    tgt = np.array([*wp['q_arm'], *(wp['hand'][n] for n in cell.uhand)])
    steps = max(1, round(float(wp['duration']) / cell.model.opt.timestep))
    for k in range(1, steps + 1):
      data.ctrl[controls] = start_q + bench.cell.smooth(k / steps) * (tgt - start_q)
      mujoco.mj_step(cell.model, data)
    return tgt

  cell.pose(data, wps_nom[0]['q_arm'], wps_nom[0]['hand'])
  mujoco.mj_forward(cell.model, data)
  z0 = float(data.body('dewalt_drill').xpos[2])
  start = data.qpos[positions].copy()

  pbvs_updates: list[list[float]] = []
  attempts = 0
  contact_res: ContactGraspResult | None = None
  servoed = wps_nom
  delta_est = np.zeros(3, dtype=float)

  for attempt in range(max_retries + 1):
    attempts = attempt + 1
    # 1. Overhead stereo RGB localization (unoccluded at Home)
    loc = vs.localize_target_3d(cell, data, target='drill')
    delta_est = loc['xyz_m'] - nominal_drill_xyz
    delta_est[2] = 0.0
    servoed = vs.retarget_trajectory_xyz(cell, wps_nom, delta_est, start_name='Pre-Grasp', end_name='Retreat')

    # 2. Move Home -> Reach
    for i in range(reach_idx + 1):
      start = _glide(start, servoed[i])
    if on_waypoint is not None:
      on_waypoint('Reach', attempt, cell, data)

    # 3. Mid-approach PBVS re-check (gracefully ignore if forearm occludes one camera)
    try:
      loc_mid = vs.localize_target_3d(cell, data, target='drill')
      delta_mid = loc_mid['xyz_m'] - nominal_drill_xyz
      delta_mid[2] = 0.0
      correction_mm = float(np.linalg.norm(delta_mid[:2] - delta_est[:2])) * 1000.0
      if loc_mid['reproj_px'] <= 5.0 and 1.5 <= correction_mm <= 65.0:
        delta_est = delta_mid
        pbvs_updates.append([round(float(delta_est[0] * 1000.0), 1), round(float(delta_est[1] * 1000.0), 1)])
        servoed = vs.retarget_trajectory_xyz(cell, wps_nom, delta_est, start_name='Pre-Grasp', end_name='Retreat')
    except RuntimeError:
      pass

    # 4. Move Pre-Grasp -> Approach
    for i in range(reach_idx + 1, grasp_idx):
      start = _glide(start, servoed[i])

    # 5. Close fingers with XC330 current + tracking-stall contact detection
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

    if contact_res.status in ('CONTACT_CONFIRMED', 'JAM_DETECTED'):
      # Never retry a latched JAM_DETECTED like a missed grasp!
      break

    # Recovery: open fingers and retract to Home so overhead cameras can re-localize cleanly
    if attempt < max_retries:
      open_wp = {'q_arm': grasp_wp['q_arm'], 'hand': {j: 0.0 for j in cell.uhand}, 'duration': 0.35}
      start = _glide(np.array([*grasp_wp['q_arm'], *(grasp_wp['hand'][n] for n in cell.uhand)]), open_wp)
      start = _glide(start, wps_nom[0])

  assert contact_res is not None
  if contact_res.status != 'CONTACT_CONFIRMED':
    return {
        'delta_est_mm': (delta_est * 1000.0).tolist(),
        'pbvs_updates_mm': pbvs_updates,
        'attempts': attempts,
        'contact': contact_res,
        'aborted': True,
        'peak_lift_mm': 0.0,
        'peak_trigger_mm': 0.0,
    }

  # 6. Contact confirmed -> preserve full commanded grip preload into Lift + Trigger + Return
  start = np.array([*servoed[grasp_idx]['q_arm'], *(servoed[grasp_idx]['hand'][n] for n in cell.uhand)])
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
      'pbvs_updates_mm': pbvs_updates,
      'attempts': attempts,
      'contact': contact_res,
      'aborted': False,
      'peak_lift_mm': round(peak_lift, 1),
      'peak_trigger_mm': round(peak_trig, 1),
  }
