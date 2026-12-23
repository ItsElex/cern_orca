"""Stage 1 Pick-and-Reset (Fixture Re-Indexing) -> Stage 2 Canonical Task Execution."""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Callable

import mujoco
import numpy as np

from simulation import bench, bottle_workshop
from vision import contact_grasp as cg
from vision import stereo_servoing as vs
from vision.stereo_gantry import StereoWorkbenchCell
from workbench_dynamixel import dynamixel_model as dxl

ROOT = Path(__file__).resolve().parents[1]


def reset_bottle_and_run_task(
    cell: StereoWorkbenchCell,
    data: mujoco.MjData,
    nominal_cap_xyz: np.ndarray,
    reset_threshold_mm: float = 3.0,
    on_step: Callable[[str], None] | None = None,
    detector: str = 'hsv',
) -> dict[str, Any]:
  """2-stage stereo re-indexing pipeline for a displaced/rotated bottle on the rotary table.

  Stage 1 (if displaced > reset_threshold_mm from guide cup):
    - Overhead stereo localizes the displaced bottle on the rotary table.
    - Power-wrap recovery grasp picks up the bottle (with XC330 current+stall contact check).
    - Carries & drops it into the self-aligning 3D-printed blue guide cup, then retracts to Home.
    - Stereo re-verifies the bottle is seated inside the guide cup.
  Stage 2:
    - Runs the canonical 5-CCW + 5-CW bottle cap task (`waypoints_bottle.json`).
  """
  motors = dxl.OrcaDynamixelController(cell, model=cell.model)
  motors.set_group_currents(dxl.task_group_currents('bottle'))

  wps = json.loads((ROOT / 'trajectories' / 'simulation' / 'waypoints_bottle.json').read_text(encoding='utf-8'))
  controls = [*cell.uarm, *cell.uhand.values()]
  positions = [*cell.qarm, *cell.qhand.values()]

  def _glide(
      start_q: np.ndarray,
      q_arm: list[float] | np.ndarray,
      hand: dict[str, float],
      dur: float,
      label: str = '',
  ) -> np.ndarray:
    tgt = np.array([*q_arm, *(hand[n] for n in cell.uhand)], dtype=float)
    steps = max(1, round(float(dur) / cell.model.opt.timestep))
    for k in range(1, steps + 1):
      data.ctrl[controls] = start_q + bench.cell.smooth(k / steps) * (tgt - start_q)
      mujoco.mj_step(cell.model, data)
      if on_step is not None:
        on_step(label)
    return tgt

  def _ik_shift(q_nom: list[float], delta_xyz: np.ndarray) -> list[float]:
    d_ik = mujoco.MjData(cell.model)
    q0 = np.asarray(q_nom, dtype=float)
    cell.pose(d_ik, q0, {})
    mujoco.mj_kinematics(cell.model, d_ik)
    pos, quat = cell.mount_pose(d_ik)
    sol = cell.ik(d_ik, pos + delta_xyz, quat, q0)
    if sol is None:
      raise RuntimeError(f'IK failed for reset shift {delta_xyz}')
    return [float(v) for v in sol]

  # 1. Overhead stereo localization at Home (calibrate fixed gantry cameras ONCE at Home if ArUco)
  cell.pose(data, wps[0]['q_arm'], wps[0]['hand'])
  mujoco.mj_forward(cell.model, data)
  aruco_calib: tuple[np.ndarray, np.ndarray] | None = None
  if detector == 'aruco':
    from vision import aruco_markers
    aruco_calib = aruco_markers.calibrate_stereo_gantry(cell, data)

  def _localize_cap() -> dict[str, Any]:
    if detector == 'aruco':
      from vision import aruco_markers
      return aruco_markers.localize_aruco_3d(
          cell, data, marker_id=10, calib_extrinsics=aruco_calib
      )
    return vs.localize_target_3d(cell, data, target='bottle_cap')

  loc_before = _localize_cap()
  delta_est = loc_before['xyz_m'] - nominal_cap_xyz
  err_before_mm = float(np.linalg.norm(delta_est[:2])) * 1000.0
  start = data.qpos[positions].copy()

  reset_performed = False
  contact_res: cg.ContactGraspResult | None = None
  err_after_reset_mm = err_before_mm
  stage2_start_idx = 0

  # 2. Stage 1: Pick-and-Reset into the self-aligning blue guide cup if outside threshold
  if err_before_mm > reset_threshold_mm:
    reset_performed = True
    # Key nominal bottle-wrap waypoints: WP[1]=Ready, WP[2]=Position palm, WP[4]=Wrap bottle, WP[5]=Lift bottle
    names = [w['name'] for w in wps]
    i_ready = names.index('Ready')
    i_pos = names.index('Position palm')
    i_wrap = names.index('Wrap bottle')
    i_lift = names.index('Lift bottle')
    i_seat = names.index('Seat bottle')
    i_open = names.index('Open palm')
    i_retract = names.index('Retract')

    # Approach displaced bottle on rotary table
    for idx in range(1, i_wrap):
      q_t = _ik_shift(wps[idx]['q_arm'], delta_est)
      start = _glide(
          start, q_t, wps[idx]['hand'], float(wps[idx]['duration']),
          label=f"STAGE 1: STEREO APPROACH ({err_before_mm:.1f} mm offset) · {wps[idx]['name']}",
      )

    # Power-wrap recovery grasp with XC330 current+stall confirmation
    q_wrap = _ik_shift(wps[i_wrap]['q_arm'], delta_est)
    contact_res = cg.close_until_contact(
        cell, data, motors,
        q_arm=q_wrap,
        q_arm_start=_ik_shift(wps[i_wrap - 1]['q_arm'], delta_est),
        hand_start=wps[i_wrap - 1]['hand'],
        hand_target=wps[i_wrap]['hand'],
        watch_joints=('middle_mcp', 'middle_pip', 'ring_mcp', 'ring_pip', 'pinky_mcp', 'pinky_pip'),
        contact_ma=180.0,
        min_stall_rad=0.12,
        min_contact_joints=2,
        require_thumb=False,
        duration_s=float(wps[i_wrap]['duration']),
    )
    if on_step is not None:
      on_step(f"STAGE 1: CONTACT {contact_res.status} ({len(contact_res.contacted_joints)} fingers)")
    start = np.array([*q_wrap, *(wps[i_wrap]['hand'][n] for n in cell.uhand)], dtype=float)
    if contact_res.status != 'CONTACT_CONFIRMED':
      return {
          'reset_performed': True,
          'err_before_mm': round(err_before_mm, 2),
          'err_after_reset_mm': round(err_before_mm, 2),
          'contact': contact_res,
          'thread': 'Reset grasp failed',
          'final_deg': 0.0,
      }

    # Lift displaced bottle clear of the guide cup rim (+25 mm extra Z clearance)
    q_lift_disp = _ik_shift(wps[i_lift]['q_arm'], delta_est + np.array([0.0, 0.0, 0.025]))
    start = _glide(start, q_lift_disp, wps[i_lift]['hand'], 0.70, label='STAGE 1: LIFT CLEAR OF CUP RIM')

    # Carry horizontally to directly above the blue guide cup center
    carry_comp = np.array([0.0, 0.0, 0.025], dtype=float)
    q_above_cup = _ik_shift(wps[i_lift]['q_arm'], carry_comp)
    start = _glide(start, q_above_cup, wps[i_lift]['hand'], 0.90, label='STAGE 1: CARRY OVER BLUE GUIDE CUP')

    # Lower straight into the flared self-aligning guide cup and release up to Retract
    # (no need to travel all the way back to Home: stereo cameras are unoccluded at Retract
    # and we can transition straight into Stage 2's Position palm approach!).
    seat_comp = np.array([0.006, 0.0, 0.0], dtype=float)
    for p_rel in wps[i_seat:i_retract + 1]:
      q_t = (
          _ik_shift(p_rel['q_arm'], seat_comp)
          if p_rel['name'] in ('Seat bottle', 'Uncurl', 'Open palm')
          else p_rel['q_arm']
      )
      start = _glide(
          start, q_t, p_rel['hand'], max(0.35, float(p_rel['duration'])),
          label=f"STAGE 1: RE-INDEX IN CUP · {p_rel['name']}",
      )
    for _ in range(75):
      mujoco.mj_step(cell.model, data)
      if on_step is not None:
        on_step('STAGE 1: SETTLE & STEREO RE-VERIFY')

    # Re-verify bottle centering with overhead stereo cameras right from Retract
    loc_after = _localize_cap()
    err_after_reset_mm = float(np.linalg.norm(loc_after['xyz_m'][:2] - nominal_cap_xyz[:2])) * 1000.0
    if on_step is not None:
      on_step(f'STAGE 1 DONE: CENTERED TO {err_after_reset_mm:.2f} mm')
    # Jump straight into Stage 2 from Approach stand (still skipping Home!) for a clean approach
    stage2_start_idx = names.index('Approach stand') if 'Approach stand' in names else i_ready

  # 3. Stage 2: Execute canonical 5-CCW + 5-CW bottle cap task!
  thread = 'Thread engaged'
  release_deg: float | None = None
  sep_mm = 0.0
  for p in wps[stage2_start_idx:]:
    if p.get('cap_event'):
      thread = bottle_workshop.cap_transition(cell.model, data, p['cap_event']) or thread
    tgt = np.array([*p['q_arm'], *(p['hand'][n] for n in cell.uhand)], dtype=float)
    steps = max(1, round(float(p['duration']) / cell.model.opt.timestep))
    for k in range(1, steps + 1):
      data.ctrl[controls] = start + bench.cell.smooth(k / steps) * (tgt - start)
      mujoco.mj_step(cell.model, data)
      if thread == 'Detached':
        if release_deg is None:
          release_deg = math.degrees(float(data.joint('cap_hinge').qpos[0]))
        gap = float(np.linalg.norm(data.body('cap_body').xpos - data.site('neck_top_site').xpos)) * 1000.0
        sep_mm = max(sep_mm, gap)
      if on_step is not None:
        cap_deg = math.degrees(float(data.joint('cap_hinge').qpos[0]))
        on_step(f"STAGE 2: 5-TURN BOTTLE ({thread}, {cap_deg:+.0f}°) · {p['name']}")
    start = tgt

  final_deg = math.degrees(float(data.joint('cap_hinge').qpos[0]))
  return {
      'reset_performed': reset_performed,
      'err_before_mm': round(err_before_mm, 2),
      'err_after_reset_mm': round(err_after_reset_mm, 2),
      'contact': contact_res,
      'release_deg': None if release_deg is None else round(release_deg, 1),
      'sep_mm': round(sep_mm, 1),
      'thread': thread,
      'final_deg': round(final_deg, 1),
  }
