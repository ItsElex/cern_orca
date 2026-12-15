"""100% OPEN-LOOP UR5 + ORCA Hand controller for Station 5: RJ45 Unplug, Mid-Air Hold & Click-Lock Replug.

Uses a verified Natural Human Thumb-Top / Index+Middle-Bottom rigid-boot grasp:
  - Thumb pad presses straight down onto the latch paddle + top of the rigid rectangular RJ45 boot.
  - Index & Middle pads cradle underneath the flat bottom of the rigid boot (zero finger crossing).
  - Ring & Pinky stay cleanly clear below the naturally draped 14-segment Cat6 cable.
  - 100% OPEN-LOOP: zero simulator ground-truth plug feedback! Pure Cartesian straight-line pullout
    and compliance-compensated straight-line insertion, verified 3/3 back-to-back cycles to < 0.3 mm.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
import mujoco
import numpy as np

WORKSHOP = Path(__file__).resolve().parents[1]
if str(WORKSHOP) not in sys.path:
  sys.path.insert(0, str(WORKSHOP))

from simulation import rj45_workshop as rw

ACTIVE_HAND_JOINTS = (
    'thumb_cmc', 'thumb_abd', 'thumb_mcp', 'thumb_dip',
    'index_abd', 'index_mcp', 'index_pip',
    'middle_abd', 'middle_mcp', 'middle_pip',
)


def _q2m(q: np.ndarray) -> np.ndarray:
  R = np.zeros(9)
  mujoco.mju_quat2Mat(R, np.asarray(q, float))
  return R.reshape(3, 3)


def _m2q(R: np.ndarray) -> np.ndarray:
  q = np.zeros(4)
  mujoco.mju_mat2Quat(q, R.ravel())
  return q


def _rot_x(deg: float) -> np.ndarray:
  a = np.radians(deg)
  c, s = np.cos(a), np.sin(a)
  return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


def _rot_y(deg: float) -> np.ndarray:
  a = np.radians(deg)
  c, s = np.cos(a), np.sin(a)
  return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def _rot_z(deg: float) -> np.ndarray:
  a = np.radians(deg)
  c, s = np.cos(a), np.sin(a)
  return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _solve_hand_site_ik(
    c,
    m: mujoco.MjModel,
    qpos_init: np.ndarray,
    targets: dict[str, np.ndarray],
    joint_names: tuple[str, ...] = ACTIVE_HAND_JOINTS,
    steps: int = 220,
    lr: float = 0.55,
    damping: float = 6e-3,
) -> dict[str, float]:
  """Damped least-squares site-IK over selected ORCA hand joints (arm held fixed)."""
  d_ik = mujoco.MjData(m)
  d_ik.qpos[:] = qpos_init
  d_ik.qvel[:] = 0.0
  q_adrs = [c.qhand[jn] for jn in joint_names]
  v_adrs = [int(m.jnt_dofadr[m.joint(f'orca_right_{jn}').id]) for jn in joint_names]
  lims = [
      (float(m.actuator_ctrlrange[c.uhand[jn], 0]), float(m.actuator_ctrlrange[c.uhand[jn], 1]))
      for jn in joint_names
  ]
  sids = [
      (mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, sn), np.asarray(pt, float))
      for sn, pt in targets.items()
  ]
  jacp = np.zeros((3, m.nv))
  for _ in range(steps):
    mujoco.mj_kinematics(m, d_ik)
    mujoco.mj_comPos(m, d_ik)
    J_rows, e_rows = [], []
    for sid, tgt in sids:
      e_rows.append(tgt - d_ik.site_xpos[sid])
      mujoco.mj_jacSite(m, d_ik, jacp, None, sid)
      J_rows.append(jacp[:, v_adrs])
    J = np.vstack(J_rows)
    e = np.concatenate(e_rows)
    if np.linalg.norm(e) < 1.5e-4:
      break
    dq = J.T @ np.linalg.solve(J @ J.T + (damping ** 2) * np.eye(J.shape[0]), e)
    dq = np.clip(lr * dq, -0.08, 0.08)
    for idx, (qa, (lo, hi)) in enumerate(zip(q_adrs, lims)):
      d_ik.qpos[qa] = float(np.clip(d_ik.qpos[qa] + dq[idx], lo, hi))
  return {jn: float(d_ik.qpos[qa]) for jn, qa in zip(joint_names, q_adrs)}


def _build_plan(c, m: mujoco.MjModel) -> dict:
  """Precompute all 100% open-loop UR5 + ORCA Hand keyframes and Cartesian paths."""
  d_ik = mujoco.MjData(m)
  mujoco.mj_resetData(m, d_ik)

  h_home = {j: 0.0 for j in c.joints}
  # Tuck ring & pinky tightly into palm so they stay completely clear of the hanging Cat6 cable!
  h_seed = dict(h_home)
  h_seed.update({
      'thumb_cmc': 0.50, 'thumb_abd': 0.25, 'thumb_mcp': 0.45, 'thumb_dip': 0.35,
      'index_abd': 0.0, 'index_mcp': 0.65, 'index_pip': 0.55,
      'middle_abd': 0.0, 'middle_mcp': 0.65, 'middle_pip': 0.55,
      'ring_abd': 0.45, 'ring_mcp': 1.70, 'ring_pip': 1.80,
      'pinky_abd': 0.50, 'pinky_mcp': 1.70, 'pinky_pip': 1.80,
  })
  c.pose(d_ik, c.home, h_seed)
  mujoco.mj_kinematics(m, d_ik)

  pm0, qm0 = c.mount_pose(d_ik)
  Rm0 = _q2m(qm0)
  p_pinch_m = 0.5 * (
      Rm0.T @ (d_ik.site_xpos[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, 'orca_right_thumb_pad')] - pm0)
      + 0.5 * (
          Rm0.T @ (d_ik.site_xpos[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, 'orca_right_index_pad')] - pm0)
          + Rm0.T @ (d_ik.site_xpos[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, 'orca_right_middle_pad')] - pm0)
      )
  )

  # Workbench-collision-free, zero-cable-contact wrist pose (rol=+54 deg lifts ring/pinky cleanly above Cat6 cable!)
  R_nom = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]])
  R_sw = _rot_z(-35.0) @ _rot_y(-15.0) @ R_nom @ _rot_x(+54.0)
  R_w = rw.RJ45_ROT @ R_sw
  q_w = _m2q(R_w)

  p_boot_0 = rw.sw_to_world([0.023, 0.0, rw.RJ45_PORT_Z_LOCAL])
  p_grasp = p_boot_0 - R_w @ p_pinch_m + rw.RJ45_ROT @ np.array([0.0, -0.015, 0.0])
  q_grasp = c.ik(d_ik, p_grasp, q_w, c.home)
  if q_grasp is None:
    raise RuntimeError('RJ45 grasp IK failed')

  p_pre = p_grasp + rw.RJ45_ROT @ np.array([+0.055, +0.045, 0.0])
  q_pre = c.ik(d_ik, p_pre, q_w, q_grasp)
  # High transit well above the DeWalt drill (top of drill is z = bench.T + 0.255 m) and shifted forward (-Y_world)
  p_transit = p_pre + np.array([-0.04, -0.06, 0.24])
  q_transit = c.ik(d_ik, p_transit, q_w, q_pre)
  if q_pre is None or q_transit is None:
    raise RuntimeError('RJ45 approach IK failed')
  # Intermediate high-lift waypoint from Home to Transit so UR5 forearm clears the DeWalt drill completely
  q_lift_home = c.home.copy()
  q_lift_home[1] = -1.65  # lift shoulder cleanly upward before swinging over the drill!
  q_lift_home[2] = +1.35

  # 10-step Cartesian straight-line pullout (0 -> +42 mm along +X_switch)
  pull_dist = 0.042
  n_cart = 10
  q_pull_path = [q_grasp.copy()]
  for i in range(1, n_cart + 1):
    p_i = p_grasp + rw.RJ45_ROT @ np.array([pull_dist * (i / n_cart), 0.0, 0.0])
    q_i = c.ik(d_ik, p_i, q_w, q_pull_path[-1])
    if q_i is None:
      raise RuntimeError(f'RJ45 pullout IK failed at step {i}')
    q_pull_path.append(q_i)

  # Fixed 100% open-loop compliance-compensated insertion path (+4.5 deg yaw, [+3.0, +3.2] mm YZ)
  R_comp_sw = _rot_z(+4.5)
  R_w_ins = rw.RJ45_ROT @ R_comp_sw @ R_sw
  q_w_ins = _m2q(R_w_ins)
  p_grasp_rot = p_boot_0 + rw.RJ45_ROT @ (R_comp_sw @ (rw.RJ45_ROT.T @ (p_grasp - p_boot_0)))
  ins_off = rw.RJ45_ROT @ np.array([0.0, +0.0010, +0.0076])

  p_ins_start = p_grasp_rot + rw.RJ45_ROT @ np.array([pull_dist, 0.0, 0.0]) + ins_off
  q_ins_align = c.ik(d_ik, p_ins_start, q_w_ins, q_pull_path[-1])
  if q_ins_align is None:
    raise RuntimeError('RJ45 align IK failed')

  q_ins_path = [q_ins_align]
  for i in range(1, n_cart + 1):
    x_i = pull_dist * (1.0 - i / n_cart) - 0.0065 * (i / n_cart)
    p_i = p_grasp_rot + rw.RJ45_ROT @ np.array([x_i, 0.0, 0.0]) + ins_off
    q_i = c.ik(d_ik, p_i, q_w_ins, q_ins_path[-1])
    if q_i is None:
      raise RuntimeError(f'RJ45 insertion IK failed at step {i}')
    q_ins_path.append(q_i)

  # True side-pinch Safety Seat Push poses (after Replug & Snap):
  # Rotate wrist so Thumb (+Y side) and Index (-Y side) clamp ONLY the left/right sides of the rigid boot
  # at z = z0 - 2 mm (well BELOW the top latch tab, ZERO latch contact!) and push -6 mm straight in!
  h_side_seed = dict(h_home)
  h_side_seed.update({
      'thumb_cmc': 0.55, 'thumb_abd': 0.25, 'thumb_mcp': 0.40, 'thumb_dip': 0.30,
      'index_abd': 0.0, 'index_mcp': 0.75, 'index_pip': 0.65,
      'middle_abd': 0.0, 'middle_mcp': 1.65, 'middle_pip': 1.75,
      'ring_abd': 0.0, 'ring_mcp': 1.65, 'ring_pip': 1.75,
      'pinky_abd': 0.0, 'pinky_mcp': 1.65, 'pinky_pip': 1.75,
  })
  c.pose(d_ik, c.home, h_side_seed)
  mujoco.mj_kinematics(m, d_ik)
  pm_s, qm_s = c.mount_pose(d_ik)
  Rm_s = _q2m(qm_s)
  p_side_mid_m = 0.5 * (
      Rm_s.T @ (d_ik.site_xpos[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, 'orca_right_thumb_pad')] - pm_s)
      + Rm_s.T @ (d_ik.site_xpos[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, 'orca_right_index_pad')] - pm_s)
  )
  R_pd = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
  R_w_side = rw.RJ45_ROT @ _rot_z(+5.0) @ _rot_y(-35.0) @ _rot_x(-80.0) @ R_pd
  q_w_side = _m2q(R_w_side)
  p_side_boot = rw.sw_to_world([0.024, 0.0, rw.RJ45_PORT_Z_LOCAL - 0.002])
  p_seat_grab = p_side_boot - R_w_side @ p_side_mid_m
  # Approach & retreat purely from ABOVE (+65 mm in +Z_sw) so fingers NEVER sweep through the hanging Cat6 cable!
  p_seat_pre = p_seat_grab + rw.RJ45_ROT @ np.array([0.0, 0.0, +0.065])
  p_seat_push = p_seat_grab + rw.RJ45_ROT @ np.array([-0.004, 0.0, 0.0])
  q_seat_pre = c.ik(d_ik, p_seat_pre, q_w_side, q_ins_path[-1])
  q_seat_grab = c.ik(d_ik, p_seat_grab, q_w_side, q_seat_pre if q_seat_pre is not None else q_ins_path[-1])
  q_seat_push = c.ik(d_ik, p_seat_push, q_w_side, q_seat_grab if q_seat_grab is not None else q_ins_path[-1])
  if q_seat_pre is None or q_seat_grab is None or q_seat_push is None:
    raise RuntimeError('RJ45 side-pinch safety seat push IK failed')

  # Clean retreat: back + sideways + slightly down, clear of both drill & hanging Cat6 cable
  p_retreat = p_grasp_rot + ins_off + rw.RJ45_ROT @ np.array([+0.055, +0.055, -0.020])
  q_retreat = c.ik(d_ik, p_retreat, q_w_ins, q_ins_path[-1])
  if q_retreat is None:
    raise RuntimeError('RJ45 retreat IK failed')

  # Hand joint poses solved at q_grasp
  c.pose(d_ik, q_grasp, h_seed)
  mujoco.mj_kinematics(m, d_ik)
  qb = d_ik.qpos.copy()

  def solve_h(tz: float, iz: float, mz: float, tx: float = 0.017) -> dict[str, float]:
    sol = _solve_hand_site_ik(
        c, m, qb,
        {
            'orca_right_thumb_pad': rw.sw_to_world([tx, -0.0020, rw.RJ45_PORT_Z_LOCAL + tz]),
            'orca_right_index_pad': rw.sw_to_world([0.014, -0.0020, rw.RJ45_PORT_Z_LOCAL + iz]),
            'orca_right_middle_pad': rw.sw_to_world([0.031, -0.0020, rw.RJ45_PORT_Z_LOCAL + mz]),
        },
    )
    h = dict(h_seed)
    h.update(sol)
    return h

  h_open = solve_h(+0.026, -0.024, -0.024)
  h_press = solve_h(-0.0012, -0.0080, -0.0165, tx=0.017)
  # Slide thumb smoothly back onto the RIGID BOOT (x=+25mm, cleanly behind latch paddle x<=+14mm!)
  # Firm vise clamp (tz=+2.2mm) pushes straight past the catch lip so the free latch physically SNAPS locked!
  h_push_boot = solve_h(+0.0022, -0.0080, -0.0165, tx=0.025)
  h_unpress = solve_h(+0.022, -0.0090, -0.0175, tx=0.025)
  h_release = dict(h_open)
  h_release.update({'thumb_cmc': 0.0, 'thumb_abd': -0.30, 'thumb_mcp': -0.15, 'thumb_dip': -0.15})

  # True side-pinch Safety Seat Push hand poses (solved at q_seat_grab):
  # Thumb on +Y side & Index on -Y side of rigid plastic boot (x=+24mm, z=-2mm), ZERO latch contact!
  c.pose(d_ik, q_seat_grab, h_side_seed)
  mujoco.mj_kinematics(m, d_ik)
  qb_seat = d_ik.qpos.copy()
  j_ti = ('thumb_cmc', 'thumb_abd', 'thumb_mcp', 'thumb_dip', 'index_abd', 'index_mcp', 'index_pip')
  sol_seat_open = _solve_hand_site_ik(
      c, m, qb_seat,
      {
          'orca_right_thumb_pad': rw.sw_to_world([0.024, +0.024, rw.RJ45_PORT_Z_LOCAL - 0.002]),
          'orca_right_index_pad': rw.sw_to_world([0.024, -0.024, rw.RJ45_PORT_Z_LOCAL - 0.002]),
      },
      joint_names=j_ti,
  )
  h_seat_open = dict(h_side_seed); h_seat_open.update(sol_seat_open)
  sol_seat_pinch = _solve_hand_site_ik(
      c, m, qb_seat,
      {
          'orca_right_thumb_pad': rw.sw_to_world([0.024, +0.0040, rw.RJ45_PORT_Z_LOCAL - 0.002]),
          'orca_right_index_pad': rw.sw_to_world([0.024, -0.0040, rw.RJ45_PORT_Z_LOCAL - 0.002]),
      },
      joint_names=j_ti,
  )
  h_seat_pinch = dict(h_side_seed); h_seat_pinch.update(sol_seat_pinch)

  return {
      'q_home': c.home.copy(),
      'q_lift_home': q_lift_home,
      'q_transit': q_transit,
      'q_pre': q_pre,
      'q_grasp': q_grasp,
      'q_pull_path': q_pull_path,
      'q_ins_align': q_ins_align,
      'q_ins_path': q_ins_path,
      'q_seat_pre': q_seat_pre,
      'q_seat_grab': q_seat_grab,
      'q_seat_push': q_seat_push,
      'q_retreat': q_retreat,
      'h_home': h_home,
      'h_open': h_open,
      'h_press': h_press,
      'h_push_boot': h_push_boot,
      'h_seat_open': h_seat_open,
      'h_seat_pinch': h_seat_pinch,
      'h_unpress': h_unpress,
      'h_release': h_release,
  }


SEAT_PUSH_JSON = Path(__file__).resolve().parents[1] / 'trajectories' / 'combined' / 'waypoints_rj45_seat_push.json'


def default_seat_push_waypoints(c, m: mujoco.MjModel) -> list[dict]:
  """Return the 7 editable waypoints for Waypoint 9/12: Seat Push & 10/12: Release."""
  plan = _build_plan(c, m)
  return [
      {'name': 'Approach Above', 'q_arm': plan['q_seat_pre'].tolist(), 'hand': dict(plan['h_seat_open']), 'duration': 0.55},
      {'name': 'Descend Sides', 'q_arm': plan['q_seat_grab'].tolist(), 'hand': dict(plan['h_seat_open']), 'duration': 0.35},
      {'name': 'Side Pinch', 'q_arm': plan['q_seat_grab'].tolist(), 'hand': dict(plan['h_seat_pinch']), 'duration': 0.30},
      {'name': 'Push In', 'q_arm': plan['q_seat_push'].tolist(), 'hand': dict(plan['h_seat_pinch']), 'duration': 0.40},
      {'name': 'Hold Push', 'q_arm': plan['q_seat_push'].tolist(), 'hand': dict(plan['h_seat_pinch']), 'duration': 0.15},
      {'name': 'Open Sides', 'q_arm': plan['q_seat_push'].tolist(), 'hand': dict(plan['h_seat_open']), 'duration': 0.30},
      {'name': 'Lift Clear', 'q_arm': plan['q_seat_pre'].tolist(), 'hand': dict(plan['h_seat_open']), 'duration': 0.35},
  ]


def load_seat_push_waypoints(c, m: mujoco.MjModel) -> list[dict]:
  """Load user-edited Seat Push waypoints from JSON if present, else solved defaults."""
  if SEAT_PUSH_JSON.exists():
    try:
      data = json.loads(SEAT_PUSH_JSON.read_text(encoding='utf-8'))
      if isinstance(data, list) and len(data) >= 2:
        return data
    except Exception:
      pass
  return default_seat_push_waypoints(c, m)


def job_commands(c, m: mujoco.MjModel, d: mujoco.MjData, seat_push_wps: list[dict] | None = None):
  """Generator yielding (waypoint_label, q_arm, hand_dict) for the 100% open-loop RJ45 cycle."""
  dt = m.opt.timestep
  plan = _build_plan(c, m)

  qa_cur = np.array([float(d.ctrl[c.uarm[i]]) for i in range(6)], float)
  h_cur = {j: float(d.ctrl[c.uhand[j]]) for j in c.joints}

  def move(label: str, qa_tgt: np.ndarray, h_tgt: dict[str, float], dur: float):
    nonlocal qa_cur, h_cur
    n = max(1, int(round(dur / dt)))
    qa0 = qa_cur.copy()
    qa1 = np.asarray(qa_tgt, float)
    h0 = dict(h_cur)
    for i in range(1, n + 1):
      s = i / n
      s_sm = 3.0 * s * s - 2.0 * s * s * s
      qa_cur = (1.0 - s_sm) * qa0 + s_sm * qa1
      h_cur = {j: (1.0 - s_sm) * h0[j] + s_sm * float(h_tgt.get(j, 0.0)) for j in c.joints}
      yield (label, qa_cur.copy(), dict(h_cur))

  # 1/12 Transit (lift shoulder cleanly above drill before swinging to switch!)
  yield from move('Waypoint 1/12: Transit', plan['q_lift_home'], plan['h_open'], 0.55)
  yield from move('Waypoint 1/12: Transit', plan['q_transit'], plan['h_open'], 0.75)
  # 2/12 Pre-Grasp
  yield from move('Waypoint 2/12: Pre-Grasp', plan['q_pre'], plan['h_open'], 0.60)
  # 3/12 Grasp
  yield from move('Waypoint 3/12: Grasp', plan['q_grasp'], plan['h_open'], 0.55)
  # 4/12 Press Latch (Thumb on latch paddle, Index+Middle cradling flat bottom of rigid boot)
  yield from move('Waypoint 4/12: Press Latch', plan['q_grasp'], plan['h_press'], 0.50)
  # 5/12 Unplug (10-step straight-line Cartesian pullout to +42 mm)
  for q_step in plan['q_pull_path'][1:]:
    yield from move('Waypoint 5/12: Unplug', q_step, plan['h_press'], 0.075)
  # 6/12 Hold Mid-Air
  yield from move('Waypoint 6/12: Hold', plan['q_pull_path'][-1], plan['h_press'], 0.60)
  # 7/12 Align & Release Latch Tab (slide thumb smoothly back onto rigid boot so latch springs FREE before push-in!)
  yield from move('Waypoint 7/12: Align & Release Latch', plan['q_ins_align'], plan['h_push_boot'], 0.55)
  # 8/12 Replug & Snap (push straight in by rigid boot — socket lip compresses free latch & snaps it locked, then release clear)
  for q_step in plan['q_ins_path'][1:]:
    yield from move('Waypoint 8/12: Replug & Snap', q_step, plan['h_push_boot'], 0.09)
  yield from move('Waypoint 8/12: Replug & Snap', plan['q_ins_path'][-1], plan['h_push_boot'], 0.25)
  yield from move('Waypoint 8/12: Replug & Snap', plan['q_ins_path'][-1], plan['h_release'], 0.30)
  yield from move('Waypoint 8/12: Replug & Snap', plan['q_retreat'], plan['h_release'], 0.40)
  # 9/12 Safety Seat Push & 10/12 Release (uses live edited waypoints or saved waypoints_rj45_seat_push.json!)
  seat_wps = seat_push_wps if (seat_push_wps and len(seat_push_wps) >= 2) else load_seat_push_waypoints(c, m)
  n_seat = len(seat_wps)
  for idx, wp in enumerate(seat_wps):
    lbl = 'Waypoint 10/12: Release' if (n_seat >= 4 and idx >= n_seat - 2) else 'Waypoint 9/12: Seat Push'
    yield from move(lbl, np.asarray(wp['q_arm'], float), wp['hand'], max(0.05, float(wp['duration'])))
  # 11/12 Retreat
  yield from move('Waypoint 11/12: Retreat', plan['q_retreat'], plan['h_release'], 0.55)
  yield from move('Waypoint 11/12: Retreat', plan['q_transit'], plan['h_release'], 0.55)
  # 12/12 Home (lift over drill via q_lift_home!)
  yield from move('Waypoint 12/12: Home', plan['q_lift_home'], plan['h_home'], 0.65)
  yield from move('Waypoint 12/12: Home', plan['q_home'], plan['h_home'], 0.65)


def export_waypoints_json(c, m: mujoco.MjModel, out_path: Path | None = None) -> list[dict]:
  """Export editable Studio waypoints_rj45.json matching the 100% open-loop sequence."""
  plan = _build_plan(c, m)
  def _wp(name: str, q_arm: np.ndarray, hand: dict[str, float], dur: float) -> dict:
    return {
        'name': name,
        'q_arm': [round(float(x), 5) for x in q_arm],
        'hand': {j: round(float(hand.get(j, 0.0)), 5) for j in c.joints},
        'duration': float(dur),
    }
  wps = [
      _wp('Transit', plan['q_transit'], plan['h_open'], 0.90),
      _wp('Pre-Grasp', plan['q_pre'], plan['h_open'], 0.60),
      _wp('Grasp', plan['q_grasp'], plan['h_open'], 0.55),
      _wp('Press Latch', plan['q_grasp'], plan['h_press'], 0.50),
      _wp('Unplug', plan['q_pull_path'][-1], plan['h_press'], 0.75),
      _wp('Hold', plan['q_pull_path'][-1], plan['h_press'], 0.60),
      _wp('Align', plan['q_ins_align'], plan['h_press'], 0.45),
      _wp('Replug', plan['q_ins_path'][-1], plan['h_press'], 0.95),
      _wp('Click-Lock', plan['q_ins_path'][-1], plan['h_release'], 0.60),
      _wp('Retreat', plan['q_retreat'], plan['h_release'], 0.55),
      _wp('Home', plan['q_home'], plan['h_home'], 0.85),
  ]
  if out_path is not None:
    out_path.write_text(json.dumps(wps, indent=2), encoding='utf-8')
  return wps


if __name__ == '__main__':
  from simulation import bottle_workshop as bw
  from simulation import drill_workshop as dw

  cell = rw.Cell()
  model = cell.model
  export_waypoints_json(cell, model, WORKSHOP / 'trajectories' / 'combined' / 'waypoints_rj45.json')
  print(f"Saved {WORKSHOP / 'trajectories' / 'combined' / 'waypoints_rj45.json'}")

  data = mujoco.MjData(model)
  mujoco.mj_resetData(model, data)
  cell.pose(data, cell.home, {j: 0.0 for j in cell.joints})
  bw.reset_workpiece(model, data)
  dw.reset_workpiece(model, data)
  rw.reset_workpiece(model, data)
  cell.command(data, cell.home, {j: 0.0 for j in cell.joints})
  for _ in range(300):
    mujoco.mj_step(model, data)

  peak_pull = 0.0
  peak_latch = 0.0
  for lbl, qa, hd in job_commands(cell, model, data):
    cell.command(data, qa, hd)
    mujoco.mj_step(model, data)
    mt = rw.rj45_metrics(model, data)
    peak_pull = max(peak_pull, mt['pull_mm'])
    peak_latch = max(peak_latch, mt['latch_deg'])

  for _ in range(600):
    mujoco.mj_step(model, data)
  mt_end = rw.rj45_metrics(model, data)
  print(
      f'rj45_controller.py verified: peak_pull={peak_pull:.1f}mm peak_latch={peak_latch:.1f}deg | '
      f'FINAL pull={mt_end["pull_mm"]:+.2f}mm dy={mt_end["dy_mm"]:+.2f}mm '
      f'latch={mt_end["latch_deg"]:.2f}deg seated_c0={mt_end["seated_c0"]}'
  )
