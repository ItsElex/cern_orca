"""Shared step-exact controller for Demo #4:
ORCA Hand v2 — One-Handed Mid-Air Screw-Cap Canister (True Two-Sub-Hand Dexterity).

100% pure MuJoCo contact physics — ZERO fake welds to fingers, ZERO artificial forces,
ZERO shelf/wall support:
  - Phase 1 (Pick Up into Mid-Air): Wrap Palm + Middle + Ring + Pinky tightly around the 6-DOF
    CERN sensor bottle (Index & Thumb stay WIDE OPEN!), lift +113 mm straight into mid-air, and
    LOCK all 6 wrist DOFs.
  - Phase 2 (One-Handed Helical Unscrewing): While Palm + Middle + Ring + Pinky hold the bottle
    upright in mid-air against gravity & reaction torque, Thumb + Index independently pinch-twist
    the knurled orange screw-cap counter-clockwise >= 360 deg (real `mjEQ_JOINT` helical rise
    >= +6.5 mm, visibly exposing the machined silver threads!).
  - Phase 3 (`mode='remove_and_replace'`): Thumb + Index pinch the unscrewed cap, detach it
    completely from the bottle threads (`cap_thread_weld` off -> true 6-DOF free body under
    gravity!), lift & hold it ~36 mm off to the side to reveal the open hollow bottle mouth,
    carry it back onto the threaded neck, re-engage the threads, screw it clockwise back down
    flush (~0 deg), and set the sealed bottle upright onto the workbench!
  - Also supports `mode='full_cycle'` (unscrew & re-tighten without detaching) and
    `mode='unscrew_only'` (lift + unscrew >= 360 deg in mid-air).
"""

from __future__ import annotations

import math
from typing import Callable, Iterator

import bottle_scene as scene
import mujoco
import numpy as np

WRIST_J = ('hand_tx', 'hand_ty', 'hand_tz', 'hand_yaw', 'hand_pitch', 'hand_roll')
THUMB_J = ('orca_right_thumb_cmc', 'orca_right_thumb_abd', 'orca_right_thumb_mcp', 'orca_right_thumb_dip')
INDEX_J = ('orca_right_index_abd', 'orca_right_index_mcp', 'orca_right_index_pip')
MIDDLE_J = ('orca_right_middle_abd', 'orca_right_middle_mcp', 'orca_right_middle_pip')
RING_J = ('orca_right_ring_abd', 'orca_right_ring_mcp', 'orca_right_ring_pip')
PINKY_J = ('orca_right_pinky_abd', 'orca_right_pinky_mcp', 'orca_right_pinky_pip')
ALL_J = (*WRIST_J, 'orca_right_wrist', *THUMB_J, *INDEX_J, *MIDDLE_J, *RING_J, *PINKY_J)

# Current-limited pinches may advance only a fraction of the commanded arc.
MAX_UNSCREW_STROKES = 35
MAX_TIGHTEN_STROKES = 40
TIME_SCALE = 1.15  # Crisp verified tempo for lift, detach, replace, and set-down
SPIN_SCALE = 0.50  # 2x faster Thumb+Index cap spinning strokes (unscrew & re-tighten)


def ready_pose(perturb: dict | None = None) -> dict[str, float]:
  perturb = perturb or {}
  p = {jn: 0.0 for jn in ALL_J}
  p['hand_tx'] = +0.025 + perturb.get('hand_dx', 0.0)
  p['hand_ty'] = +0.055 + perturb.get('hand_dy', 0.0)
  p['hand_tz'] = +0.002
  p['orca_right_thumb_cmc'] = -0.35
  p['orca_right_thumb_abd'] = -0.25
  p['orca_right_thumb_mcp'] = -0.20
  p['orca_right_thumb_dip'] = -0.15
  p['orca_right_index_mcp'] = -0.25
  p['orca_right_middle_mcp'] = -0.20
  p['orca_right_ring_mcp'] = -0.20
  p['orca_right_pinky_mcp'] = -0.20
  return p


def jnt_to_act(jn: str) -> str:
  return f'{jn}_act' if jn.startswith('hand_') else f'{jn}_actuator'


def apply_ctrl(m: mujoco.MjModel, d: mujoco.MjData, tgt: dict[str, float]) -> None:
  for jn, val in tgt.items():
    aid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, jnt_to_act(jn))
    if aid >= 0:
      lo, hi = m.actuator_ctrlrange[aid]
      d.ctrl[aid] = float(np.clip(val, lo, hi))


def set_qpos(m: mujoco.MjModel, d: mujoco.MjData, pose: dict[str, float]) -> None:
  for jn, v in pose.items():
    d.qpos[m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, jn)]] = v


def reset_to_staged(m: mujoco.MjModel, d: mujoco.MjData, perturb: dict | None = None) -> None:
  perturb = perturb or {}
  mujoco.mj_resetData(m, d)
  fj = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, 'canister_free')
  dx = perturb.get('dx', 0.0)
  dy = perturb.get('dy', 0.0)
  d.qpos[m.jnt_qposadr[fj] + 0] += dx
  d.qpos[m.jnt_qposadr[fj] + 1] += dy
  cfj = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, 'cap_free')
  if cfj >= 0:
    d.qpos[m.jnt_qposadr[cfj] + 0] += dx
    d.qpos[m.jnt_qposadr[cfj] + 1] += dy
  wid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_EQUALITY, 'cap_thread_weld')
  if wid >= 0:
    d.eq_active[wid] = 1
  rp = ready_pose(perturb)
  set_qpos(m, d, rp)
  mujoco.mj_forward(m, d)
  apply_ctrl(m, d, rp)


def solve_ik(m, q_seed, targets, jnames, steps=120, lr=0.55, damp=4e-3):
  sc = mujoco.MjData(m)
  sc.qpos[:] = q_seed
  mujoco.mj_forward(m, sc)
  jids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n) for n in jnames]
  qidx = [m.jnt_qposadr[j] for j in jids]
  didx = [m.jnt_dofadr[j] for j in jids]
  sids = {n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, n) for n in targets}
  for _ in range(steps):
    mujoco.mj_forward(m, sc)
    errs, jacs = [], []
    for sn, tgt in targets.items():
      errs.append(tgt - sc.site_xpos[sids[sn]])
      jp = np.zeros((3, m.nv))
      mujoco.mj_jacSite(m, sc, jp, None, sids[sn])
      jacs.append(jp[:, didx])
    e = np.concatenate(errs)
    if float(np.linalg.norm(e)) < 2e-4:
      break
    J = np.vstack(jacs)
    dq = J.T @ np.linalg.solve(J @ J.T + damp * np.eye(J.shape[0]), e)
    for k, (ji, qi) in enumerate(zip(jids, qidx)):
      lo, hi = float(m.jnt_range[ji][0]), float(m.jnt_range[ji][1])
      sc.qpos[qi] = float(np.clip(sc.qpos[qi] + lr * dq[k], lo, hi))
  return {jn: float(sc.qpos[qi]) for jn, qi in zip(jnames, qidx)}


def _smooth(a: float) -> float:
  t = float(np.clip(a, 0.0, 1.0))
  return t * t * (3.0 - 2.0 * t)


def _lerp(pa, pb, a):
  t = _smooth(a)
  return {k: (1.0 - t) * pa.get(k, 0.0) + t * pb.get(k, 0.0) for k in set(pa) | set(pb)}


class BottleCapController:
  """Non-blocking, step-exact controller for mid-air canister hold, cap unscrew, detach, replace & re-screw."""

  def __init__(
      self,
      model: mujoco.MjModel,
      data: mujoco.MjData,
      mode: str = 'remove_and_replace',  # 'remove_and_replace' | 'full_cycle' | 'unscrew_only'
      perturb: dict | None = None,
      on_event: Callable[[str], None] | None = None,
  ):
    self.m, self.d, self.mode = model, data, mode
    self.perturb = perturb or {}
    self.on_event = on_event or (lambda _tag: None)
    self.dt = float(model.opt.timestep)
    self.can_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, 'canister_body')
    self.cap_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, 'cap_body')
    self.cap_j = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, 'cap_hinge')
    self.cap_s = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, 'cap_slide')
    self.weld_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_EQUALITY, 'cap_thread_weld')

    self.phase_label = 'Ready — Click Take Cap Off & Put Back On, Unscrew & Re-Tighten, or Unscrew Only'
    self.stroke_idx = 0
    self.wrist_locked = False
    self.cap_detached = False
    self.reattached_ok = False
    self.peak_cap_deg = 0.0
    self.max_cap_sep_mm = 0.0
    self.replace_err_mm = 0.0
    self.finished = False
    self.succeeded = False
    self.cmd: dict[str, float] = ready_pose(self.perturb)
    self._gen: Iterator[None] = self._program()

  def cap_deg(self) -> float:
    return math.degrees(float(self.d.qpos[self.m.jnt_qposadr[self.cap_j]]))

  def cap_lift_mm(self) -> float:
    return float(self.d.qpos[self.m.jnt_qposadr[self.cap_s]]) * 1000.0

  def cap_sep_mm(self) -> float:
    """3D distance (mm) from cap center to top of bottle neck."""
    c_p = self.d.xpos[self.cap_bid]
    n_p = self.d.site('neck_top_site').xpos
    return float(np.linalg.norm(c_p - n_p)) * 1000.0

  def canister_z_mm(self) -> float:
    return float(self.d.xpos[self.can_bid][2]) * 1000.0

  def canister_tilt_deg(self) -> float:
    R = self.d.xmat[self.can_bid].reshape(3, 3)
    return math.degrees(math.acos(float(np.clip(R[2, 2], -1.0, 1.0))))

  def _q(self, jn: str) -> float:
    return float(self.d.qpos[self.m.jnt_qposadr[mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_JOINT, jn)]])

  def _set_seed(self, q_arr: np.ndarray, vals: dict[str, float]) -> np.ndarray:
    out = q_arr.copy()
    for jn, v in vals.items():
      out[self.m.jnt_qposadr[mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_JOINT, jn)]] = v
    return out

  def _apply_targets(self, targets: dict[str, float]) -> None:
    apply_ctrl(self.m, self.d, targets)

  def _seg(self, label: str, pb: dict[str, float], dur: float) -> Iterator[None]:
    self.phase_label = label
    pa = dict(self.cmd)
    n = max(1, int(round((dur * TIME_SCALE) / self.dt)))
    for k in range(n):
      cmd = _lerp(pa, pb, (k + 1) / n)
      self._apply_targets(cmd)
      self.peak_cap_deg = max(self.peak_cap_deg, self.cap_deg())
      if self.cap_detached:
        self.max_cap_sep_mm = max(self.max_cap_sep_mm, self.cap_sep_mm())
      yield
    self.cmd = dict(pb)

  def _seg_arc(self, label: str, waypoints: list[dict[str, float]], dur: float) -> Iterator[None]:
    """Smoothly glides through multiple waypoints with ONE continuous velocity curve (zero mid-arc stutter)."""
    self.phase_label = label
    pts = [dict(self.cmd), *[dict(w) for w in waypoints]]
    m_segs = len(pts) - 1
    n = max(1, int(round((dur * TIME_SCALE) / self.dt)))
    keys = set().union(*pts)
    for k in range(n):
      u = _smooth((k + 1) / n) * m_segs
      idx = min(int(u), m_segs - 1)
      frac = u - idx
      p0, p1 = pts[idx], pts[idx + 1]
      cmd = {jn: (1.0 - frac) * p0.get(jn, 0.0) + frac * p1.get(jn, 0.0) for jn in keys}
      self._apply_targets(cmd)
      self.peak_cap_deg = max(self.peak_cap_deg, self.cap_deg())
      if self.cap_detached:
        self.max_cap_sep_mm = max(self.max_cap_sep_mm, self.cap_sep_mm())
      yield
    self.cmd = dict(pts[-1])

  def step(self) -> None:
    if self.finished:
      self._apply_targets(self.cmd)
      return
    try:
      next(self._gen)
    except StopIteration:
      self.finished = True
      self._apply_targets(self.cmd)

  def _wide_pose(self, base_hold: dict[str, float]) -> dict[str, float]:
    p = dict(base_hold)
    p.update({
        'orca_right_index_abd': 0.20,
        'orca_right_index_mcp': -0.25,
        'orca_right_index_pip': 0.05,
        'orca_right_thumb_cmc': -0.79,
        'orca_right_thumb_abd': -0.31,
        'orca_right_thumb_mcp': 0.05,
        'orca_right_thumb_dip': 0.10,
    })
    return p

  def _unscrew_cap(
      self,
      base_hold: dict[str, float],
      target_deg: float,
  ) -> Iterator[None]:
    """Slow, compact, natural-looking CCW (+Z) one-handed helical unscrewing (no wide wing-flapping!)."""
    m, d = self.m, self.d
    i_seed = {'orca_right_index_abd': 0.05, 'orca_right_index_mcp': 0.90, 'orca_right_index_pip': 1.35}
    t_seed = {'orca_right_thumb_cmc': -0.50, 'orca_right_thumb_abd': -0.10, 'orca_right_thumb_mcp': 1.05, 'orca_right_thumb_dip': 1.45}
    ia = (-145.0, -115.0, -85.0)
    ta = (-65.0, -35.0, -5.0)

    # Compact natural hover pose (~10 mm off cap, fingers gently curved instead of flung wide!)
    p_hover = dict(base_hold)
    p_hover.update({
        'orca_right_index_abd': 0.12, 'orca_right_index_mcp': 0.25, 'orca_right_index_pip': 0.50,
        'orca_right_thumb_cmc': -0.79, 'orca_right_thumb_abd': -0.31,
        'orca_right_thumb_mcp': 0.55, 'orca_right_thumb_dip': 0.90,
    })

    for cyc in range(1, MAX_UNSCREW_STROKES + 1):
      self.stroke_idx = cyc
      c_pos = d.site('cap_center_site').xpos.copy()
      R = d.xmat[self.can_bid].reshape(3, 3)
      sq_i = self._set_seed(d.qpos, i_seed)
      sq_t = self._set_seed(d.qpos, t_seed)

      def cap_pt(deg_ang: float, rad: float, dz: float) -> np.ndarray:
        a = math.radians(deg_ang)
        return c_pos + R @ np.array([rad * math.cos(a), rad * math.sin(a), dz], dtype=np.float64)

      def pose(ia_v: float, ir: float, ta_v: float, tr: float, dz_off: float = 0.0) -> dict[str, float]:
        p = dict(base_hold)
        p.update(solve_ik(m, sq_i, {'orca_right_index_tip': cap_pt(ia_v, ir, -0.002 + dz_off)}, INDEX_J))
        p.update(solve_ik(m, sq_t, {'orca_right_thumb_tip': cap_pt(ta_v, tr, 0.000 + dz_off)}, THUMB_J))
        return p

      r_o, r_g = 0.031, 0.0176
      p_open = pose(ia[0], r_o, ta[0], r_o, dz_off=0.001)
      p_eng = pose(ia[0], r_g, ta[0], r_g)
      p_mid = pose(ia[1], r_g, ta[1], r_g)
      p_end = pose(ia[2], r_g, ta[2], r_g)

      # Compact Jacobian-derived radial peel-off (~10 mm off cap, no dramatic wing-flap!)
      p_peel1 = dict(p_end)
      p_peel1['orca_right_index_pip'] = 0.42
      p_peel1['orca_right_thumb_cmc'] = -0.79
      p_peel1['orca_right_thumb_abd'] = -0.31
      p_peel1['orca_right_thumb_dip'] = 1.80
      p_peel2 = dict(p_peel1)
      p_peel2['orca_right_index_mcp'] = 0.25
      p_peel2['orca_right_thumb_mcp'] = 0.55

      tag = f'Mid-Air Unscrewing CCW (Wrist LOCKED): Turn {cyc}'
      if cyc == 1:
        yield from self._seg(f'{tag} — Position Thumb+Index', p_open, 0.26 * SPIN_SCALE)
      else:
        yield from self._seg_arc(f'{tag} — Glide back to start', [p_hover, p_open], 0.34 * SPIN_SCALE)
      yield from self._seg(f'{tag} — Pinch cap', p_eng, 0.22 * SPIN_SCALE)
      if cyc == 4:
        self.on_event('3_unscrewing')
      yield from self._seg_arc(f'{tag} — Smooth twist CCW', [p_mid, p_end], 0.50 * SPIN_SCALE)
      yield from self._seg_arc(f'{tag} — Release gently', [p_peel1, p_peel2], 0.28 * SPIN_SCALE)

      if self.cap_deg() >= target_deg:
        break

  def _detach_lift_and_replace_cap(self, base_hold: dict[str, float]) -> Iterator[None]:
    """Pinches the unscrewed cap with Thumb+Index, detaches it completely under gravity, lifts
    and holds it ~36 mm clear of the open hollow bottle mouth, then places it back on the neck
    and re-engages the threads!
    """
    m, d = self.m, self.d
    p_wide = self._wide_pose(base_hold)
    c0 = d.site('cap_center_site').xpos.copy()
    R0 = d.xmat[self.can_bid].reshape(3, 3).copy()
    i_seed = {'orca_right_index_abd': 0.20, 'orca_right_index_mcp': 0.70, 'orca_right_index_pip': 1.25}
    t_seed = {'orca_right_thumb_cmc': -0.60, 'orca_right_thumb_abd': -0.15, 'orca_right_thumb_mcp': 0.90, 'orca_right_thumb_dip': 1.25}
    sq_i = self._set_seed(d.qpos, i_seed)
    sq_t = self._set_seed(d.qpos, t_seed)

    def pinch_at(off_mm: list[float], rad: float = 0.0150) -> dict[str, float]:
      off = np.array(off_mm, dtype=np.float64) / 1000.0
      ai, at = math.radians(-165.0), math.radians(-15.0)
      ti = c0 + R0 @ (off + np.array([rad * math.cos(ai), rad * math.sin(ai), -0.001]))
      tt = c0 + R0 @ (off + np.array([rad * math.cos(at), rad * math.sin(at), -0.001]))
      p = dict(base_hold)
      p.update(solve_ik(m, sq_i, {'orca_right_index_tip': ti}, INDEX_J))
      p.update(solve_ik(m, sq_t, {'orca_right_thumb_tip': tt}, THUMB_J))
      return p

    # 1. Position Thumb + Index squarely opposite each other and pinch the unscrewed cap firmly
    # With limited thumb torque, allow both pads to settle before releasing the threads.
    pinch_time = 0.50 if m.actuator(jnt_to_act("orca_right_thumb_mcp")).forcerange[1] < 0.30 else 0.25
    yield from self._seg('Phase 3: Positioning Thumb + Index to lift cap off', pinch_at([0, 0, 0], 0.036), pinch_time)
    yield from self._seg('Phase 3: Firmly pinching detached cap with Thumb + Index', pinch_at([0, 0, 0], 0.0152), pinch_time)

    # 2. Detach cap from bottle threads -> true 6-DOF free body under -9.81 m/s^2 gravity!
    if self.weld_id >= 0:
      d.eq_active[self.weld_id] = 0
    self.cap_detached = True

    # 3. Lift straight up to clear bottle threads, then carry up & aside to expose the open mouth!
    yield from self._seg('Phase 3: Lifting cap straight off open bottle mouth!', pinch_at([0, -4, +12], 0.0148), 0.42)
    yield from self._seg('Phase 3: Holding detached cap aside (bottle open in mid-air!)', pinch_at([-20, -24, +20], 0.0148), 0.55)
    self.on_event('4_cap_off')
    yield from self._seg('Phase 3: Cap OFF — open bottle held by Middle+Ring+Pinky!', pinch_at([-20, -24, +20], 0.0148), 0.70)

    # 4. Carry detached cap cleanly back over the open bottle mouth and seat onto top thread!
    yield from self._seg('Phase 4: Bringing cap back over open bottle mouth', pinch_at([-4, -6, +14], 0.0148), 0.55)
    yield from self._seg('Phase 4: Seating cap squarely back onto bottle threads', pinch_at([0, 0, +2], 0.0155), 0.50)

    # Check real physical alignment between free 6-DOF cap and bottle neck before re-engaging thread!
    cap_p = d.xpos[self.cap_bid].copy()
    neck_p = d.site('neck_top_site').xpos.copy()
    R_can = d.xmat[self.can_bid].reshape(3, 3)
    R_cap = d.xmat[self.cap_bid].reshape(3, 3)
    rel = R_can.T @ (cap_p - neck_p)
    radial_mm = math.hypot(rel[0], rel[1]) * 1000.0
    z_mm = rel[2] * 1000.0
    tilt_deg = math.degrees(math.acos(float(np.clip(np.dot(R_can[:, 2], R_cap[:, 2]), -1.0, 1.0))))
    self.replace_err_mm = radial_mm

    if radial_mm < 10.0 and -2.0 <= z_mm <= 18.0 and tilt_deg < 28.0:
      if self.weld_id >= 0:
        d.eq_active[self.weld_id] = 1
      self.cap_detached = False
      self.reattached_ok = True
      yield from self._seg(
          f'Phase 4: First thread caught! (err={radial_mm:.1f} mm, tilt={tilt_deg:.1f} deg)',
          pinch_at([0, 0, +2], 0.0170), 0.18,
      )
      yield from self._seg('Phase 4: Opening Thumb + Index to start re-screwing', p_wide, 0.25)
    else:
      self.reattached_ok = False
      yield from self._seg(
          f'Phase 4: Cap alignment missed neck (err={radial_mm:.1f} mm, tilt={tilt_deg:.1f} deg)',
          p_wide, 0.30,
      )

  def _tighten_cap(
      self,
      base_hold: dict[str, float],
      target_deg: float,
  ) -> Iterator[None]:
    """Slow, compact, 1-to-1 circular-IK CW (-Z) Thumb + Index pinch-turns (exact mirror of unscrewing!)."""
    m, d = self.m, self.d
    i_seed = {'orca_right_index_abd': 0.05, 'orca_right_index_mcp': 0.90, 'orca_right_index_pip': 1.35}
    t_seed = {'orca_right_thumb_cmc': -0.50, 'orca_right_thumb_abd': -0.10, 'orca_right_thumb_mcp': 1.05, 'orca_right_thumb_dip': 1.45}
    ia = (-105.0, -125.0, -145.0, -165.0)
    ta = (-10.0, -30.0, -50.0, -70.0)
    r_o, r_g = 0.032, 0.0176

    for cyc in range(1, MAX_TIGHTEN_STROKES + 1):
      self.stroke_idx = cyc
      c_pos = d.site('cap_center_site').xpos.copy()
      R = d.xmat[self.can_bid].reshape(3, 3)
      sq_i = self._set_seed(d.qpos, i_seed)
      sq_t = self._set_seed(d.qpos, t_seed)

      def cap_pt(deg_ang: float, rad: float, dz: float) -> np.ndarray:
        a = math.radians(deg_ang)
        return c_pos + R @ np.array([rad * math.cos(a), rad * math.sin(a), dz], dtype=np.float64)

      def pose(iv: float, ir: float, tv: float, tr: float, dz_i: float = 0.004, dz_t: float = 0.002) -> dict[str, float]:
        p = dict(base_hold)
        p.update(solve_ik(m, sq_i, {'orca_right_index_tip': cap_pt(iv, ir, dz_i)}, INDEX_J))
        p.update(solve_ik(m, sq_t, {'orca_right_thumb_tip': cap_pt(tv, tr, dz_t)}, THUMB_J))
        return p

      p_mid_o = pose(-135.0, r_o, -40.0, r_o, -0.002, 0.001)
      p_st_o = pose(ia[0], r_o, ta[0], r_o, -0.003, 0.001)
      # Strictly descending reachable targets (-3.0 -> -5.4 mm for Index, +1.0 -> -1.4 mm for Thumb)
      # so Index NEVER hits the upper abd limit or drags upward while screwing the cap DOWN!
      dz_i_pts = (-0.0030, -0.0038, -0.0046, -0.0054)
      dz_t_pts = (+0.0010, +0.0002, -0.0006, -0.0014)
      p_pts = [pose(iv, r_g, tv, r_g, di, dt) for iv, tv, di, dt in zip(ia, ta, dz_i_pts, dz_t_pts)]
      p_en_o = pose(ia[-1], r_o, ta[-1], r_o, -0.004, 0.000)

      tag = f'Mid-Air Re-Tightening CW (Wrist LOCKED): Turn {cyc}'
      if cyc == 1:
        yield from self._seg(f'{tag} — Position Thumb+Index', p_st_o, 0.28 * SPIN_SCALE)
      else:
        yield from self._seg_arc(f'{tag} — Glide back to start', [p_mid_o, p_st_o], 0.36 * SPIN_SCALE)
      yield from self._seg(f'{tag} — Pinch cap', p_pts[0], 0.22 * SPIN_SCALE)
      if cyc == 2:
        self.on_event('5_retightening')
      # Continuous 4-point circular IK CW twist: BOTH Index & Thumb stay glued 1-to-1 to cap!
      yield from self._seg_arc(f'{tag} — Smooth twist CW', p_pts[1:], 0.52 * SPIN_SCALE)
      yield from self._seg(f'{tag} — Release gently', p_en_o, 0.24 * SPIN_SCALE)

      if self.cap_deg() <= target_deg:
        break

  def _set_down_upright(self, p_wide: dict[str, float]) -> Iterator[None]:
    """Levels wrist, lowers closed bottle gently onto workbench, releases fingers, and retracts along +Y."""
    self.wrist_locked = False
    put_down = dict(p_wide)
    put_down['hand_tz'] = -0.006
    put_down['hand_pitch'] = +0.06
    yield from self._seg('Final: Setting sealed bottle gently back onto workbench', put_down, 0.80)
    put_down2 = dict(put_down)
    put_down2['hand_tz'] = -0.012
    yield from self._seg('Final: Seating bottle base flat on workbench', put_down2, 0.30)
    open_pip = dict(put_down2)
    open_pip.update({
        'orca_right_middle_pip': 0.05,
        'orca_right_ring_pip': 0.05,
        'orca_right_pinky_pip': 0.05,
    })
    yield from self._seg('Final: Un-curling fingertips off bottle', open_pip, 0.30)
    open_fingers = dict(open_pip)
    open_fingers.update({
        'orca_right_middle_mcp': -0.35, 'orca_right_middle_pip': -0.10,
        'orca_right_ring_mcp': -0.35, 'orca_right_ring_pip': -0.10,
        'orca_right_pinky_mcp': -0.35, 'orca_right_pinky_pip': -0.10,
    })
    yield from self._seg('Final: Opening palm cleanly off upright bottle', open_fingers, 0.35)
    rel = dict(open_fingers)
    rel['hand_ty'] = +0.090
    rel['hand_tz'] = +0.002
    rel['hand_pitch'] = 0.0
    yield from self._seg('Final: Retracting hand clear of sealed bottle', rel, 0.55)
    yield from self._seg('Settled upright on workbench', rel, 0.45)
    self.on_event('6_done')

  def _program(self) -> Iterator[None]:
    yield from self._seg('Ready: CERN Sensor Bottle standing on workbench', dict(self.cmd), 0.30)
    self.on_event('0_staged')

    # Phase 1a: Slide palm snugly up against the +Y side of the bottle body (strictly below the cap!)
    app = dict(self.cmd)
    app['hand_tx'] = -0.016
    app['hand_ty'] = -0.012
    app['hand_tz'] = -0.014
    yield from self._seg('Phase 1: Positioning Palm + Middle/Ring/Pinky around bottle', app, 0.45)

    # Phase 1b: Power-wrap Middle + Ring + Pinky firmly around the bottle waist (Thumb & Index OPEN!)
    wrap = dict(app)
    wrap.update({
        'orca_right_middle_abd': 0.02, 'orca_right_middle_mcp': 1.38, 'orca_right_middle_pip': 1.56,
        'orca_right_ring_abd': 0.00, 'orca_right_ring_mcp': 1.40, 'orca_right_ring_pip': 1.58,
        'orca_right_pinky_abd': -0.04, 'orca_right_pinky_mcp': 1.44, 'orca_right_pinky_pip': 1.60,
        'orca_right_index_abd': 0.15, 'orca_right_index_mcp': -0.25, 'orca_right_index_pip': 0.05,
        'orca_right_thumb_cmc': -0.45, 'orca_right_thumb_abd': -0.30,
        'orca_right_thumb_mcp': -0.15, 'orca_right_thumb_dip': -0.10,
    })
    yield from self._seg('Phase 1: Wrapping Middle + Ring + Pinky + Palm (Thumb & Index free!)', wrap, 0.50)
    self.on_event('1_wrapped')

    # Phase 1c: Lift bottle +113 mm straight into MID-AIR (completely off the workbench!)
    lift = dict(wrap)
    lift['hand_tz'] = +0.096
    yield from self._seg('Phase 1: Lifting bottle +113 mm into MID-AIR (3 fingers + palm only!)', lift, 0.75)
    yield from self._seg('Phase 1: Locking all 6 wrist DOFs in mid-air', lift, 0.25)
    self.on_event('2_lifted')

    base_hold = dict(lift)
    for jn in (*WRIST_J, 'orca_right_wrist'):
      base_hold[jn] = self._q(jn)
    self.wrist_locked = True
    p_wide = self._wide_pose(base_hold)

    # Phase 2: One-Handed Helical Unscrewing (>= 385 deg CCW -> cap rises +7.0+ mm to top of threads!)
    yield from self._unscrew_cap(base_hold, scene.UNSCREW_TARGET_DEG + 25.0)
    yield from self._seg(
        f'Cap UNSCREWED in mid-air ({self.cap_deg():.0f} deg, +{self.cap_lift_mm():.1f} mm rise!)',
        p_wide, 0.45,
    )
    self.on_event('4_unscrewed')

    if self.mode == 'remove_and_replace':
      # Phase 3 & 4: Pinch cap, DETACH from threads under gravity, hold aside off open mouth, then replace!
      yield from self._detach_lift_and_replace_cap(base_hold)
      if self.reattached_ok:
        yield from self._tighten_cap(base_hold, 15.0)
        yield from self._seg(
            f'Cap RE-SCREWED flush in mid-air ({self.cap_deg():.0f} deg, +{self.cap_lift_mm():.1f} mm)',
            p_wide, 0.45,
        )
        self.on_event('5_retightened')
      yield from self._set_down_upright(p_wide)

      self.succeeded = (
          self.peak_cap_deg >= scene.UNSCREW_TARGET_DEG
          and self.max_cap_sep_mm >= 25.0
          and self.reattached_ok
          and self.cap_deg() <= 35.0
          and self.canister_tilt_deg() < 12.0
      )
      self.phase_label = (
          f'CAP OFF & BACK ON PASS: Unscrewed {self.peak_cap_deg:.0f} deg -> Lifted {self.max_cap_sep_mm:.0f} mm off -> Re-Sealed to {self.cap_deg():.0f} deg!'
          if self.succeeded else
          f'Ended: peak={self.peak_cap_deg:.0f} deg, sep={self.max_cap_sep_mm:.0f} mm, reattach={self.reattached_ok}, final={self.cap_deg():.0f} deg'
      )

    elif self.mode == 'full_cycle':
      yield from self._tighten_cap(base_hold, 15.0)
      yield from self._seg(
          f'Cap RE-TIGHTENED flush in mid-air ({self.cap_deg():.0f} deg, +{self.cap_lift_mm():.1f} mm)',
          p_wide, 0.50,
      )
      self.on_event('5_retightened')
      yield from self._set_down_upright(p_wide)

      self.succeeded = (
          self.peak_cap_deg >= scene.UNSCREW_TARGET_DEG
          and self.cap_deg() <= 35.0
          and self.canister_tilt_deg() < 12.0
      )
      self.phase_label = (
          f'FULL CYCLE PASS: Unscrewed {self.peak_cap_deg:.0f} deg -> Re-Tightened to {self.cap_deg():.0f} deg!'
          if self.succeeded else
          f'Ended: peak={self.peak_cap_deg:.0f} deg, final={self.cap_deg():.0f} deg, tilt={self.canister_tilt_deg():.1f} deg'
      )
    else:
      self.on_event('5_retightened')
      self.on_event('6_done')
      z_mm = self.canister_z_mm()
      self.succeeded = (
          self.cap_deg() >= scene.UNSCREW_TARGET_DEG
          and z_mm > 80.0
          and self.canister_tilt_deg() < 20.0
      )
      self.phase_label = (
          f'MID-AIR UNSCREW PASS: Cap={self.cap_deg():.0f} deg (+{self.cap_lift_mm():.1f} mm), '
          f'Bottle Z={z_mm:.0f} mm (0 drops!)'
          if self.succeeded else
          f'Ended: cap={self.cap_deg():.0f} deg, Z={z_mm:.0f} mm, tilt={self.canister_tilt_deg():.1f} deg'
      )
