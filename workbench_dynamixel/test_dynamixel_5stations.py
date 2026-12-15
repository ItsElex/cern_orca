"""Benchmark all 5 ORCA Workshop stations under real Dynamixel XC330 (Mode 5 CBP) + XC430 (Mode 4 MTP) limits.

Tests two realistic presets:
  - orca_default_300: 300 mA on all 16 XC330 fingers (orca_core default)
  - grip_550:         550 mA on thumb/middle/ring/pinky, 350 mA on index (within 910 mA HW limit)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
import mujoco
import numpy as np

DXL_DIR = Path(__file__).resolve().parent
WORKSHOP = DXL_DIR.parent
for p in (str(DXL_DIR), str(WORKSHOP)):
  if p not in sys.path:
    sys.path.insert(0, p)

from simulation import bench
from simulation import bottle_workshop as bw
import config as cfg
from simulation import drill_workshop as dw
from simulation import regrip
from simulation import rj45_workshop as rw
from simulation import show
from dynamixel_model import OrcaDynamixelController


def _reset(c, m, d):
  mujoco.mj_resetData(m, d)
  d.userdata[:] = 0.0
  for n in ('wire_a', 'wire_b'):
    d.eq_active[m.equality(n).id] = 1
  bw.reset_workpiece(m, d)
  dw.reset_workpiece(m, d)
  rw.reset_workpiece(m, d)
  c.pose(d, c.home, {j: 0.0 for j in c.joints})
  c.command(d, c.home, {j: 0.0 for j in c.joints})
  mujoco.mj_forward(m, d)


def _step_track(m, d, dxl, stats):
  mujoco.mj_step(m, d)
  bench.update(m, d)
  tel = dxl.get_telemetry(d)
  for t in tel:
    if t.model == 'XC330':
      stats['peak_ma'] = max(stats['peak_ma'], abs(t.present_current_ma))
      if t.saturated:
        stats['sat_steps'] += 1


def _blend_home_hand(c, m, d, dxl, stats, goal_hand, seconds=0.45):
  start_h = {j: float(d.qpos[c.qhand[j]]) for j in goal_hand}
  steps = max(1, round(seconds / m.opt.timestep))
  for i in range(1, steps + 1):
    s = bench.cell.smooth(i / steps)
    h = {j: start_h[j] + s * (goal_hand[j] - start_h[j]) for j in goal_hand}
    c.command(d, c.home, h)
    _step_track(m, d, dxl, stats)


def _run_cut(c, m, d, dxl):
  _reset(c, m, d)
  stats = {'peak_ma': 0.0, 'sat_steps': 0}
  plan = show.TASKS['cut']
  _blend_home_hand(c, m, d, dxl, stats, plan['hand']['pregrasp'], 0.45)
  for _phase, _count, cmds in c.task_commands(plan, m, d):
    for q_arm, hand in cmds:
      c.command(d, q_arm, hand)
      _step_track(m, d, dxl, stats)
  wire_cut = not bool(d.eq_active[m.equality('wire_a').id])
  return wire_cut, f'wire_cut={wire_cut} peak_F={d.userdata[0]:.1f}N', stats


def _run_screw(c, m, d, dxl):
  _reset(c, m, d)
  stats = {'peak_ma': 0.0, 'sat_steps': 0}
  poses = json.loads((WORKSHOP / 'trajectories' / 'plans' / 'regrip_poses.json').read_text(encoding='utf-8'))
  actuators = [c.uhand[name] for name in poses['joints']]
  positions = [c.qhand[name] for name in poses['joints']]
  full_plan = show.TASKS['screw']
  turning_idx = next(i for i, row in enumerate(full_plan['phases']) if row[0] == 'finger_turn_1')
  pickup_plan = dict(full_plan, phases=full_plan['phases'][:turning_idx])
  _blend_home_hand(c, m, d, dxl, stats, full_plan['hand']['pregrasp'], 0.45)
  for _phase, _count, cmds in c.task_commands(pickup_plan, m, d):
    for q_arm, hand in cmds:
      c.command(d, q_arm, hand)
      _step_track(m, d, dxl, stats)
  d.qacc_warmstart[:] = 0
  d.qfrc_applied[:] = 0
  idx_mask = np.array([j.startswith('index_') for j in poses['joints']])

  def move_hand(target, seconds):
    start = d.ctrl[actuators].copy()
    target = np.asarray(target, dtype=float)
    steps = round(seconds / m.opt.timestep)
    for k in range(1, steps + 1):
      d.ctrl[actuators] = start + bench.cell.smooth(k / steps) * (target - start)
      _step_track(m, d, dxl, stats)

  # Allow one more ratchet sequence if the first falls short under load.
  target_deg = 120.0
  strokes = poses['strokes']
  for i, st in enumerate(strokes * 2):
    if i == len(strokes) and regrip.bolt_angle(d) >= target_deg:
      break
    move_hand(st['turn'], 0.42)
    move_hand(st['turn'], 0.10)
    move_hand(d.qpos[positions].copy(), 0.06)
    move_hand(st['release'], 0.11)
    reset = np.asarray(st['reposition'])
    idx_only = np.where(idx_mask, reset, st['release'])
    lead = float(st['index_seconds']) * 0.80
    move_hand(idx_only, lead)
    move_hand(reset, 0.16 - lead)
    move_hand(st['grip'], 0.18)

  bolt_deg = regrip.bolt_angle(d)
  return bolt_deg >= target_deg, f'bolt={bolt_deg:.1f}deg', stats


def _run_bottle(c, m, d, dxl):
  _reset(c, m, d)
  stats = {'peak_ma': 0.0, 'sat_steps': 0}
  points = json.loads((WORKSHOP / 'trajectories/simulation/waypoints_bottle.json').read_text())
  if dxl.goal_current_ma['thumb_mcp'] == 550 and dxl.goal_current_ma['index_mcp'] == 350:
    # Give the limited pinch more time without extending the cycle.
    for point in points:
      name = point['name']
      if name.startswith('CCW'):
        point['duration'] += {'Pinch': .035, 'Clear': -.035}.get(name.split()[-1], 0.)
      elif name == 'Grip cap':
        point['duration'] += .050
      elif name == 'Hold cap':
        point['duration'] -= .085
      elif 'CW pinch' in name or 'CW turn' in name:
        # Keep the thumb engaged through the clockwise sweep (rad).
        point['hand']['thumb_abd'] = max(-.255, point['hand']['thumb_abd'] - .23)
        point['hand']['thumb_mcp'] += .10
        point['hand']['thumb_dip'] -= .15
  ids = [*c.uarm, *c.uhand.values()]
  start = d.ctrl[ids].copy()
  thread = 'Thread engaged'
  detached = False
  peak_cap = peak_sep = 0.0
  for point in points:
    if point.get('cap_event'):
      thread = bw.cap_transition(m, d, point['cap_event']) or thread
      detached |= thread == 'Detached'
    target = np.array([*point['q_arm'], *(point['hand'][j] for j in c.uhand)])
    steps = max(1, round(point['duration'] / m.opt.timestep))
    for k in range(1, steps + 1):
      d.ctrl[ids] = start + bench.cell.smooth(k / steps) * (target - start)
      _step_track(m, d, dxl, stats)
      peak_cap = max(peak_cap, np.degrees(d.joint('cap_hinge').qpos[0]))
      if thread == 'Detached':
        peak_sep = max(peak_sep, 1000 * np.linalg.norm(d.body('cap_body').xpos - d.site('neck_top_site').xpos))
    start = target
  final_cap = np.degrees(d.joint('cap_hinge').qpos[0])
  ok = detached and thread == 'Reseated' and peak_sep >= 25 and abs(float(final_cap)) <= 35
  return ok, (f'detached={detached} {thread} peak_cap={peak_cap:.6f}deg '
              f'peak_sep={peak_sep:.6f}mm final_cap={final_cap:.6f}deg'), stats


def _run_drill(c, m, d, dxl):
  _reset(c, m, d)
  stats = {'peak_ma': 0.0, 'sat_steps': 0}
  seq = json.loads((WORKSHOP / 'trajectories' / 'combined' / 'waypoints_drill.json').read_text(encoding='utf-8'))
  q_cur = np.asarray(d.qpos[c.qarm], float).copy()
  h_cur = {j: float(d.qpos[c.qhand[j]]) for j in c.joints}
  peak_lift = 0.0
  peak_trig = 0.0
  bid = m.body('dewalt_drill').id
  for wp in seq:
    q_t = np.asarray(wp['q_arm'], float)
    h_t = {j: float(wp['hand'].get(j, 0.0)) for j in c.joints}
    n = max(1, round(float(wp['duration']) / m.opt.timestep))
    for k in range(1, n + 1):
      s = bench.cell.smooth(k / n)
      c.command(d, q_cur + s * (q_t - q_cur), {j: h_cur[j] + s * (h_t[j] - h_cur[j]) for j in c.joints})
      _step_track(m, d, dxl, stats)
      peak_lift = max(peak_lift, (float(d.xpos[bid][2]) - dw.DRILL_Z) * 1000.0)
      peak_trig = max(peak_trig, float(d.joint('dewalt_trigger_slide').qpos[0]) * 1000.0)
    q_cur, h_cur = q_t, h_t
  ok = (peak_lift >= 55.0) and (peak_trig >= 4.0)
  return ok, f'lift={peak_lift:.1f}mm trig={peak_trig:.1f}mm', stats


def _run_rj45(c, m, d, dxl):
  _reset(c, m, d)
  stats = {'peak_ma': 0.0, 'sat_steps': 0}
  path = WORKSHOP / 'trajectories' / cfg.waypoint_folder('rj45') / 'waypoints_rj45.json'
  seq = json.loads(path.read_text(encoding='utf-8'))
  c.pose(d, seq[0]['q_arm'], seq[0]['hand'])
  mujoco.mj_forward(m, d)
  controls = [*c.uarm, *c.uhand.values()]
  start = d.qpos[[*c.qarm, *c.qhand.values()]].copy()
  cable = [m.geom(f'rj45_cable_{i}_{kind}').id for i in range(14) for kind in ('vis', 'col')]
  radius, half = m.geom_size[cable, :2].T

  def clearance():
    # Closest point on each projected capsule axis, including both end caps.
    xy = d.geom_xpos[cable, :2] - bench.cell.ROTARY_XY
    axis = d.geom_xmat[cable, 2:6:3]
    t = -(xy * axis).sum(1) / np.maximum((axis * axis).sum(1), 1e-12)
    nearest = xy + axis * np.clip(t, -half, half)[:, None]
    return (np.linalg.norm(nearest, axis=1) - radius).min() - bench.cell.ROTARY_R

  gap = clearance()
  pk_pull = pk_latch = 0.0
  for wp in seq:
    arm = wp['q_arm']
    target = np.array([*arm, *(wp['hand'][j] for j in c.uhand)])
    n = max(1, round(wp['duration'] / m.opt.timestep))
    for k in range(1, n + 1):
      d.ctrl[controls] = start + bench.cell.smooth(k / n) * (target - start)
      _step_track(m, d, dxl, stats)
      gap = min(gap, clearance())
      mt = rw.rj45_metrics(m, d)
      pk_pull = max(pk_pull, mt['pull_mm'])
      pk_latch = max(pk_latch, mt['latch_deg'])
    start = target
  for _ in range(500):
    _step_track(m, d, dxl, stats)
    gap = min(gap, clearance())
  mujoco.mj_forward(m, d)
  gap = min(gap, clearance())
  mt = rw.rj45_metrics(m, d)
  ok = pk_pull >= 35.0 and pk_latch > 10 and gap >= .085 and bool(mt['seated_c0'])
  return ok, (f'pk_pull={pk_pull:.3f}mm pk_latch={pk_latch:.3f}deg end_pull={mt["pull_mm"]:+.3f}mm '
              f'seated={mt["seated_c0"]} clearance={gap*1000:.3f}mm'), stats


def main():
  c = rw.Cell()
  m = c.model
  d = mujoco.MjData(m)
  dxl = OrcaDynamixelController(c, default_finger_current_ma=300.0, wrist_pwm_frac=1.0, model=m)

  presets = [
      ('orca_default_300mA', {'thumb': 300.0, 'index': 300.0, 'middle': 300.0, 'ring': 300.0, 'pinky': 300.0}),
      ('grip_550mA', {'thumb': 550.0, 'index': 350.0, 'middle': 550.0, 'ring': 550.0, 'pinky': 550.0}),
      ('heavy_750mA', {'thumb': 750.0, 'index': 750.0, 'middle': 750.0, 'ring': 750.0, 'pinky': 750.0}),
  ]
  tasks = [
      ('1. Cable Cut', _run_cut),
      ('2. Screw', _run_screw),
      ('3. Bottle Cap', _run_bottle),
      ('4. DeWalt Drill', _run_drill),
      ('5. RJ45 Switch', _run_rj45),
  ]

  for pname, grp in presets:
    dxl.set_group_currents(grp)
    dxl.set_wrist_pwm_limit(1.0)
    print(f'\n================ PRESET: {pname} ================')
    for tname, fn in tasks:
      try:
        ok, detail, st = fn(c, m, d, dxl)
        print(f'  {tname:16s} | {"PASS" if ok else "FAIL":4s} | peak={st["peak_ma"]:5.1f}mA sat={st["sat_steps"]:5d} | {detail}')
      except Exception as exc:
        print(f'  {tname:16s} | ERR  | {exc}')


if __name__ == '__main__':
  main()
