"""Replay the handheld DeWalt DCD791 pick-up, trigger-press, and upright set-down task."""
import json
from pathlib import Path

import mujoco
import numpy as np

from simulation import bench
from simulation import drill_workshop as dw

PLAN = Path(__file__).resolve().parents[1] / 'trajectories' / 'plans' / 'drill_task.json'


def replay(on_step=None):
  cell = dw.Cell()
  m = cell.model
  d = mujoco.MjData(m)
  wp = json.loads(PLAN.read_text(encoding='utf-8'))
  h_open = wp['hand_open']
  h_hold = wp['hand_hold']
  h_press = wp['hand_press']
  trig_adr = m.joint('dewalt_trigger_slide').qposadr[0]

  mujoco.mj_resetData(m, d)
  dw.reset_workpiece(m, d)
  cell.pose(d, cell.home, h_open)
  cell.command(d, cell.home, h_open)
  mujoco.mj_step(m, d, 500)
  drill0 = d.body('dewalt_drill').xpos.copy()

  lift_peak_mm = 0.0
  trig_peak_mm = 0.0

  def move(name, path, initial, target, seconds):
    nonlocal lift_peak_mm, trig_peak_mm
    path = np.asarray(path, dtype=float)
    steps = round(seconds / m.opt.timestep)
    for tick in range(1, steps + 1):
      s = bench.cell.smooth(tick / steps)
      idx = s * (len(path) - 1)
      l = min(int(idx), len(path) - 1)
      r = min(l + 1, len(path) - 1)
      q = path[l] + (path[r] - path[l]) * (idx - l)
      hand = {j: initial[j] + s * (target[j] - initial[j]) for j in target}
      cell.command(d, q, hand)
      mujoco.mj_step(m, d)
      lift_peak_mm = max(lift_peak_mm, float((d.body('dewalt_drill').xpos[2] - drill0[2]) * 1e3))
      trig_peak_mm = max(trig_peak_mm, float(d.qpos[trig_adr] * 1e3))
      if tick % 10 == 0:
        bad = cell.step_failure(d, name, check_contacts=True)
        if bad:
          raise RuntimeError(f'{name}: {bad}')
      if on_step is not None:
        on_step(m, d, name)

  q_grasp = wp['approach'][-1]
  q_lift = wp['lift'][-1]
  q_lower = wp['lower'][-1]

  move('Reach', wp['reach'], h_open, h_open, 2.0)
  move('Approach', wp['approach'], h_open, h_open, 0.8)
  move('Grasp handle', [q_grasp], h_open, h_hold, 0.7)
  move('Lift drill', wp['lift'], h_hold, h_hold, 0.9)
  move('Press trigger', [q_lift], h_hold, h_press, 0.5)
  move('Hold trigger', [q_lift], h_press, h_press, 0.7)
  move('Release trigger', [q_lift], h_press, h_hold, 0.4)
  move('Lower drill', wp['lower'], h_hold, h_hold, 0.9)
  move('Open hand', [q_lower], h_hold, h_open, 0.6)
  move('Retreat', wp['retreat'], h_open, h_open, 0.8)
  move('Return home', wp['return_home'], h_open, h_open, 2.0)
  move('Settle', [cell.home], h_open, h_open, 0.6)

  final_dz_mm = float((d.body('dewalt_drill').xpos[2] - drill0[2]) * 1e3)
  final_rzz = float(d.body('dewalt_drill').xmat[8])
  final_trig_mm = float(d.qpos[trig_adr] * 1e3)
  ok = (lift_peak_mm >= 60.0) and (trig_peak_mm >= 6.0) and (final_rzz >= 0.98) and (abs(final_dz_mm) <= 5.0)
  return {
      'ok': ok,
      'lift_peak_mm': round(lift_peak_mm, 1),
      'trigger_peak_mm': round(trig_peak_mm, 2),
      'final_trigger_mm': round(final_trig_mm, 2),
      'final_dz_mm': round(final_dz_mm, 2),
      'final_rzz': round(final_rzz, 4),
  }


if __name__ == '__main__':
  result = replay()
  print(json.dumps(result, indent=2))
  raise SystemExit(0 if result['ok'] else 1)
