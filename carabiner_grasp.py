"""Replay the carabiner spine grasp with the workshop UR5 and ORCA hand."""
import json
from pathlib import Path

import mujoco
import numpy as np

import carabiner_workshop as station

PLAN = Path(__file__).with_name('carabiner_grasp.json')


def contacts(m, d):
  """Return the hand bodies loading the frame and whether the rail bears load."""
  fingers = set()
  on_rail = False
  wrench = np.zeros(6)
  for i, contact in enumerate(d.contact):
    geoms = (m.geom(contact.geom1).name, m.geom(contact.geom2).name)
    for frame_index in (0, 1):
      spine = geoms[frame_index].startswith('carabiner_spine_')
      if not spine and geoms[frame_index] != 'carabiner_gate_bar':
        continue
      mujoco.mj_contactForce(m, d, i, wrench)
      if wrench[0] < .025:
        continue
      other = (contact.geom1, contact.geom2)[1 - frame_index]
      body = m.body(m.geom_bodyid[other]).name
      if spine and body.startswith('orca_right_'):
        fingers.add(body.removeprefix('orca_right_').split('_')[0])
      on_rail |= body == 'carabiner_rail_mount'
  return fingers, on_rail


def replay(on_step=None):
  cell = station.Cell()
  m = cell.model
  d = mujoco.MjData(m)
  waypoints = json.loads(PLAN.read_text(encoding='utf8'))
  pre, grip = waypoints['hand_open'], waypoints['hand_grasp']
  cell.pose(d, cell.home, pre)
  cell.command(d, cell.home, pre)
  mujoco.mj_step(m, d, 1700)
  start_z = d.body('carabiner').xpos[2]

  def move(name, path, initial, target, seconds):
    path = np.asarray(path, dtype=float)
    steps = round(seconds / m.opt.timestep)
    for tick in range(1, steps + 1):
      progress = station.bench.cell.smooth(tick / steps)
      path_at = progress * (len(path) - 1)
      left = min(int(path_at), len(path) - 1)
      right = min(left + 1, len(path) - 1)
      q = path[left] + (path[right] - path[left]) * (path_at - left)
      hand = {j: initial[j] + progress * (target[j] - initial[j]) for j in target}
      cell.command(d, q, hand)
      mujoco.mj_step(m, d)
      if tick % 10 == 0:
        failure = cell.step_failure(d, name, check_contacts=True)
        if failure:
          raise RuntimeError(f'{name}: {failure}')
      if on_step is not None:
        on_step(m, d, name)

  q0 = waypoints['approach'][-1]
  q1 = waypoints['lift'][-1]
  reach = np.asarray(waypoints['reach'])
  travel = np.abs(np.diff(reach, axis=0)).sum(axis=0).max()
  move('Reach', reach, pre, pre, max(3.5, 2. * travel / .6))
  move('Approach spine', waypoints['approach'], pre, pre, 1.05)
  move('Close grip', [q0], pre, grip, .65)
  move('Lift off rail', waypoints['lift'], grip, grip, .55)
  move('Hold', [q1], grip, grip, 1.)
  digits, on_rail = contacts(m, d)
  lift_mm = 1000. * (d.body('carabiner').xpos[2] - start_z)
  return dict(ok=lift_mm > 4. and not on_rail and len(digits - {'carpals'}) >= 2,
              lift_mm=round(float(lift_mm), 2), hand_contacts=sorted(digits),
              rail_loaded=on_rail)


if __name__ == '__main__':
  result = replay()
  print(json.dumps(result, indent=2))
  raise SystemExit(0 if result['ok'] else 1)

