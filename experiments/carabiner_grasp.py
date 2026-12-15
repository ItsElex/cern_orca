"""Replay the full carabiner unhook and re-hook cycle with the workshop UR5 and ORCA hand."""
import json
from pathlib import Path

import mujoco
import numpy as np

from experiments import carabiner_workshop as station

PLAN = Path(__file__).resolve().parents[1] / 'trajectories' / 'plans' / 'carabiner_grasp.json'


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
      if (spine or geoms[frame_index] == 'carabiner_gate_bar') and body.startswith('orca_right_'):
        fingers.add(body.removeprefix('orca_right_').split('_')[0])
      on_rail |= body == 'carabiner_rail_mount'
  return fingers, on_rail


def replay(on_step=None):
  cell = station.Cell()
  m = cell.model
  d = mujoco.MjData(m)
  waypoints = json.loads(PLAN.read_text(encoding='utf8'))
  h_open = waypoints['hand_open']
  h_grasp = waypoints['hand_grasp']
  h_gate = waypoints['hand_gate_open']
  h_snap = waypoints['hand_snap']
  gate_adr = m.joint('carabiner_gate_hinge').qposadr[0]

  cell.pose(d, cell.home, h_open)
  cell.command(d, cell.home, h_open)
  mujoco.mj_step(m, d, 1500)

  gate_peak_deg = 0.0

  def move(name, path, initial, target, seconds):
    nonlocal gate_peak_deg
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
      gate_peak_deg = max(gate_peak_deg, float(np.degrees(d.qpos[gate_adr])))
      if tick % 10 == 0:
        failure = cell.step_failure(d, name, check_contacts=True)
        if failure:
          raise RuntimeError(f'{name}: {failure}')
      if on_step is not None:
        on_step(m, d, name)

  def transit_seconds(path):
    arr = np.asarray(path, dtype=float)
    travel = np.abs(np.diff(arr, axis=0)).sum(axis=0).max()
    return max(2.2, 2.0 * travel / 0.8)

  q_grasp = waypoints['seat'][-1]
  q_unhook = waypoints['unhook_out'][-1]
  q_rehook = waypoints['rehook_in'][-1]

  # 1. Reach & straddle-approach carabiner spine
  move('Reach', waypoints['reach'], h_open, h_open, transit_seconds(waypoints['reach']))
  move('Stabilize', [waypoints['reach'][-1]], h_open, h_open, 0.35)
  move('Approach slide', waypoints['slide'], h_open, h_open, 0.70)
  move('Approach seat', waypoints['seat'], h_open, h_open, 0.50)

  # 2. Grasp spine with 4 fingers & open gate with thumb
  move('Grasp spine', [q_grasp], h_open, h_grasp, 0.60)
  move('Open gate', [q_grasp], h_grasp, h_gate, 0.60)

  # 3. Unhook cleanly off the stainless rail & hold in mid-air
  move('Unhook mid', waypoints['unhook_mid'], h_gate, h_gate, 0.60)
  move('Unhook out', waypoints['unhook_out'], h_gate, h_gate, 0.70)
  move('Hold unhooked', [q_unhook], h_gate, h_gate, 0.50)
  unhook_digits, unhook_on_rail = contacts(m, d)
  unhook_clearance_mm = float(1000.0 * (station.BAR[0] - d.body('carabiner').xpos[0]))
  unhook_ok = (not unhook_on_rail) and (unhook_clearance_mm >= 55.0) and (len(unhook_digits - {'carpals'}) >= 2)

  # 4. Re-hook back onto the rail & snap gate shut
  move('Re-hook drop', waypoints['rehook_drop'], h_gate, h_gate, 0.40)
  move('Re-hook over rail', waypoints['rehook_in'], h_gate, h_gate, 0.90)
  move('Snap gate', [q_rehook], h_gate, h_snap, 0.60)

  # 5. Release, retreat cleanly, and return home
  move('Release', [q_rehook], h_snap, h_open, 0.60)
  move('Retreat Y', waypoints['retreat_y'], h_open, h_open, 0.50)
  move('Retreat X', waypoints['retreat_x'], h_open, h_open, 0.80)
  move('Return home', waypoints['return_home'], h_open, h_open, transit_seconds(waypoints['return_home']))
  move('Settle', [cell.home], h_open, h_open, 0.60)

  final_digits, final_on_rail = contacts(m, d)
  final_gate_deg = float(np.degrees(d.qpos[gate_adr]))
  final_z = float(d.body('carabiner').xpos[2])
  rehook_ok = (
      final_on_rail
      and len(final_digits) == 0
      and final_z > station.DISK + 0.100
      and abs(final_gate_deg) < 1.0
  )

  return dict(
      ok=bool(unhook_ok and rehook_ok and gate_peak_deg >= 25.0),
      unhook_ok=bool(unhook_ok),
      rehook_ok=bool(rehook_ok),
      unhook_clearance_mm=round(unhook_clearance_mm, 1),
      unhook_hand_contacts=sorted(unhook_digits),
      gate_peak_deg=round(gate_peak_deg, 1),
      final_gate_deg=round(final_gate_deg, 2),
      final_carabiner_z_m=round(final_z, 4),
      rail_loaded=bool(final_on_rail),
      final_hand_contacts=sorted(final_digits),
  )


if __name__ == '__main__':
  result = replay()
  print(json.dumps(result, indent=2))
  raise SystemExit(0 if result['ok'] else 1)
