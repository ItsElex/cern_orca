"""Replay the full carabiner unhook, 180-degree yaw turn, and opposite-direction re-hook cycle."""
import json
from pathlib import Path

import mujoco
import numpy as np

from experiments import carabiner_grasp as grasp
from experiments import carabiner_workshop as station

PLAN = Path(__file__).resolve().parents[1] / 'trajectories' / 'plans' / 'carabiner_flip.json'


def replay(on_step=None):
  cell = station.Cell()
  m = cell.model
  d = mujoco.MjData(m)
  waypoints = json.loads(PLAN.read_text(encoding='utf8'))
  h_open = waypoints['hand_open']
  h_grasp = waypoints['hand_grasp']
  h_gate = waypoints['hand_gate_open']
  h_carry = waypoints['hand_carry']
  h_snap = waypoints['hand_snap']
  gate_adr = m.joint('carabiner_gate_hinge').qposadr[0]

  cell.pose(d, cell.home, h_open)
  cell.command(d, cell.home, h_open)
  mujoco.mj_step(m, d, 1500)
  start_rxx = float(d.body('carabiner').xmat[0])
  start_rzz = float(d.body('carabiner').xmat[8])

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
  q_opp_clip = waypoints['opp_clip'][-1]

  # 1. Reach & straddle-approach carabiner spine (facing +X, Rxx=+1, Rzz=+1)
  move('Reach', waypoints['reach'], h_open, h_open, transit_seconds(waypoints['reach']))
  move('Stabilize', [waypoints['reach'][-1]], h_open, h_open, 0.35)
  move('Approach slide', waypoints['slide'], h_open, h_open, 0.70)
  move('Approach seat', waypoints['seat'], h_open, h_open, 0.50)

  # 2. Grasp spine with 4 fingers & open gate with thumb
  move('Grasp spine', [q_grasp], h_open, h_grasp, 0.60)
  move('Open gate', [q_grasp], h_grasp, h_gate, 0.60)

  # 3. Unhook cleanly off the rail
  move('Unhook mid', waypoints['unhook_mid'], h_gate, h_gate, 0.60)
  move('Unhook out', waypoints['unhook_out'], h_gate, h_gate, 0.70)
  unhook_digits, unhook_on_rail = grasp.contacts(m, d)
  unhook_clearance_mm = float(1000.0 * (station.BAR[0] - d.body('carabiner').xpos[0]))
  unhook_ok = (not unhook_on_rail) and (unhook_clearance_mm >= 55.0) and (len(unhook_digits - {'carpals'}) >= 2)

  # 4. Pull out clear and rotate ~180 degrees around vertical Z (facing opposite direction, still upright!)
  move('Drop under rail', waypoints['drop_under'], h_gate, h_carry, 0.40)
  move('Pull out clear', waypoints['pull_out'], h_carry, h_carry, 0.90)
  move('Lift clear', waypoints['lift_open'], h_carry, h_carry, 0.80)
  move('Turn opposite direction', waypoints['turn_opposite'], h_carry, h_carry, 2.80)
  turned_rxx = float(d.body('carabiner').xmat[0])
  turned_rzz = float(d.body('carabiner').xmat[8])

  # 5. Slide under rail to +X side, lift to gate height, clip onto rail facing -X, and snap gate shut
  move('Slide under rail', waypoints['opp_in'], h_carry, h_gate, 0.90)
  move('Align opposite gate', waypoints['opp_up'], h_gate, h_gate, 0.50)
  move('Clip opposite onto rail', waypoints['opp_clip'], h_gate, h_gate, 0.90)
  move('Snap gate', [q_opp_clip], h_gate, h_snap, 0.60)

  # 6. Release, retreat cleanly, and return home
  move('Release', [q_opp_clip], h_snap, h_open, 0.60)
  move('Retreat Y', waypoints['opp_ret_y'], h_open, h_open, 0.50)
  move('Retreat clear', waypoints['opp_ret_bk'], h_open, h_open, 0.70)
  move('Return home', waypoints['return_home'], h_open, h_open, transit_seconds(waypoints['return_home']))
  move('Settle', [cell.home], h_open, h_open, 0.80)

  final_digits, final_on_rail = grasp.contacts(m, d)
  final_gate_deg = float(np.degrees(d.qpos[gate_adr]))
  final_z = float(d.body('carabiner').xpos[2])
  final_rxx = float(d.body('carabiner').xmat[0])
  final_rzz = float(d.body('carabiner').xmat[8])
  turned_ok = (start_rxx > 0.8) and (start_rzz > 0.8) and (turned_rxx < -0.7) and (final_rxx < -0.7) and (final_rzz > 0.8)
  rehook_ok = (
      final_on_rail
      and len(final_digits) == 0
      and final_z > station.DISK + 0.100
      and abs(final_gate_deg) < 1.0
  )

  return dict(
      ok=bool(unhook_ok and turned_ok and rehook_ok and gate_peak_deg >= 25.0),
      unhook_ok=bool(unhook_ok),
      turned_opposite_ok=bool(turned_ok),
      rehook_ok=bool(rehook_ok),
      unhook_clearance_mm=round(unhook_clearance_mm, 1),
      unhook_hand_contacts=sorted(unhook_digits),
      start_rxx=round(start_rxx, 3),
      turned_rxx=round(turned_rxx, 3),
      final_rxx=round(final_rxx, 3),
      final_rzz=round(final_rzz, 3),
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
