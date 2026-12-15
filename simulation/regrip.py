"""Replay a nominal screwdriver regrip trial with the UR5 held at the seated pose."""

import json
from pathlib import Path

import mujoco
import numpy as np

from simulation import bench
import config as cfg
from simulation import show

PLAN = Path(__file__).resolve().parents[1] / 'trajectories' / 'plans' / 'regrip_poses.json'


def heading(d):
  """Handle yaw in degrees around the bench vertical."""
  rotation = d.body('object').xmat
  return float(np.degrees(np.arctan2(rotation[3], rotation[0])))


def angle_change(start, end):
  return (end - start + 180) % 360 - 180


def bolt_angle(d):
  return float(np.degrees(d.joint('sw_screw').qpos[0]))


def alignment(d):
  """Return shaft tilt and the handle cap's distance from the bolt axis."""
  tool = d.body('object')
  axis = tool.xmat.reshape(3, 3)[:, 2]
  tilt = np.degrees(np.arccos(np.clip(axis[2], -1., 1.)))
  # The screwdriver mesh runs 166 mm along its local Z axis from tip to cap.
  cap = tool.xpos + .166 * axis
  offset = 1000. * np.linalg.norm(cap[:2] - d.body('sw_bolt').xpos[:2])
  return float(tilt), float(offset)


DIGITS = ('thumb', 'index', 'middle', 'ring', 'pinky')


def fingertip_loads(m, d):
  """Sum handle-contact normal forces on each distal phalanx, in newtons."""
  distal = {m.body('orca_right_' + name + '_dp').id: i for i, name in enumerate(DIGITS)}
  handle = m.body('object').id
  loads, wrench = np.zeros(len(DIGITS)), np.zeros(6)
  for i, contact in enumerate(d.contact):
    a, b = m.geom_bodyid[contact.geom1], m.geom_bodyid[contact.geom2]
    other = b if a == handle else a if b == handle else None
    if other in distal:
      mujoco.mj_contactForce(m, d, i, wrench)
      loads[distal[other]] += wrench[0]
  return loads


def grip_load(m, d):
  """Sum normal forces from the ORCA fingers on the screwdriver handle."""
  force = np.zeros(6)
  handle = m.body('object').id
  load = 0.
  for i, contact in enumerate(d.contact):
    pair = m.geom_bodyid[[contact.geom1, contact.geom2]]
    if handle in pair and any(m.body(body).name.startswith('orca_right_') for body in pair):
      mujoco.mj_contactForce(m, d, i, force)
      load += force[0]
  return load


def replay(on_step=None, pickup_shift=(0., 0.)):
  """Pick up, seat, and tighten the bolt with measured release/reposition/regrip phases."""
  c = bench.Cell(cfg.HERE / 'light.mjb')
  m = c.model
  if any(pickup_shift):
    for name in bench.MOVES['shift']:
      m.body_pos[m.body(name).id, :2] += pickup_shift
    address = m.joint('object_free').qposadr[0]
    m.qpos0[address:address + 2] += pickup_shift
  poses = json.loads(PLAN.read_text(encoding='utf-8'))
  actuators = [c.uhand[name] for name in poses['joints']]
  positions = [c.qhand[name] for name in poses['joints']]
  old_plan = show.TASKS['screw']
  turning = next(i for i, row in enumerate(old_plan['phases']) if row[0] == 'finger_turn_1')
  pickup = dict(old_plan, phases=old_plan['phases'][:turning])
  d = None

  def capture(_model, data, phase):
    nonlocal d
    d = data
    if on_step is not None:
      on_step(m, d, phase, 0, None)

  result = c.run(pickup, on_step=capture)
  if not result['ok']:
    raise RuntimeError(result)
  # Start the stroke replay from the settled encoder state.
  d.qacc_warmstart[:] = 0
  d.qfrc_applied[:] = 0
  arm_hold = d.ctrl[c.uarm].copy()
  seated_height = d.body('object').xpos[2]
  arm_positions = []

  def move(target, seconds, phase, stroke, anchor=None):
    start = d.ctrl[actuators].copy()
    target = np.asarray(target)
    steps = round(seconds / m.opt.timestep)
    samples = []
    for i in range(1, steps + 1):
      d.ctrl[actuators] = start + bench.cell.smooth(i / steps) * (target - start)
      bench.update(m, d)
      mujoco.mj_step(m, d)
      load = grip_load(m, d) if i % 10 == 0 or i == steps else np.nan
      samples.append((heading(d), bolt_angle(d), d.body('object').xpos[2], load, *alignment(d)))
      arm_positions.append(d.qpos[c.qarm].copy())
      if on_step is not None:
        on_step(m, d, phase, stroke, anchor)
    return np.asarray(samples)

  rows = []
  for i, poses_for_stroke in enumerate(poses['strokes'], 1):
    mujoco.mj_forward(m, d)
    start = bolt_angle(d)
    turning_samples = move(poses_for_stroke['turn'], .53, 'Turn', i)
    settled = move(poses_for_stroke['turn'], .13, 'Turn', i)
    anchor, turned = heading(d), bolt_angle(d)
    easing = move(d.qpos[positions].copy(), .08, 'Ease grip', i, anchor)
    released = move(poses_for_stroke['release'], .14, 'Release pressure', i, anchor)
    reset = np.asarray(poses_for_stroke['reposition'])
    # Give the index a head start. The other fingers keep their release targets,
    # then move while the index maintains its new target.
    index_only = np.where([j.startswith('index_') for j in poses['joints']],
                          reset, poses_for_stroke['release'])
    lead = poses_for_stroke['index_seconds']
    repositioned = np.concatenate((move(index_only, lead, 'Index repositions', i, anchor),
                                   move(reset, .20 - lead, 'Other fingers follow', i, anchor)))
    regripped = move(poses_for_stroke['grip'], .22, 'Regrip', i, anchor)
    samples = np.concatenate((easing, released, repositioned, regripped))
    stroke_samples = np.concatenate((turning_samples, settled, samples))
    path = -np.degrees(np.unwrap(np.radians(stroke_samples[:, 0])))
    rows.append(dict(
        full_stroke_handle_reversal_deg=float(np.max(np.maximum.accumulate(path) - path)),
        bolt_advance_deg=turned - start,
        peak_tilt_deg=float(stroke_samples[:, 4].max()),
        peak_cap_offset_mm=float(stroke_samples[:, 5].max()),
        handle_drift_deg=float(np.max(np.abs(angle_change(anchor, samples[:, 0])))),
        bolt_backtrack_deg=max(0., turned - float(samples[:, 1].min())),
        tool_drop_mm=max(0., 1000 * (seated_height - float(samples[:, 2].min()))),
        peak_turning_grip_n=float(np.nanmax(turning_samples[:, 3])),
        minimum_reposition_grip_n=float(np.nanmin(repositioned[:, 3])),
    ))
  return dict(strokes=rows,
              bolt_angle_deg=bolt_angle(d),
              ur5_command_change_deg=float(np.degrees(np.max(np.abs(d.ctrl[c.uarm] - arm_hold)))),
              ur5_max_joint_span_deg=float(np.degrees(np.ptp(arm_positions, axis=0)).max()))


if __name__ == '__main__':
  import argparse
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('--pickup-shift-mm', nargs=2, type=float, metavar=('X', 'Y'),
                      default=(0., 0.), help='Translate the screwdriver and its rack before pickup.')
  args = parser.parse_args()
  print(json.dumps(replay(pickup_shift=np.asarray(args.pickup_shift_mm) / 1000.), indent=2))
