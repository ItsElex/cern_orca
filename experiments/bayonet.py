"""Rotary-table press-and-turn bayonet prototype for the ORCA workbench."""
import json
import math
from pathlib import Path

import mujoco
import numpy as np

from simulation import bench

PLAN = Path(__file__).resolve().parents[1] / 'trajectories' / 'plans' / 'bayonet_task.json'
XY = (.116, -.118)
BASE_Z = bench.T + bench.cell.ROTARY_H
CAP_Z = BASE_Z + .057
TRAVEL = .005
RADIUS = .018
G = mujoco.mjtGeom


def add(spec):
  """Build a spring-loaded, captive cap with physical lugs and a turn stop."""
  mount = spec.worldbody.add_body(name='bayonet_mount', pos=[*XY, BASE_Z])
  mount.add_geom(name='bayonet_base', type=G.mjGEOM_CYLINDER, size=[.056, .008, 0],
                 pos=[0, 0, .008], rgba=[.19, .25, .28, 1])
  mount.add_geom(type=G.mjGEOM_CYLINDER, size=[.026, .012, 0], pos=[0, 0, .028],
                 rgba=[.30, .35, .38, 1])
  mount.add_geom(name='bayonet_travel_stop', type=G.mjGEOM_CYLINDER,
                 size=[.019, .004, 0], pos=[0, 0, .044], rgba=[.30, .35, .38, 1],
                 priority=1, friction=[.03, .0001, .0001], solref=[.003, 1.])
  # At rest the lugs meet these keepers after a few degrees. Pressing
  # drops them below the keepers. They can lift again at the final stop.
  for side in (-1, 1):
    mount.add_geom(name=f'bayonet_keeper_{side}', type=G.mjGEOM_BOX,
                   pos=[side * .038, side * .008, .0455],
                   size=[.006, .004, .002], rgba=[.51, .57, .60, 1])
    mount.add_geom(name=f'bayonet_lock_catch_{side}', type=G.mjGEOM_BOX,
                   pos=[side * .0115, side * .037, .0455],
                   size=[.0025, .005, .002], rgba=[.51, .57, .60, 1])
  cap = mount.add_body(name='bayonet_cap', pos=[0, 0, CAP_Z - BASE_Z])
  press = cap.add_joint(name='bayonet_press', type=mujoco.mjtJoint.mjJNT_SLIDE, axis=[0, 0, 1],
                        limited=True, range=[-TRAVEL, 0], stiffness=220., springref=.001)
  press.damping[0], press.armature = .9, .002
  yaw = cap.add_joint(name='bayonet_turn', type=mujoco.mjtJoint.mjJNT_HINGE, axis=[0, 0, 1],
                      limited=True, range=[0, 90])
  yaw.damping[0], yaw.frictionloss, yaw.armature = .001, .002, 1e-5
  cap.add_geom(name='bayonet_grip', type=G.mjGEOM_CYLINDER, size=[.030, .004, 0],
               rgba=[.92, .40, .06, 1], mass=.045, friction=[.75, .004, .0001])
  for side in (-1, 1):
    cap.add_geom(name=f'bayonet_lug_{side}', type=G.mjGEOM_BOX,
                 size=[.0065, .003, .0017], pos=[side * .0345, 0, -.013],
                 rgba=[.92, .40, .06, 1], mass=.002)
  cap.add_geom(name='bayonet_press_pad', type=G.mjGEOM_CYLINDER,
               size=[.0078, .0045, 0], pos=[RADIUS, 0, .005],
               rgba=[.98, .73, .12, 1], mass=.002, friction=[1., .004, .0001])
  # Colour is fixed to the base. The moving pointer shows progress.
  for x, y, col in ((.046, 0., [.82, .07, .05, 1]), (0., .046, [.10, .68, .26, 1])):
    mount.add_geom(type=G.mjGEOM_CYLINDER, size=[.008, .001, 0], pos=[x, y, .017],
                   rgba=col, contype=0, conaffinity=0)
  cap.add_geom(type=G.mjGEOM_BOX, size=[.006, .002, .0006], pos=[.033, 0, .005],
               rgba=[.96, .96, .93, 1], contype=0, conaffinity=0, mass=0)


class Cell(bench.Cell):
  """Reuse the workshop robot and collision checks with the bayonet fixture."""
  def __init__(self):
    super().__init__()
    add(self.spec)
    self.model = self.spec.compile()
    self.kind.extend('world' for _ in range(self.model.ngeom - len(self.kind)))
    for name in ('bayonet_grip', 'bayonet_press_pad'):
      self.kind[self.model.geom(name).id] = 'bayonet'

  def check(self, name, m, d, out):
    if self.goal == 'bayonet' and name == 'locked':
      travel, angle = state(d)
      out.update(bayonet_turn_deg=angle, bayonet_cap_height_mm=travel)
      if angle < 88. or travel < -1.7:
        return f'cap did not lock ({angle:.1f} deg, {travel:.1f} mm)'
    return super().check(name, m, d, out)


def state(d):
  return (1000 * float(d.joint('bayonet_press').qpos[0]),
          math.degrees(float(d.joint('bayonet_turn').qpos[0])))


def closeup():
  return [*XY, CAP_Z + .015], .32, 250., -34.


def load_plan():
  return json.loads(PLAN.read_text(encoding='utf8'))


def replay(on_step=None):
  c = Cell()
  return c.run(load_plan(), on_step=on_step)


if __name__ == '__main__':
  result = replay()
  print(json.dumps(result, indent=2))
  raise SystemExit(0 if result['ok'] else 1)

