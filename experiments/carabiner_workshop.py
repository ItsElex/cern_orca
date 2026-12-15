"""Provisional straight-gate carabiner station and passive MuJoCo checks."""
import json
import math

import mujoco
import numpy as np

from simulation import bench

G = mujoco.mjtGeom
X, Y = bench.cell.ROTARY_XY + np.array([.100, .045])
DISK = bench.T + bench.cell.ROTARY_H
RAIL_HEIGHT = .176
BAR = np.array([X, Y, DISK + RAIL_HEIGHT])
BAR_RADIUS = .004
RAIL_HALF_LENGTH = .095
FRAME_RADIUS = .004
GATE_RADIUS = .0041
OPEN = math.radians(32)
HINGE = np.array([.0205, 0., -.025])
NOSE = np.array([.0245, 0., .026])
THREAD_PATH = np.array([[.045, 0., .012], [.015, 0., .019], [.005, 0., .029]])
FRAME = np.array([
    HINGE, [.012, 0., -.039], [.001, 0., -.043], [-.013, 0., -.039],
    [-.0245, 0., -.025], [-.0245, 0., .021], [-.017, 0., .036],
    [.001, 0., .043], [.016, 0., .038], NOSE,
])


def add(spec):
  fixture = spec.worldbody.add_body(name='carabiner_rail_mount', pos=BAR)
  # High-quality machined rail stand visuals (group=2) + clean physics colliders (group=3)
  bench.see(spec, fixture, 'carabiner_stand_base', 'anodised')
  bench.see(spec, fixture, 'carabiner_rail_bar', 'chrome')
  for sx in (-.025, .025):
    for sy in (-(RAIL_HALF_LENGTH + .002), RAIL_HALF_LENGTH + .002):
      bench.see(spec, fixture, 'm5_head', 'black_oxide', pos=[sx, sy, .007 - RAIL_HEIGHT])
  fixture.add_geom(name='carabiner_rail_base', type=G.mjGEOM_BOX,
                   pos=[0, 0, .006 - RAIL_HEIGHT], size=[.036, RAIL_HALF_LENGTH + .012, .006], **bench.HID)
  for side in (-1, 1):
    y = side * RAIL_HALF_LENGTH
    half_post = (RAIL_HEIGHT - .011) / 2
    bench.see(spec, fixture, 'carabiner_stand_post', 'anodised', pos=[0, y, 0])
    bench.see(spec, fixture, 'carabiner_rail_collar', 'brass', pos=[0, side * (RAIL_HALF_LENGTH - .012), 0])
    fixture.add_geom(name=f'rail_post_{side}', type=G.mjGEOM_BOX,
                     pos=[0, y, .001 - half_post], size=[.010, .007, half_post], **bench.HID)
    fixture.add_geom(name=f'rail_stop_{side}', type=G.mjGEOM_CYLINDER,
                     fromto=[0, side * (RAIL_HALF_LENGTH - .016), 0, 0, y, 0],
                     size=[.010, 0, 0], **bench.HID)
  fixture.add_geom(name='carabiner_rail', type=G.mjGEOM_CYLINDER,
                   fromto=[0, -RAIL_HALF_LENGTH, 0, 0, RAIL_HALF_LENGTH, 0], size=[BAR_RADIUS, 0, 0],
                   friction=[.35, .005, .0001], **bench.HID)

  frame = spec.worldbody.add_body(name='carabiner', pos=BAR - [0, 0, .033])
  frame.add_freejoint(name='carabiner_free')
  bench.see(spec, frame, 'carabiner_frame', 'orange_anodised')
  bench.see(spec, frame, 'carabiner_pin', 'dark_steel', pos=HINGE)
  for i, (start, end) in enumerate(zip(FRAME, FRAME[1:])):
    frame.add_geom(name=f'carabiner_spine_{i}', type=G.mjGEOM_CAPSULE,
                   fromto=[*start, *end], size=[FRAME_RADIUS, 0, 0],
                   mass=.031 / (len(FRAME) - 1), condim=4, priority=1,
                   friction=[.75, .005, .0001], **bench.HID)
  gate = frame.add_body(name='carabiner_gate', pos=HINGE)
  limit = math.degrees(OPEN) if spec.compiler.degree else OPEN
  hinge = gate.add_joint(name='carabiner_gate_hinge', type=mujoco.mjtJoint.mjJNT_HINGE,
                         axis=[0, -1, 0], limited=True, range=[0, limit],
                         stiffness=.11, damping=.008, armature=2e-5)
  hinge.solref_limit = [.003, 1.]
  bench.see(spec, gate, 'carabiner_gate', 'chrome')
  gate.add_geom(name='carabiner_gate_bar', type=G.mjGEOM_CAPSULE,
                fromto=[0., 0., 0., *(NOSE - HINGE)], size=[GATE_RADIUS, 0, 0],
                mass=.006, condim=4, priority=1, friction=[.54, .005, .0001], **bench.HID)
  gate.add_site(name='carabiner_gate_press', pos=.66 * (NOSE - HINGE), size=[.002])


class Cell(bench.Cell):
  def __init__(self):
    super().__init__()
    add(self.spec)
    self.model = self.spec.compile()
    clip_names = {'carabiner', 'carabiner_gate'}
    self.kind.extend('carabiner' if self.model.body(body).name in clip_names else 'world'
                     for body in self.model.geom_bodyid[len(self.kind):])


def build():
  return Cell().spec


def check(model):
  """Check threading clearance, spring return, and passive retention on the rail."""
  data = mujoco.MjData(model)
  free = model.joint('carabiner_free').qposadr[0]
  gate = model.joint('carabiner_gate_hinge')
  rail = model.geom('carabiner_rail').id
  clip_bodies = {model.body(n).id for n in ('carabiner', 'carabiner_gate')}

  def rail_interference(open_angle):
    distances = []
    for start, end in zip(THREAD_PATH, THREAD_PATH[1:]):
      for relative_bar in np.linspace(start, end, 81):
        data.qpos[free:free + 3] = BAR - relative_bar
        data.qpos[gate.qposadr[0]] = open_angle
        mujoco.mj_forward(model, data)
        for c in data.contact:
          if rail in (c.geom1, c.geom2) and any(model.geom_bodyid[g] in clip_bodies
                                                for g in (c.geom1, c.geom2)):
            distances.append(c.dist)
    return max(0., -min(distances, default=0.))

  open_overlap = rail_interference(OPEN)
  closed_overlap = rail_interference(0.)
  assert open_overlap < .0002, open_overlap
  assert closed_overlap > .003, closed_overlap

  mujoco.mj_resetData(model, data)
  data.qpos[free:free + 3] = BAR - THREAD_PATH[-1]
  data.qpos[gate.qposadr[0]] = OPEN
  mujoco.mj_forward(model, data)
  for seconds in (1., 2., 3.):
    mujoco.mj_step(model, data, round(seconds / model.opt.timestep))
    contacts = any(rail in (c.geom1, c.geom2) and any(model.geom_bodyid[g] in clip_bodies
                                                    for g in (c.geom1, c.geom2))
                   for c in data.contact)
    assert contacts, 'Carabiner left the rail during the passive hang'
    assert abs(data.qpos[gate.qposadr[0]]) < math.radians(1)
    assert data.body('carabiner').xpos[2] > DISK + .048
  # Free-space distance from the open gate tip to the nose, minus both radii.
  gate_length = float(np.linalg.norm(NOSE - HINGE))
  gap = 2 * gate_length * math.sin(OPEN / 2) - GATE_RADIUS - FRAME_RADIUS
  return dict(gate_clearance_mm=round(1000 * gap, 2), open_overlap_mm=round(1000 * open_overlap, 3),
              closed_overlap_mm=round(1000 * closed_overlap, 3),
              final_gate_deg=round(math.degrees(data.qpos[gate.qposadr[0]]), 3),
              retained_on_rail=contacts)


if __name__ == '__main__':
  print(json.dumps(check(build().compile()), indent=2))

