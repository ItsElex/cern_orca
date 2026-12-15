"""Everything on the base plate: what it looks like, how it behaves, and what counts as success."""
import math

import mujoco
import numpy as np

import config as cfg
import cell
from simulation import look

T = cell.preview.TABLE_Z
G = mujoco.mjtGeom
HINGE, SLIDE = mujoco.mjtJoint.mjJNT_HINGE, mujoco.mjtJoint.mjJNT_SLIDE
HID = dict(group=3)              # physics shapes are not drawn
PLATE = T + cfg.PLATE[2]
SEAT = cfg.BLOCK_TOP + .0016     # on top of the washer, above the table
OPEN = math.radians(cfg.OPEN_DEG)
BOLT0 = cfg.PROUD / cfg.PITCH * 2 * math.pi  # turns left before it is seated
STEEL = dict(friction=[.12, .005, .0001], priority=2, condim=3, solref=[.004, 1])


def yawed(deg):
  a = math.radians(deg) / 2
  return [math.cos(a), 0, 0, math.sin(a)]


def standing(yaw_deg):
  """Half A's orientation when the open cutters stand upright: it leans by half the opening."""
  q, a = np.zeros(4), -OPEN / 4
  mujoco.mju_mulQuat(q, np.array(yawed(yaw_deg)), np.array([math.cos(a), 0, math.sin(a), 0]))
  return q


def see(spec, body, name, material, **kw):
  if spec.mesh(name) is None:
    spec.add_mesh(name=name, file=str(cfg.MESH / f'{name}.obj'), inertia=mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL)
  body.add_geom(type=G.mjGEOM_MESH, meshname=name, material=material, contype=0, conaffinity=0, mass=0, group=2, **kw)


def hull(spec, body, mesh, **kw):
  if spec.mesh(mesh) is None:
    spec.add_mesh(name=mesh, file=str(cfg.MESH / f'{mesh}.obj'))
  body.add_geom(type=G.mjGEOM_MESH, meshname=mesh, **HID, **kw)


def ring(body, name, inside, thick, z0, z1, n=12, lean=0., start=0., **kw):
  """A round hole made of n plates; `lean` opens it into a funnel towards the top."""
  h = (z1 - z0) / 2 / math.cos(lean)
  for k in range(n):
    a = 2 * math.pi * k / n + start
    r = inside + math.tan(lean) * (z1 - z0) / 2 + thick / math.cos(lean)
    w = (inside + math.tan(lean) * (z1 - z0) + 2 * thick) * math.tan(math.pi / n)
    qz, qy = np.array([math.cos(a / 2), 0, 0, math.sin(a / 2)]), np.array([math.cos(lean / 2), 0, math.sin(lean / 2), 0])
    q = np.zeros(4)
    mujoco.mju_mulQuat(q, qz, qy)
    body.add_geom(name=f'{name}{k}', type=G.mjGEOM_BOX, pos=[r * math.cos(a), r * math.sin(a), (z0 + z1) / 2],
                  quat=q, size=[thick, w, h], **HID, **kw)


# ---- the cutters -------------------------------------------------------------
def add_cutter(spec, pos, quat):
  """Half A carries the free joint; half B turns about the pivot. Angle 0 is closed."""
  a = spec.worldbody.add_body(name='sw_cutter', pos=pos, quat=quat)
  a.add_freejoint(name='cutter_free')
  b = a.add_body(name='sw_cutter_b', quat=[0, 0, 0, 1])
  j = b.add_joint(name='cutter', type=HINGE, axis=[0, -1, 0], limited=True, range=[-.5, cfg.OPEN_DEG])
  k = (cfg.SPRING_CLOSED - cfg.SPRING_OPEN) / OPEN
  j.stiffness, j.springref = np.array([k, 0, 0]), math.degrees(OPEN + cfg.SPRING_OPEN / k)
  j.damping, j.armature, j.solref_limit = np.array([.01, 0, 0]), 2e-4, [.004, 1]
  grip = dict(friction=[cfg.CUTTER_FRICTION, .005, .0001], condim=4, priority=1)
  for n, body in (('a', a), ('b', b)):
    for i in range(4):
      hull(spec, body, f'col_grip{i}', name=f'grip_{n}{i}', mass=cfg.CUTTER_MASS * .06, **grip)
    body.add_geom(name=f'neck_{n}', type=G.mjGEOM_CAPSULE, fromto=[-.0035, 0, .006, -.0073, 0, .020],
                  size=[.0038, 0, 0], mass=cfg.CUTTER_MASS * .06, friction=[.15, .005, .0001], **HID)
    body.add_geom(name=f'disc_{n}', type=G.mjGEOM_CYLINDER, fromto=[0, -.0046, 0, 0, .0046, 0], size=[.0085, 0, 0],
                  mass=cfg.CUTTER_MASS * .12, friction=[.15, .005, .0001], **HID)
    hull(spec, body, 'col_jaw', name=f'jaw_{n}', mass=cfg.CUTTER_MASS * .08, **STEEL)
    see(spec, body, 'cutter_steel', 'dark_steel')
    see(spec, body, 'cutter_grip', 'red_grip')
    see(spec, body, 'cutter_spring', 'spring')
  see(spec, a, 'cutter_rivet', 'chrome')
  spec.add_exclude(bodyname1='sw_cutter', bodyname2='sw_cutter_b')


def add_v(body, name, z):
  """Two cheeks whose sloping tops lead the cutters' head into place; z = bottom."""
  low = dict(friction=[.12, .005, .0001], **HID)
  for s in (-1, 1):
    body.add_geom(name=f'{name}{s}', type=G.mjGEOM_BOX, pos=[s * .0153, 0, z + .011], size=[.0063, .010, .011], **low)
    a = math.atan2(.0081, .009)
    body.add_geom(name=f'{name}slope{s}', type=G.mjGEOM_BOX, quat=[math.cos(a / 2), 0, s * math.sin(a / 2), 0],
                  pos=[s * (.0090 + .00405 + .004 * math.cos(a)), 0, z + .0265 - .004 * math.sin(a)],
                  size=[.004, .010, math.hypot(.0081, .009) / 2], **low)


def add_pocket(body, name, z):
  """A tapering pocket keeps the jaws, and so the whole tool, upright."""
  a = math.atan2(.0029, .016)
  for s in (-1, 1):
    body.add_geom(name=f'{name}{s}', type=G.mjGEOM_BOX, quat=[math.cos(a / 2), 0, s * math.sin(a / 2), 0],
                  pos=[s * (.0052 + .00145 + .002), 0, z + .008], size=[.002, .010, .008],
                  friction=[.12, .005, .0001], **HID)


def add_sides(body, name, z, notch=0., inside=.0053, tall=.006):
  """Cheeks in front and behind with sloping tops; `notch` leaves room for a wire passing through."""
  low = dict(friction=[.12, .005, .0001], **HID)
  a, w = math.atan2(.008, .009), (.013 - notch) / 2
  for s in (-1, 1):
    for k in (-1, 1):
      x = k * (notch + w)
      body.add_geom(name=f'{name}{s}{k}', type=G.mjGEOM_BOX, pos=[x, s * (inside + .0025), z + tall], size=[w, .0025, tall], **low)
      body.add_geom(name=f'{name}slope{s}{k}', type=G.mjGEOM_BOX, quat=[math.cos(a / 2), -s * math.sin(a / 2), 0, 0],
                    pos=[x, s * (inside + .004 + .002 * math.cos(a)), z + 2 * tall + .0045 - .002 * math.sin(a)],
                    size=[w, .002, math.hypot(.008, .009) / 2], **low)


def add_cradle(spec, xy, yaw):
  b = spec.worldbody.add_body(name='cradle', pos=[*xy, PLATE], quat=yawed(yaw))
  z = cfg.RISER
  low = dict(friction=[.12, .005, .0001], **HID)
  b.add_geom(name='cradle_riser', type=G.mjGEOM_BOX, pos=[0, 0, (z + .008) / 2], size=[.032, .017, (z + .008) / 2], **low)
  add_v(b, 'cradle_v', z + .008)
  add_pocket(b, 'pocket', z + .008)
  add_sides(b, 'cradle_side', z + .008, inside=.0053, tall=.011)


def add_wire(spec, xy, yaw):
  """Two halves of a wire, held together until the blades press hard enough; then each springs back."""
  b = spec.worldbody.add_body(name='wire', pos=[*xy, PLATE], quat=yawed(yaw))
  z = cfg.RISER
  h = z + .008 + .0215 - cfg.WIRE_BELOW  # height of the wire above the plate
  b.add_geom(name='wire_riser', type=G.mjGEOM_BOX, pos=[0, 0, (z + .006) / 2], size=[.032, .017, (z + .006) / 2],
             friction=[.12, .005, .0001], **HID)  # its top stops the jaws 2 mm below where they cut
  add_v(b, 'wire_v', z + .008)
  add_sides(b, 'wire_side', z + .008, .004, cfg.WIRE_GUIDE_HALF_GAP)
  add_pocket(b, 'wire_pocket', z + .006)
  flex = b.add_body(name='wire_flex', pos=[0, 0, h])  # a stretched wire gives way sideways
  j = flex.add_joint(name='wire_flex', type=SLIDE, axis=[1, 0, 0])
  j.stiffness, j.damping, j.armature = np.array([1500., 0, 0]), np.array([25., 0, 0]), .4  # heavy: stiff contact
  flex.add_geom(name='wire_core', type=G.mjGEOM_SPHERE, size=[.0003, 0, 0], mass=.002, contype=0, conaffinity=0, **HID)
  for s in (-1, 1):
    tag = 'ab'[s > 0]
    jacket_rgba = [1., .78, .08, 1.] if s < 0 else [.12, .82, 1., 1.]
    spec.add_exclude(bodyname1='wire', bodyname2=f'wire_{tag}')
    see(spec, b, 'post_knob', 'brass', pos=[0, s * .038, z + .0225])
    b.add_geom(name=f'wire_post{s}', type=G.mjGEOM_BOX, pos=[0, s * .027, h - .015], size=[.008, .006, .030], **HID)
    c = flex.add_body(name=f'wire_{tag}')
    j = c.add_joint(name=f'wire_{tag}', type=SLIDE, axis=[0, s, 0], limited=True, range=[-.0001, .016])
    j.stiffness, j.springref, j.armature, j.damping = np.array([400., 0, 0]), .022, .4, np.array([8., 0, 0])
    c.add_geom(name=f'wire_{tag}', type=G.mjGEOM_CAPSULE, size=[cfg.WIRE_DIAMETER / 2, 0, 0], mass=.002,
               fromto=[0, -s * .001, 0, 0, s * .05, 0], material='copper', group=2, friction=[.02, .005, .0001], priority=3, condim=3,
               solref=[.002, 1], solimp=[.99, .999, .0001, .5, 2])
    # Visual stripped copper conductor in the central cut zone + high-visibility insulated cable jacket
    c.add_geom(name=f'wire_copper_vis_{tag}', type=G.mjGEOM_CAPSULE, size=[.00095, 0, 0],
               fromto=[0, 0, 0, 0, s * .0060, 0], material='copper', group=2, mass=0, contype=0, conaffinity=0)
    c.add_geom(name=f'wire_boot_vis_{tag}', type=G.mjGEOM_CAPSULE, size=[.0018, 0, 0],
               fromto=[0, s * .0055, 0, 0, s * .0080, 0], material='rubber', group=2, mass=0, contype=0, conaffinity=0)
    c.add_geom(name=f'wire_jacket_in_{tag}', type=G.mjGEOM_CAPSULE, size=[.0023, 0, 0],
               fromto=[0, s * .0075, 0, 0, s * .0340, 0], rgba=jacket_rgba, group=2, mass=0, contype=0, conaffinity=0)
    c.add_geom(name=f'wire_jacket_out_{tag}', type=G.mjGEOM_CAPSULE, size=[.0023, 0, 0],
               fromto=[0, s * .0420, 0, 0, s * .0660, 0], rgba=jacket_rgba, group=2, mass=0, contype=0, conaffinity=0)
    # Prominent tension witness flags beyond the fixture posts snap outward by 16 mm when cut.
    c.add_geom(name=f'wire_witness_{tag}', type=G.mjGEOM_BOX,
               pos=[0, s * .056, .0065], size=[.0014, .0080, .0080],
               rgba=jacket_rgba, group=2, mass=0, contype=0, conaffinity=0)
    e = spec.add_equality(name=f'wire_{tag}', type=mujoco.mjtEq.mjEQ_JOINT, objtype=mujoco.mjtObj.mjOBJ_JOINT,
                          name1=f'wire_{tag}')
    e.data[:5] = [0, 1, 0, 0, 0]
    e.solref, e.solimp = [.002, 1], [.999, .9999, .0001, .5, 2]
  spec.add_exclude(bodyname1='wire_a', bodyname2='wire_b')


def blade_force(m, d):
  """How hard each blade presses on the wire (N)."""
  f, out = np.zeros(6), [0., 0.]
  for i in range(d.ncon):
    c = d.contact[i]
    n = (m.geom(c.geom1).name, m.geom(c.geom2).name)
    if not any(x.startswith('wire_') and len(x) == 6 for x in n):
      continue
    for k, jaw in enumerate(('jaw_a', 'jaw_b')):
      if jaw in n:
        mujoco.mj_contactForce(m, d, i, f)
        out[k] += f[0]
  return out


RATCHET = 6.  # Nm/rad: the pawl's stiffness


def update(m, d):
  """The ratchet's pawl, and the wire, which parts for good once both blades press with its cutting force."""
  r = m.joint('ratchet')
  rel, v = d.qpos[r.qposadr[0]], d.qvel[r.dofadr[0]]
  d.userdata[1] = max(d.userdata[1], rel)  # turning the handle back moves the pawl on by a tooth
  d.qfrc_applied[r.dofadr[0]] = -RATCHET * (rel - d.userdata[1]) - .004 * v * (rel < d.userdata[1])
  a = m.opt.timestep / .02  # sustained force: the spike when the blades first touch does not count
  d.userdata[0] += a * (min(blade_force(m, d)) - d.userdata[0])
  if d.eq_active[m.equality('wire_a').id] and d.userdata[0] >= cfg.WIRE_FORCE:
    d.eq_active[[m.equality('wire_a').id, m.equality('wire_b').id]] = 0
  return not d.eq_active[m.equality('wire_a').id]


# ---- the screwdriver and the bolt ---------------------------------------------
def screwdriver_marks(spec):
  """Paint a stripe on the handle and a stationary index on the bolt fixture."""
  paint = dict(type=G.mjGEOM_CAPSULE, size=[.0014, 0, 0], contype=0,
               conaffinity=0, mass=0, group=2, rgba=[1., .94, .06, 1.])
  handle = spec.body('object')
  angle = np.radians(30.)
  profile = [(84, 10), (100, 13), (118, 15), (138, 15), (155, 14), (160, 12.2),
             (164, 8.6), (166, 4), (166, 0)]
  points = [[r * np.cos(angle) / 1000, r * np.sin(angle) / 1000, z / 1000] for z, r in profile]
  for i, (a, b) in enumerate(zip(points, points[1:])):
    handle.add_geom(name=f'handle_stripe_{i}', fromto=[*a, *b], **paint)
  z = cfg.BLOCK_TOP - cfg.PLATE[2] + .0016 + cfg.PROUD + .008 + .0012
  spec.body('bolt_block').add_geom(name='fixture_index', fromto=[-.0075, -.013, z + .012,
                                                                 -.0075, -.013, z + .024],
                                   **paint)


def dress_driver(spec, body):
  for g in body.geoms:
    g.group = 3
  for n, m in (('driver_bolster', 'red_hard'), ('driver_grip', 'black_grip'), ('driver_cap', 'red_hard'),
               ('driver_ratchet', 'dark_steel')):
    see(spec, body, n, m)
  # A ratcheting driver: the bit follows the handle forwards and lets it turn back freely.
  bit = body.add_body(name='object_bit')
  j = bit.add_joint(name='ratchet', type=HINGE, axis=[0, 0, -1])
  j.armature, j.damping = 1e-4, np.array([2e-4, 0, 0])
  for n in ('tip', 'blade'):
    hull(spec, bit, f'driver_bit/{n}', name=f'bit_{n}', mass=.012, **STEEL)
  see(spec, bit, 'driver_blade', 'chrome')
  see(spec, bit, 'driver_tip', 'black_oxide')
  body.add_geom(type=G.mjGEOM_BOX, pos=[.0117, 0, .1600], size=[.0016, .0008, .0012], contype=0, conaffinity=0, mass=0,
                group=2, rgba=[.95, .95, .92, 1])


def add_rack(spec, xy):
  b = spec.worldbody.add_body(name='rack', pos=[*xy, PLATE])
  ring(b, 'rack_cone', .0045, .0015, .0725 - cfg.PLATE[2], cfg.FIXTURE_HEIGHT - cfg.PLATE[2], lean=math.atan2(.0041, .020),
       friction=[.15, .005, .0001])  # the collar rests on its rim


def add_bolt(spec, xy):
  w = spec.worldbody
  b = w.add_body(name='bolt_block', pos=[*xy, PLATE])
  h = cfg.BLOCK_TOP - cfg.PLATE[2]
  h_ped = cfg.BLOCK_TOP
  b.add_geom(name='bolt_block', type=G.mjGEOM_CYLINDER, pos=[0, 0, h_ped / 2 - cfg.PLATE[2]],
             size=[.015, h_ped / 2, 0], **HID)
  see(spec, b, 'washer', 'zinc', pos=[0, 0, h])
  see(spec, b, 'bolt_funnel_slim', 'orange_anodised', pos=[0, 0, h])
  z = h + .0016 + cfg.PROUD + .008 + .0012  # the guide hangs just above the bolt's head
  for k in range(3):
    a = 2 * math.pi * k / 3 + .5
    x, y = .0142 * math.cos(a), .0142 * math.sin(a)
    b.add_geom(name=f'leg{k}', type=G.mjGEOM_CAPSULE, fromto=[x, y, h, x, y, z + .016], size=[.0022, 0, 0], **HID)
  low = dict(friction=[.12, .005, .0001], solref=[.004, 1])
  ring(b, 'guide_bore', .0040, .0025, z, z + .006, **low)
  ring(b, 'guide_cone', .0040, .0015, z + .006, z + .0248, lean=math.atan2(.0092, .0188), **low)

  s = w.add_body(name='sw_bolt', pos=[*xy, T + SEAT + cfg.PROUD])
  j = s.add_joint(name='bolt_z', type=SLIDE, axis=[0, 0, 1])
  j.armature = .01
  j = s.add_joint(name='sw_screw', type=HINGE, axis=[0, 0, -1], limited=True, range=[-3, math.degrees(BOLT0)])
  j.frictionloss, j.armature, j.damping = cfg.SCREW_TORQUE, 1e-3, np.array([5e-4, 0, 0])  # inertia keeps the thread stiff
  e = spec.add_equality(name='thread', type=mujoco.mjtEq.mjEQ_JOINT, objtype=mujoco.mjtObj.mjOBJ_JOINT, name1='bolt_z', name2='sw_screw')
  e.data[:5] = [0, -cfg.PITCH / (2 * math.pi), 0, 0, 0]
  e.solref, e.solimp = [.002, 1], [.999, .9999, .0001, .5, 2]
  ring(s, 'socket', .00305, .0016, .004, .0080, n=6, start=math.pi / 6, mass=.002, **STEEL)
  s.add_geom(name='socket_floor', type=G.mjGEOM_CYLINDER, pos=[0, 0, .002], size=[.0064, .002, 0], mass=.005, **HID, **STEEL)
  see(spec, s, 'bolt_head', 'black_oxide')
  see(spec, s, 'bolt_thread', 'black_oxide')
  paint = dict(type=G.mjGEOM_BOX, contype=0, conaffinity=0, mass=0, group=2, rgba=[.95, .95, .92, 1])
  s.add_geom(pos=[.0050, 0, .00795], size=[.0012, .0005, .0001], **paint)  # a witness mark shows the turning
  s.add_geom(pos=[.00640, 0, .0048], size=[.00012, .0005, .0028], **paint)
  spec.add_exclude(bodyname1='sw_bolt', bodyname2='bolt_block')


def add(spec):
  look.materials(spec)
  spec.option.timestep, spec.nuserdata = .001, 2
  for x in spec.body('fixture').geoms:  # the bore, up to where the funnel starts
    x.group, x.friction, x.solref = 3, [.15, .005, .0001], [.004, 1]
    top = .0725 - .0005
    x.pos[2], x.size[2] = top / 2, top / 2
  # Two printed task mini-plates (meshes from export_3d_print.py): each locks tool-to-objective spacing.
  w = spec.worldbody
  screw_xy = [(cfg.RACK_XY[i] + cfg.BOLT_XY[i]) / 2 for i in (0, 1)]
  cut_xy = [(cfg.WIRE_XY[i] + cfg.CRADLE_XY[i]) / 2 for i in (0, 1)]
  see(spec, w, 'screw_task_plate', 'orange_anodised', pos=[*screw_xy, T])
  see(spec, w, 'cut_task_plate', 'anodised', pos=[*cut_xy, T])
  dress_driver(spec, spec.body('object'))
  add_rack(spec, cfg.RACK_XY)
  add_bolt(spec, cfg.BOLT_XY)
  screwdriver_marks(spec)
  add_wire(spec, cfg.WIRE_XY, cfg.WIRE_YAW_DEG)
  add_cradle(spec, cfg.CRADLE_XY, cfg.CRADLE_YAW_DEG)
  add_cutter(spec, [*cfg.CRADLE_XY, T + cfg.PIVOT_Z], standing(cfg.CRADLE_YAW_DEG))


class _Saved:
  """Stands in for the scene description when a worker loads the compiled model."""

  def __init__(self, path):
    self.path = str(path)

  def compile(self):
    return mujoco.MjModel.from_binary_path(self.path)


def save_light(path):
  """The same physics without anything that is only drawn: workers need a fraction of the memory."""
  s = cell.build()
  mass, used = s.compile().body_mass.copy(), set()
  for x in list(s.geoms):
    if x.type == G.mjGEOM_MESH and not x.contype and not x.conaffinity:
      s.delete(x)
    else:
      used.add(x.meshname)
  for x in list(s.meshes):
    if x.name not in used:
      s.delete(x)
  m = s.compile()
  bad = [(m.body(i).name, float(mass[i]), float(m.body_mass[i])) for i in range(m.nbody) if abs(mass[i] - m.body_mass[i]) > 1e-9 and m.body_weldid[i]]
  assert not bad, bad
  mujoco.mj_saveModel(m, str(path), None)


MOVES = dict(shift=('fixture', 'rack', 'object'), bolt=('bolt_block', 'sw_bolt'), wire=('wire',),
             cradle=('cradle', 'sw_cutter'))


class Cell(cell.Cell):
  def __init__(self, saved=None):
    build = cell.build
    if saved:
      cell.build = lambda: _Saved(saved)
    try:
      super().__init__()
    finally:
      cell.build = build
    m = self.model
    for i in range(m.ngeom):  # the ratchet's bit is part of the screwdriver
      if m.body(m.geom_bodyid[i]).name == 'object_bit':
        self.kind[i] = 'object'
    self.obj = [i for i in range(m.ngeom) if m.body(m.geom_bodyid[i]).name == 'object']
    self.grips = [i for i in range(m.ngeom) if m.geom(i).name.startswith('grip_')]
    self.goal = ''

  def perturbed(self, e):
    """A copy of the model with the errors a hard-coded run cannot see."""
    m = cell.copy.copy(self.model)
    m.geom_friction[self.obj, 0] = e['friction']
    m.geom_friction[self.grips, 0] = e['friction'] * cfg.CUTTER_FRICTION / cfg.FRICTION
    for n in ('object', 'sw_cutter', 'sw_cutter_b'):
      m.body_mass[m.body(n).id] *= e['mass']
      m.body_inertia[m.body(n).id] *= e['mass']
    for u in self.uhand.values():
      m.actuator_forcerange[u] *= e['strength']
    for k, bodies in MOVES.items():
      for n in bodies:
        m.body_pos[m.body(n).id][:2] += e.get(k, (0, 0))
    for n, k in (('object_free', 'shift'), ('cutter_free', 'cradle')):
      m.qpos0[m.joint(n).qposadr[0]:][:2] += e.get(k, (0, 0))
    a = e.get('bolt_turn', 0.)
    m.body_quat[m.body('sw_bolt').id] = yawed(math.degrees(a))
    return m

  def errors(self, i, seed):
    r = np.random.default_rng([seed, i])
    return dict(hand={j: r.normal(0, math.radians(2)) for j in self.joints},
                arm=r.normal(0, math.radians(.1), 6).tolist(), strength=(1, .75, .5)[i % 3],
                friction=cfg.FRICTION * (1, .8, .6)[i // 3 % 3], mass=float(r.uniform(.8, 1.2)),
                bolt_turn=float(r.uniform(-math.pi / 6, math.pi / 6)),  # nobody places a bolt at a known angle
                **{k: r.normal(0, .002, 2).tolist() for k in MOVES})

  def bad_contact(self, d, allow_object=.0):
    m = self.model
    for c in d.contact:
      k = {self.kind[c.geom1], self.kind[c.geom2]}
      if c.dist >= .0005:
        continue
      names = lambda: '%s/%s hits %s/%s' % (m.body(m.geom_bodyid[c.geom1]).name, m.geom(c.geom1).name,
                                            m.body(m.geom_bodyid[c.geom2]).name, m.geom(c.geom2).name)
      if 'arm' in k and len(k) > 1 or k == {'arm'} or k == {'world', 'hand'}:
        return names()
      if 'hand' in k and 'switch' in k:
        tool = {m.body(m.geom_bodyid[g]).name for g in (c.geom1, c.geom2)} & {'sw_cutter', 'sw_cutter_b'}
        if not tool or self.goal != 'cut':
          return names()
      if k == {'hand', 'object'} and (self.goal != 'screw' or -c.dist > allow_object):
        return names() if self.goal != 'screw' else 'hand hits screwdriver early'
      if k == {'object', 'switch'} and self.goal == 'cut':
        return names()
    return None

  def rack_offset(self, model, data, endpoint, align_driver=False):
    """Small return correction estimated from the screwdriver pose in the hand."""
    mount_pos, _ = self.mount_pose(data)
    mount_rotation = data.xmat[self.mount].reshape(3, 3)
    tip_in_mount = mount_rotation.T @ (data.body('object').xpos - mount_pos)
    scratch = mujoco.MjData(model)
    scratch.qpos[:] = data.qpos
    scratch.qpos[self.qarm] = endpoint
    mujoco.mj_kinematics(model, scratch)
    pos, quat = self.mount_pose(scratch)
    rotation = scratch.xmat[self.mount].reshape(3, 3)
    tip_offset = rotation @ tip_in_mount
    tilt = 0.
    if align_driver:
      # Bring the shaft back to vertical after the handle shifts in the fingers.
      driver_up = data.body('object').xmat.reshape(3, 3)[:, 2]
      predicted_up = rotation @ (mount_rotation.T @ driver_up)
      cross = np.cross(predicted_up, [0., 0., 1.])
      sine = np.linalg.norm(cross)
      tilt = math.atan2(sine, predicted_up[2])
      if .015 < tilt < .3:
        rotate = np.empty(4)
        mujoco.mju_axisAngle2Quat(rotate, cross / sine, tilt)
        mujoco.mju_mulQuat(quat, rotate, quat.copy())
        mujoco.mju_rotVecQuat(tip_offset, tip_offset.copy(), rotate)
    predicted_tip = pos + tip_offset
    index = model.joint('object_free').qposadr[0]
    target_tip = model.qpos0[index:index + 3] + [0, 0, .002]
    error = target_tip - predicted_tip
    distance = np.linalg.norm(error)
    if distance >= .055 or (distance <= .003 and not .015 < tilt < .3):
      return np.zeros(6)
    fitted = self.ik(scratch, pos + error, quat, endpoint)
    if fitted is None or np.max(np.abs(fitted - endpoint)) > .25:
      return np.zeros(6)
    return fitted - endpoint

  def task_commands(self, plan, model, data):
    """Apply a bounded correction during rack entry and take it out during retreat."""
    correction = np.zeros(6)
    for phase, count, commands in cell.commands(plan, model.opt.timestep):
      if plan['goal'] != 'screw':
        yield phase, count, commands
        continue
      if phase == 'place':
        correction = self.rack_offset(model, data, np.array(plan['arm']['place'][-1]), plan.get('finger_drive', False))
      if phase in ('place', 'loosen', 'open', 'clear', 'retreat'):
        def corrected(phase=phase, count=count, commands=commands, correction=correction):
          for i, (arm, hand) in enumerate(commands, 1):
            progress = cell.smooth(i / count)
            weight = progress if phase == 'place' else 1 - progress if phase == 'retreat' else 1
            yield arm + weight * correction, hand
        yield phase, count, corrected()
      else:
        yield phase, count, commands

  def run(self, plan, error=None, seed_hand=None, on_step=None, start=None):
    """Run one task. `start` = (model, data) carries on from an earlier task."""
    me = cell.copy.copy(self)
    me.goal, e = plan['goal'], error or {}
    if start:
      m, d = start
    else:
      m = self.perturbed(e) if e else self.model
      d = mujoco.MjData(m)
    me.model = m
    off, arm = e.get('hand', {}), np.array(e.get('arm', np.zeros(6)))
    shifted = lambda h: {j: v + off.get(j, 0) for j, v in h.items()}
    if not start:
      q, h = np.array(plan['arm'][plan['phases'][0][1]][0]) + arm, shifted(plan['hand'][plan['phases'][0][2]])
      me.pose(d, q, h)
      me.command(d, q, h)
      mujoco.mj_forward(m, d)
    out = dict(ok=False, why='', phase='', peak_speed=0., peak_arm_torque=0., blade_n=0.,
               blade_pair_n=(0., 0.), cut_force_n=None, turn_deg=0., tilt_deg=0.)
    for name, n, cmds in me.task_commands(plan, m, d):
      for i, (q, hand) in enumerate(cmds):
        me.command(d, q + arm, shifted(hand))
        mujoco.mj_step(m, d)
        was_whole = me.goal == 'cut' and bool(d.eq_active[m.equality('wire_a').id])
        cut = update(m, d)
        if was_whole and float(d.userdata[0]) > out['blade_n']:
          out['blade_n'] = float(d.userdata[0])
          out['blade_pair_n'] = tuple(blade_force(m, d))
        if was_whole and cut:
          out['cut_force_n'] = float(d.userdata[0])
        if on_step:
          on_step(m, d, name)
        if i % 10 == 0:
          out['peak_speed'] = max(out['peak_speed'], float(np.abs(d.qvel[self.varm]).max()))
          out['peak_arm_torque'] = max(out['peak_arm_torque'],
                                       float(np.max(np.abs(d.actuator_force[self.uarm]) / cell.TORQUE)))
        bad = me.step_failure(d, name, check_contacts=i % 10 == 0)
        if bad:
          return {**out, 'why': bad, 'phase': name}
      why = me.check(name, m, d, out)
      if why:
        return {**out, 'why': why, 'phase': name}
    return {**out, 'ok': True}

  def step_failure(self, d, phase, *, check_contacts):
    if not np.isfinite(d.qpos).all() or d.warning[mujoco.mjtWarning.mjWARN_BADQACC].number:
      return 'unstable'
    if check_contacts and phase != 'settle':
      return self.bad_contact(d, .01)
    return None

  def stands(self, m, d, body, joint):
    """Is this tool upright and back in (or still in) its holder?"""
    a = m.joint(joint).qposadr[0]
    q = np.zeros(3)
    mujoco.mju_subQuat(q, d.qpos[a + 3:a + 7], m.qpos0[a + 3:a + 7])
    lean = math.degrees(np.linalg.norm(q if body == 'sw_cutter' else [q[0], q[1], 0]))
    away = d.qpos[a:a + 3] - m.qpos0[a:a + 3]
    return lean < 12 and np.linalg.norm(away[:2]) < .012 and abs(away[2]) < .012

  def check(self, name, m, d, out):
    body, joint = ('sw_cutter', 'cutter_free') if self.goal == 'cut' else ('object', 'object_free')
    a = m.joint(joint).qposadr[0]
    if name == 'lift' and d.qpos[a + 2] - m.qpos0[a + 2] < .03:
      return 'not lifted'
    if name == 'raise' and self.goal == 'cut' and d.qpos[a + 2] - m.qpos0[a + 2] < .03:
      return 'cutters stayed at the wire fixture'
    if name in ('lift', 'carry'):
      up = np.zeros(3)  # how far the tool's own upright has tipped over
      z = np.zeros(3)
      mujoco.mju_negQuat(q := np.zeros(4), m.qpos0[a + 3:a + 7])
      mujoco.mju_rotVecQuat(z, np.array([0., 0, 1]), q)
      mujoco.mju_rotVecQuat(up, z, d.qpos[a + 3:a + 7])
      out['tilt_deg'] = math.degrees(math.acos(min(1., float(up[2]))))
      if out['tilt_deg'] > 25:
        return 'tool swings in the hand'
    if name == 'cut' and d.eq_active[m.equality('wire_a').id]:
      return 'wire not cut'
    out['turn_deg'] = math.degrees(float(d.joint('sw_screw').qpos[0]))
    if name == 'driven' and out['turn_deg'] < cfg.SCREW_GOAL_DEG:
      return 'bolt not turned enough'
    if name == 'place' and self.goal == 'screw':
      error = d.qpos[a:a + 3] - m.qpos0[a:a + 3]
      lateral = float(np.linalg.norm(error[:2]))
      if lateral > cfg.RACK_RETURN_XY_TOL or abs(error[2]) > cfg.RACK_RETURN_Z_TOL:
        return (
            f'driver outside rack before release '
            f'({1000*lateral:.1f} mm sideways, {1000*error[2]:+.1f} mm high)'
        )
    if name == 'stop':
      if any('hand' in (self.kind[c.geom1], self.kind[c.geom2]) and
             {'object', 'switch'} & {self.kind[c.geom1], self.kind[c.geom2]} for c in d.contact):
        return 'still holding'
      if not self.stands(m, d, 'sw_cutter', 'cutter_free'):
        return 'cutters not in their cradle'
      if not self.stands(m, d, 'object', 'object_free'):
        return 'screwdriver not in its rack'
    return ''
