"""Find hand poses that lift a tool out of its holder AND do its job, with errors. No arm: the hand moves
on an ideal lift-and-turn stage. python -m simulation.grip_search cut|screw   Writes grips_<tool>.json."""
import copy
import json
import math
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import mujoco
import numpy as np

import config as cfg
from simulation import bench
import cell
import grasp as g
import real

P = 'orca_right_'
FINGERS = g.KINDS['power']
T = bench.T
LEAN = bench.OPEN / 2
TOOL = dict(cut=('sw_cutter', 'cutter_free'), screw=('object', 'object_free'))
GRIP_UP = .066                      # the cutters are held this far above their pivot
A_X, A_Z = -(.0098 * math.cos(LEAN) + GRIP_UP * math.sin(LEAN)), GRIP_UP
PRESS, PUSH, STROKE = .0015, .004, 65.
SEAT = .006                         # pushed this far past the nominal height at the wire


def build(tool, at):
  """The bench without the arm; `at` is where the hand's stage stands (above the tool)."""
  s = mujoco.MjSpec()
  o = s.option
  o.cone, o.impratio, o.noslip_iterations = mujoco.mjtCone.mjCONE_ELLIPTIC, 10, 10
  o.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
  f, a, b = s.worldbody.add_body(name='fixture', pos=[*cfg.FIXTURE_XY, T]), cfg.SHAFT_RADIUS + cfg.HOLE_CLEARANCE, cfg.FIXTURE_HALF
  z = cfg.FIXTURE_HEIGHT / 2
  for x, y, sx, sy in (((a + b) / 2, 0, (b - a) / 2, b), (-(a + b) / 2, 0, (b - a) / 2, b),
                       (0, (a + b) / 2, a, (b - a) / 2), (0, -(a + b) / 2, a, (b - a) / 2)):
    f.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, pos=[x, y, z], size=[sx, sy, z])
  obj = s.worldbody.add_body(name='object', pos=[*cfg.FIXTURE_XY, cell.TOP - cfg.HANDLE_BOTTOM])
  obj.add_freejoint(name='object_free')
  g.add_object(s, obj, f'mesh:{cfg.OBJECT}')
  for q in obj.geoms:
    q.density, q.condim, q.priority, q.contype, q.conaffinity = 1000, 4, 1, 1, 1
    q.friction = [cfg.FRICTION, .005, .0001]
  bench.see = lambda *a, **k: None  # looks are not needed here
  bench.add(s)
  w = s.worldbody
  base = w.add_body(name='stage', pos=at)
  for n, kind, ax, arm, kp, kv in (('sx', bench.SLIDE, [1, 0, 0], 20., 8e4, 3e3), ('sy', bench.SLIDE, [0, 1, 0], 20., 8e4, 3e3),
                                 ('up', bench.SLIDE, [0, 0, 1], 20., 8e4, 3e3), ('yaw', bench.HINGE, [0, 0, -1], 1., 4e3, 130)):
    j = base.add_joint(name=n, type=kind, axis=ax)
    j.armature = arm
    s.add_actuator(name=n, target=n, trntype=mujoco.mjtTrn.mjTRN_JOINT).set_to_position(kp=kp, kv=kv)
  base.add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[.005, 0, 0], contype=0, conaffinity=0, mass=.1)
  h = mujoco.MjSpec.from_file(str(cell.preview.ORCA))
  for mesh in h.meshes:
    mesh.file = str(cell.preview.ORCA.parent / mesh.file)
  h.delete(h.geom('floor'))
  for light in list(h.lights):
    h.delete(light)
  used = set()
  for x in list(h.geoms):  # drop what is only drawn: the searches run many copies
    if x.type == mujoco.mjtGeom.mjGEOM_MESH and not x.contype and not x.conaffinity:
      h.delete(x)
    else:
      used.add(x.meshname)
  for x in list(h.meshes):
    if x.name not in used:
      h.delete(x)
  r = h.body('right_mount')
  r.pos, r.alt.type, r.quat = [0, 0, 0], mujoco.mjtOrientation.mjORIENTATION_QUAT, [1, 0, 0, 0]
  s.attach(h, frame=base.add_frame(), prefix='orca_')
  for b in s.bodies:
    if b.name.startswith('orca_') or b.name == 'stage':
      b.gravcomp = 1
  s.option.timestep = .002 if tool == 'cut' else .001  # the hex socket needs the finer step
  k = cfg.MASS / s.compile().body('object').mass[0]
  for q in obj.geoms:
    q.density = 1000 * k
  return s.compile()


class Hand:
  def __init__(self, tool):
    self.tool = tool
    self.s = g.Scene(str(cell.preview.ORCA), 'box:.01,.01,.01')
    xy = cfg.CRADLE_XY if tool == 'cut' else cfg.RACK_XY
    self.at = np.array([*xy, T + (cfg.PIVOT_Z if tool == 'cut' else cfg.PLATE[2] + .001)])
    self.m = m = build(tool, self.at)
    self.q = {j: m.joint(P + j).qposadr[0] for j in self.s.joints}
    self.u = {j: m.actuator(P + j + '_actuator').id for j in self.s.joints}
    body = [m.body(m.geom_bodyid[i]).name for i in range(m.ngeom)]
    self.hand = np.array([n.startswith('orca_') for n in body])
    self.tip = np.array([n.endswith('_dp') for n in body])
    mine = ('sw_cutter', 'sw_cutter_b') if tool == 'cut' else ('object', 'object_bit')
    self.mine = np.array([n in mine for n in body])
    self.grips = [i for i in range(m.ngeom) if m.geom(i).name.startswith('grip_') or body[i] == 'object']
    self.up, self.yaw = m.actuator('up').id, m.actuator('yaw').id
    self.sx, self.sy = m.actuator('sx').id, m.actuator('sy').id
    self.to = np.subtract(cfg.WIRE_XY, cfg.CRADLE_XY) if tool == 'cut' else np.subtract(cfg.BOLT_XY, cfg.RACK_XY)
    self.upq, self.b = m.joint('up').qposadr[0], m.body('stage').id

  def touch(self, d):
    deep, tips, other = -1., True, False
    for c in d.contact:
      if self.hand[c.geom1] == self.hand[c.geom2] or c.dist > .0005:
        continue
      h, o = (c.geom1, c.geom2) if self.hand[c.geom1] else (c.geom2, c.geom1)
      if self.mine[o]:
        deep, tips = max(deep, -c.dist), tips and self.tip[h]
      else:
        other = True
    return deep, tips, other

  def tool_in_mount(self, t):
    """Pose of the tool (upright) in the hand mount's frame."""
    s = self.s
    if self.tool == 'cut':
      z = s.across * t['side'] * math.cos(t['tilt']) + s.along * math.sin(t['tilt'])
      x = s.normal * math.cos(t['roll']) + s.along * math.sin(t['roll'])  # the halves open along the palm's normal
      x = x - z * (z @ x)
      x /= np.linalg.norm(x)
      R = np.stack([x, np.cross(z, x), z], axis=1)
      at = s.palm + s.across * t['dx'] + s.along * t['dy'] + s.normal * t['dz']
      pos = at - R @ [A_X, 0, A_Z]
    else:
      z = np.array(t['up']) / np.linalg.norm(t['up'])
      x = np.cross([.3, .5, .8], z)
      x /= np.linalg.norm(x)
      R, pos = np.stack([x, np.cross(z, x), z], axis=1), np.array(t['at'])
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, R.ravel())
    return s.to_hand(pos, q)

  def into(self, t):
    """Which way the hand moves to reach the tool, in the mount's frame."""
    v = self.s.normal if self.tool == 'cut' else -np.array(t['up']) / np.linalg.norm(t['up'])
    return np.array(self.s.to_hand(self.s.base[0] + v, [1, 0, 0, 0])[0])

  def place(self, m, t, at=None, yaw=None):
    p, q = self.tool_in_mount(t)
    ip, iq, a, b = np.zeros(3), np.zeros(4), np.zeros(3), np.zeros(4)
    mujoco.mju_negPose(ip, iq, np.array(p), np.array(q))
    y = np.array(bench.yawed(cfg.CRADLE_YAW_DEG if yaw is None else yaw))
    mujoco.mju_mulPose(a, b, np.zeros(3), y, ip, iq)
    k = m.body(P + 'mount').id
    m.body_pos[k], m.body_quat[k] = a, b
    m.body_pos[self.b] = self.at if at is None else at
    v = np.zeros(3)
    mujoco.mju_rotVecQuat(v, self.into(t), b)
    return v

  def setup(self, t, e, at=None):
    m = copy.copy(self.m)
    into = self.place(m, t, at)
    if e:
      for i in self.grips:
        m.geom_friction[i, 0] *= e['friction'] / cfg.FRICTION
      m.body_pos[self.b][:2] += e['at'][:2]
      if 'wire' in e:
        m.body_pos[m.body('wire').id][:2] += e['wire']
        m.body_pos[m.body('bolt_block').id][:2] += e['wire']
        m.body_pos[m.body('sw_bolt').id][:2] += e['wire']
      for u in self.u.values():
        m.actuator_forcerange[u] *= e['strength']
      for n in TOOL[self.tool][:1] + (('sw_cutter_b',) if self.tool == 'cut' else ()):
        m.body_mass[m.body(n).id] *= e['mass']
        m.body_inertia[m.body(n).id] *= e['mass']
    off = (e or {}).get('hand', {})
    H = {k: {j: v + off.get(j, 0.) for j, v in t[k].items()} for k in ('pregrasp', 'hold', 'squeeze')}
    d = mujoco.MjData(m)
    for j, v in H['pregrasp'].items():
      d.qpos[self.q[j]] = v
      d.ctrl[self.u[j]] = v
    return m, d, H, into

  def clear_on_the_way(self, m, d, into, at):
    """Fraction of the approach that touches nothing (1 = all of it)."""
    free = 0
    for k in np.linspace(cfg.APPROACH, 0, 13):
      m.body_pos[self.b] = at - into * k
      mujoco.mj_fwdPosition(m, d)
      deep, _, other = self.touch(d)
      if deep > -.0005 or other:
        break
      free += 1
    m.body_pos[self.b] = at
    return free / 13

  def go(self, m, d, a, b, secs, up=None, yaw=None, force=None, xy=None):
    n, u0, y0 = round(secs / m.opt.timestep / 5), d.ctrl[self.up], d.ctrl[self.yaw]
    p0 = np.array([d.ctrl[self.sx], d.ctrl[self.sy]])
    for i in range(n):
      w = (i + 1) / n
      s = w * w * (3 - 2 * w)
      for j in a:
        d.ctrl[self.u[j]] = a[j] + (b[j] - a[j]) * w
      if up is not None:
        d.ctrl[self.up] = u0 + (up - u0) * s
      if yaw is not None:
        d.ctrl[self.yaw] = y0 + (yaw - y0) * s
      if xy is not None:
        d.ctrl[self.sx], d.ctrl[self.sy] = p0 + (xy - p0) * s
      if force is None:
        mujoco.mj_step(m, d, 5)
      else:
        for _ in range(5):
          force(m, d)
          mujoco.mj_step(m, d)

  def pose_of(self, m, d):
    """Tool pose relative to the stage: height, sideways, lean (deg)."""
    a = m.joint(TOOL[self.tool][1]).qposadr[0]
    p = d.qpos[a:a + 3] - m.qpos0[a:a + 3]
    q = np.zeros(3)
    mujoco.mju_subQuat(q, d.qpos[a + 3:a + 7], m.qpos0[a + 3:a + 7])
    z = math.degrees(np.linalg.norm(q[:2])) if self.tool == 'screw' else math.degrees(np.linalg.norm(q))
    return p[2] - d.qpos[self.upq], float(np.linalg.norm(p[:2])), z

  def in_mount(self, m, d):
    """Where the (upright) tool really sits in the hand's frame."""
    a = m.joint(TOOL[self.tool][1]).qposadr[0]
    q = d.qpos[a + 3:a + 7].copy()
    if self.tool == 'cut':  # half A leans by half the present opening
      h = float(d.joint('cutter').qpos[0]) / 4
      mujoco.mju_mulQuat(q, d.qpos[a + 3:a + 7], np.array([math.cos(h), 0, math.sin(h), 0]))
    ip, iq, p, r = np.zeros(3), np.zeros(4), np.zeros(3), np.zeros(4)
    k = m.body(P + 'mount').id
    mujoco.mju_negPose(ip, iq, d.xpos[k], d.xquat[k])
    mujoco.mju_mulPose(p, r, ip, iq, d.qpos[a:a + 3], q)
    return p, r

  def habits(self, t, n=15):
    """The tool's usual pose in the hand after lifting and after use, over many errors."""
    rs, out = [r for r in (self.run(t, self.error(i, 41)) for i in range(n)) if r['ok']], {}
    rs = rs or [self.run(t)]  # none survived errors: use the plain run
    for k in ('held', 'after'):
      q0 = rs[0][k][1]
      q = np.mean([r[k][1] * np.sign(r[k][1] @ q0) for r in rs], axis=0)
      out[k] = [np.mean([r[k][0] for r in rs], axis=0).tolist(), (q / np.linalg.norm(q)).tolist()]
    return out

  def run(self, t, e=None):
    return self.run_cut(t, e) if self.tool == 'cut' else self.run_screw(t, e)

  def run_cut(self, t, e):
    m, d, H, into = self.setup(t, e)
    out = dict(ok=False, why='', score=0.)
    if not e:
      free = self.clear_on_the_way(m, d, into, self.at)
      if free < 1:
        return {**out, 'why': 'touches on the way in', 'score': .1 * free}
    self.go(m, d, H['pregrasp'], H['hold'], 1.)
    out['score'] = .15
    names = {self.m.geom(x).name for c in d.contact for x in (c.geom1, c.geom2)
             if self.hand[c.geom1] != self.hand[c.geom2]}
    if not any(n.startswith('grip_b') for n in names):
      return {**out, 'why': 'holds one handle only'}
    if self.touch(d)[2]:
      return {**out, 'why': 'touches something else'}
    self.go(m, d, H['hold'], H['hold'], 1.2, up=.10)
    drop, side, lean = self.pose_of(m, d)
    if not np.isfinite(drop):
      return {**out, 'why': 'unstable'}
    out['held'] = self.in_mount(m, d)
    out['score'] = .2 + .2 * float(np.clip(1 + drop / .1, 0, 1))
    if drop < -.02:
      return {**out, 'why': 'slips'}
    out['score'] = .4 + .1 * max(0., 1 - lean / 30)
    angle = float(d.joint('cutter').qpos[0])
    if lean > 14 or side > .012:
      return {**out, 'why': 'tips over'}
    if angle < .42 * bench.OPEN:  # the jaws must still go over the wire
      return {**out, 'why': 'closes while holding', 'score': out['score'] + .1 * angle / bench.OPEN}
    rise = self.pose_of(m, d)[0]  # as the planner does: go lower by as much as it sits higher in the hand
    self.go(m, d, H['hold'], H['hold'], 1., xy=self.to)
    self.go(m, d, H['hold'], H['hold'], 1.6, up=-SEAT - rise)
    self.go(m, d, H['hold'], H['hold'], .2)
    z = float(d.joint('cutter_free').qpos[2] - m.qpos0[m.joint('cutter_free').qposadr[0] + 2])
    out['score'] = .5 + .1 * float(np.clip(1 - z / .012, 0, 1))
    if self.touch(d)[2]:
      return {**out, 'why': 'touches the wire station'}
    if z > .006:
      return {**out, 'why': 'does not seat at the wire'}
    best, wire, adr = [0.], m.equality('wire_a').id, m.joint('cutter').qposadr[0]

    def watch(m, d):
      bench.update(m, d)
      best[0] = max(best[0], float(d.userdata[0]))
    self.go(m, d, H['hold'], H['squeeze'], 1.2, force=watch)
    self.go(m, d, H['squeeze'], H['squeeze'], .4, force=watch)
    shut = 1 - float(np.clip(d.qpos[adr] / bench.OPEN, 0, 1))
    out['score'] = .6 + .1 * shut + .2 * min(1., best[0] / cfg.WIRE_FORCE)
    if d.eq_active[wire]:
      return {**out, 'why': 'does not cut' if best[0] > 2 else 'misses the wire'}
    self.go(m, d, H['squeeze'], H['hold'], .8)
    out['after'] = self.in_mount(m, d)
    self.go(m, d, H['hold'], H['hold'], 1.2, up=.10)
    if self.pose_of(m, d)[0] < -.03:
      return {**out, 'why': 'drops it after cutting'}
    self.go(m, d, H['hold'], H['hold'], 1., xy=np.zeros(2))
    self.go(m, d, H['hold'], H['hold'], 1.4, up=0.)
    self.go(m, d, H['hold'], H['pregrasp'], 1.)
    out['score'] = .95
    lean, p = self.rest(m, d)
    if lean > 11 or np.linalg.norm(p[:2]) > .01 or abs(p[2]) > .01:
      return {**out, 'why': 'not back in the cradle'}
    return {**out, 'ok': True, 'score': 1.}

  def rest(self, m, d):
    a, q = m.joint(TOOL[self.tool][1]).qposadr[0], np.zeros(3)
    mujoco.mju_subQuat(q, d.qpos[a + 3:a + 7], m.qpos0[a + 3:a + 7])
    return math.degrees(np.linalg.norm(q)), d.qpos[a:a + 3] - m.qpos0[a:a + 3]

  def run_screw(self, t, e):
    m, d, H, into = self.setup(t, e)
    out = dict(ok=False, why='', score=0.)
    if not e:
      free = self.clear_on_the_way(m, d, into, self.at)
      if free < 1:
        return {**out, 'why': 'touches on the way in', 'score': .1 * free}
    self.go(m, d, H['pregrasp'], H['hold'], 1.)
    self.go(m, d, H['hold'], H['squeeze'], .4)
    deep, tips, other = self.touch(d)
    out['score'] = .15
    if other or not tips or deep < 0 or deep > .004:
      return {**out, 'why': 'touches something else' if other else 'not fingertips only' if not tips else 'bad grip'}
    self.go(m, d, H['squeeze'], H['squeeze'], 1.4, up=.11)
    drop, side, lean = self.pose_of(m, d)
    if not np.isfinite(drop):
      return {**out, 'why': 'unstable'}
    out['held'] = out['after'] = self.in_mount(m, d)
    out['score'] = .2 + .2 * float(np.clip(1 + drop / .1, 0, 1))
    if abs(drop) > .012:
      return {**out, 'why': 'slips'}
    out['score'] = .45 + .1 * max(0., 1 - lean / 10)
    if lean > 4.:  # the tip must still meet the guide
      return {**out, 'why': 'tips over'}
    H2 = cfg.BLOCK_TOP + .0016 + cfg.PROUD + .004 - cfg.PLATE[2] - .001  # socket floor above the rack's tip height
    A, P_, HO, S_ = math.radians(cfg.TURN_DEG), H['pregrasp'], H['hold'], H['squeeze']
    H2 -= drop  # it sits higher in the hand than planned: go lower by as much (the planner does the same)
    self.go(m, d, S_, S_, 1., xy=self.to)
    self.go(m, d, S_, S_, 1.4, up=H2 - PRESS)
    level, strokes, turned = H2 - PRESS, 3, 0.
    self.go(m, d, S_, S_, .5, up=level - PUSH)
    for k in range(strokes):  # the ratchet: forwards drives the bolt, backwards only the handle turns
      self.go(m, d, S_, S_, 1.6, yaw=A, force=bench.update)
      turned = math.degrees(float(d.joint('sw_screw').qpos[0]))
      out['score'] = .55 + .3 * min(1., max(0., turned) / (STROKE * (k + 1))) * (k + 1) / strokes
      if not np.isfinite(turned) or self.touch(d)[2]:
        return {**out, 'why': 'touches the guide'}
      if turned < STROKE * k + 15:
        return {**out, 'why': 'does not turn the bolt'}
      level -= cfg.PITCH * cfg.TURN_DEG / 360
      if k + 1 < strokes:
        self.go(m, d, S_, S_, 1.2, yaw=0., up=level - PUSH, force=bench.update)
    self.go(m, d, S_, HO, .3, force=bench.update)  # let go and take it again, as at the rack
    self.go(m, d, HO, P_, .7, up=level + PUSH, force=bench.update)
    self.go(m, d, P_, HO, .8, force=bench.update)
    self.go(m, d, HO, S_, .3, force=bench.update)
    self.go(m, d, S_, S_, 1.4, up=.11, force=bench.update)
    if abs(self.pose_of(m, d)[0]) > .03:
      return {**out, 'why': 'drops it after driving'}
    self.go(m, d, S_, S_, 1., xy=np.zeros(2), yaw=0.)
    self.go(m, d, S_, S_, 1.4, up=.002)
    self.go(m, d, S_, HO, .3)
    self.go(m, d, HO, P_, 1.)
    out['score'] = .95
    drop, side, lean = self.pose_of(m, d)
    if lean > 5 or side > .006 or abs(drop) > .010 or self.touch(d)[0] > 0:
      return {**out, 'why': 'not back in the rack'}
    return {**out, 'ok': True, 'score': 1.}

  def error(self, i, seed):
    r = np.random.default_rng([seed, i])
    return dict(hand={j: r.normal(0, math.radians(2)) for j in self.q}, strength=(1, .75, .5)[i % 3],
                friction=cfg.FRICTION * (1, .8, .6)[i // 3 % 3], at=r.normal(0, .002, 3), wire=r.normal(0, .002, 2), mass=float(r.uniform(.8, 1.2)))

  def rate(self, t, n, seed):
    return float(np.mean([self.run(t, self.error(i, seed))['ok'] for i in range(n)]))

  def clip(self, q):
    return {j: float(np.clip(v, *self.s.range[j])) for j, v in q.items()}

  def draw(self, r):
    s = self.s
    pre = {j: 0. for j in s.joints}
    if self.tool == 'cut':
      sq = dict(pre)
      a, b, c, e, f0 = r.uniform(-.2, .6), r.uniform(.1, 1.2), r.uniform(.9, 1.7), r.uniform(.9, 1.7), r.uniform(.3, .9)
      for f in FINGERS:
        pre[f + '_mcp'], pre[f + '_pip'], sq[f + '_mcp'], sq[f + '_pip'] = a, b, c, e
      hold = {j: pre[j] + (sq[j] - pre[j]) * f0 for j in pre}
      pre['thumb_abd'], pre['thumb_cmc'] = r.uniform(.2, .9), r.uniform(-.6, .4)
      pre['thumb_mcp'], pre['thumb_dip'] = r.uniform(-.2, .4, 2)
      for j in ('thumb_abd', 'thumb_cmc'):
        hold[j] = sq[j] = pre[j]
      for j in ('thumb_mcp', 'thumb_dip'):
        hold[j] = sq[j] = pre[j] + r.choice([0., r.uniform(0, 1.)])
      return dict(side=int(r.choice([-1, 1])), tilt=r.normal(0, .12), roll=r.normal(0, .15), dx=r.normal(0, .008),
                  dy=r.uniform(-.02, .04), dz=r.uniform(.008, .035), pregrasp=self.clip(pre), hold=self.clip(hold),
                  squeeze=self.clip(sq))
    d = mujoco.MjData(s.model)
    fingers = [f for f in FINGERS if r.random() < (.97 if f in ('index', 'middle') else .7)] or ['index']
    a, b = r.uniform(.1, 1.), r.uniform(.1, 1.)
    for f in fingers:
      pre[f + '_mcp'], pre[f + '_pip'] = a, b
    for j in ('thumb_cmc', 'thumb_abd'):
      pre[j] = r.uniform(*s.range[j])
    pre['thumb_mcp'], pre['thumb_dip'] = r.uniform(-.2, .7, 2)
    cl, u = dict(pre), r.uniform(.15, .6, 4)
    for f in fingers:
      cl[f + '_mcp'] += u[0]
      cl[f + '_pip'] += u[1]
    cl['thumb_mcp'] += u[2]
    cl['thumb_dip'] += u[3]
    sq = {j: cl[j] + (cl[j] - pre[j]) * .8 for j in cl}
    s.set_hand(d, {j: pre[j] + .6 * (cl[j] - pre[j]) for j in pre})
    mujoco.mj_kinematics(s.model, d)
    pads = np.mean([d.site(f'right_{f}_pad').xpos for f in fingers], axis=0)
    up = s.along + r.normal(0, .12) * s.across + r.normal(0, .25) * s.normal
    up /= np.linalg.norm(up)
    at = .5 * (pads + d.site('right_thumb_pad').xpos) - up * r.uniform(.118, .150)  # tip of the tool
    return dict(up=up.tolist(), at=at.tolist(), pregrasp=self.clip(pre), hold=self.clip(cl), squeeze=self.clip(sq))

  def mutate(self, t, r):
    t, k = copy.deepcopy(t), r.choice([.35, 1.])
    if self.tool == 'cut':
      for n, w in (('tilt', .05), ('roll', .06), ('dx', .003), ('dy', .004), ('dz', .003)):
        t[n] += r.normal(0, w * k)
    else:
      t['at'] = (np.array(t['at']) + r.normal(0, .003 * k, 3)).tolist()
      t['up'] = (np.array(t['up']) + r.normal(0, .05 * k, 3)).tolist()
    all_f = r.normal(0, .06 * k, 3)  # all fingers together, per pose
    for j in self.s.joints:
      if j == 'wrist':
        continue
      dv, flex = r.normal(0, .04 * k), not j.endswith('_abd') and j != 'thumb_cmc'
      for i, n in enumerate(('pregrasp', 'hold', 'squeeze')):
        t[n][j] += dv + (r.normal(0, .05 * k) + (all_f[i] if not j.startswith('thumb') else 0.) if flex else 0.)
    return {**t, **{n: self.clip(t[n]) for n in ('pregrasp', 'hold', 'squeeze')}}


_hand = None


def hand(tool):
  global _hand
  _hand = _hand or Hand(tool)
  return _hand


def drawn(x):
  tool, i = x
  h = hand(tool)
  t = h.draw(np.random.default_rng([17, i]))
  r = h.run(t)
  return t, r


def tried(x):
  tool, t, n, seed = x
  h = hand(tool)
  r = h.run(t)
  return (h.rate(t, n, seed) if n and r['ok'] else r['score'] - 2), r


def count(rs):
  out = {}
  for r in rs:
    out[r['why'] or 'ok'] = out.get(r['why'] or 'ok', 0) + 1
  return dict(sorted(out.items(), key=lambda x: -x[1]))


def main(tool, n=6000, rounds=8, workers=8):
  h, f = hand(tool), cfg.PLANS / f'grips_{tool}.json'
  with ProcessPoolExecutor(workers) as ex:
    pool = json.loads(f.read_text()) if f.exists() else []  # carries on from the last run
    if not pool:
      got = list(ex.map(drawn, [(tool, i) for i in range(n)], chunksize=20))
      print('first draw', count(r for _, r in got), np.round(sorted((r['score'] for _, r in got), reverse=True)[:8], 2), flush=True)
      pool = [t for t, r in sorted(got, key=lambda x: -x[1]['score'])[:40]]
    for k in range(rounds):
      new = pool + [h.mutate(t, np.random.default_rng([18, k, i, j])) for i, t in enumerate(pool) for j in range(7)]
      res = list(ex.map(tried, [(tool, t, 18, 200 + k) for t in new], chunksize=2))
      rate = [r for r, _ in res]
      order = np.argsort(rate)[::-1][:28]
      pool = [new[i] for i in order]
      f.write_text(json.dumps(pool))
      print('round', k, np.round([rate[i] for i in order[:8]], 2), count(r for _, r in res), flush=True)
    last = list(ex.map(tried, [(tool, t, 48, 500) for t in pool]))
    out = []
    for t, (r, _) in zip(pool, last):
      if r < 0:
        continue
      p, q = h.tool_in_mount(t)
      for k in ('pregrasp', 'hold', 'squeeze'):
        for j, v in real.to_real(t[k]).items():
          assert real.ROM_DEG[j][0] <= v <= real.ROM_DEG[j][1]
      out.append({**t, 'tool_pos_in_mount': p, 'tool_quat_in_mount': q, 'into_in_mount': h.into(t).tolist(), 'rate': r,
                  **h.habits(t)})
  out.sort(key=lambda t: -t['rate'])
  f.write_text(json.dumps(out or pool, indent=1))
  print('kept', len(out), [f"{t['rate']:.0%}" for t in out[:10]])


def refine(tool, rounds=4, workers=12):
  """Small steps around the best grips, judged on many more errors. Keeps the same file."""
  h, f = hand(tool), cfg.PLANS / f'grips_{tool}.json'
  pool = json.loads(f.read_text())[:14]
  with ProcessPoolExecutor(workers) as ex:
    for k in range(rounds):
      new = pool + [h.mutate(t, np.random.default_rng([28, k, i, j])) for i, t in enumerate(pool) for j in range(9)]
      first = [r for r, _ in ex.map(tried, [(tool, t, 15, 600 + k) for t in new], chunksize=1)]
      best = [new[i] for i in np.argsort(first)[::-1][:18]]
      second = [r for r, _ in ex.map(tried, [(tool, t, 60, 700 + k) for t in best], chunksize=1)]
      order = np.argsort(second)[::-1]
      pool = [best[i] for i in order[:10]]
      print('refine', k, np.round([second[i] for i in order[:8]], 2), flush=True)
      f.write_text(json.dumps(pool))
  main(tool, 0, 0, workers)


if __name__ == '__main__':
  if sys.argv[2:3] == ['refine']:
    refine(sys.argv[1], *map(int, sys.argv[3:]))
  else:
    main(sys.argv[1], *map(int, sys.argv[2:]))
