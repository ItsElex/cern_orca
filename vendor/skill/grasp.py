"""CPU grasp search for the ORCA Hand v2. Lengths m, angles rad, forces N."""
import argparse
import collections
import json
import math
import os
from concurrent.futures import ThreadPoolExecutor

import mujoco
import numpy as np

import real

KINDS = {'power': ('index', 'middle', 'ring', 'pinky'),
         'tripod': ('index', 'middle'), 'pinch': ('index',)}
MAX_SHIFT, MAX_ROT, MAX_PEN = .010, math.radians(20), .002
STATE = mujoco.mjtState.mjSTATE_INTEGRATION


def add_object(spec, body, text):
  kind, _, arg = text.partition(':')
  G = mujoco.mjtGeom
  if kind == 'mesh':
    files = [arg]
    if os.path.isdir(arg):
      files = [os.path.join(arg, f) for f in sorted(os.listdir(arg))
               if f.lower().endswith(('.obj', '.stl'))]
    if not files or not all(os.path.isfile(f) for f in files):
      raise ValueError(f'no mesh found: {arg}')
    for i, f in enumerate(files):  # MuJoCo collides with each file's convex hull
      spec.add_mesh(name=f'obj{i}', file=os.path.abspath(f), scale=[1, 1, 1])
      body.add_geom(name=f'obj{i}', type=G.mjGEOM_MESH, meshname=f'obj{i}')
    return
  shapes = {'box': (3, G.mjGEOM_BOX, lambda a: [a[0] / 2, a[1] / 2, a[2] / 2]),
            'cylinder': (2, G.mjGEOM_CYLINDER, lambda a: [a[0] / 2, a[1] / 2, 0]),
            'sphere': (1, G.mjGEOM_SPHERE, lambda a: [a[0] / 2, 0, 0])}
  try:
    n, t, size = shapes[kind]
    a = [float(x) for x in arg.split(',')]
  except (KeyError, ValueError):
    raise ValueError(f'bad object {text!r}: use box:x,y,z cylinder:diameter,height '
                     'sphere:diameter (metres) or mesh:file_or_folder') from None
  if len(a) != n or not all(0 < x < 1 for x in a):
    raise ValueError(f'{kind} needs {n} sizes in metres, between 0 and 1')
  body.add_geom(name='obj0', type=t, size=size(a))


class Scene:
  def __init__(self, hand, obj, mass=.1, friction=.7, timestep=.002):
    if not (mass > 0 and friction > 0 and math.isfinite(mass + friction)):
      raise ValueError('mass and friction must be positive')
    self.args = dict(hand=os.path.abspath(hand), obj=obj, mass=mass, friction=friction)
    s = self.spec = mujoco.MjSpec.from_file(self.args['hand'])
    if s.geom('floor') is not None:
      s.delete(s.geom('floor'))
    s.option.timestep = timestep
    s.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    s.option.impratio = 10
    s.option.noslip_iterations = 10  # else soft friction creeps and drops held objects
    s.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    s.option.gravity = [0, 0, 0]  # applied per test: the hand can point any way
    s.worldbody.add_body(name='holder', mocap=True)
    b = s.worldbody.add_body(name='object')
    b.add_freejoint(name='object_free')
    add_object(s, b, obj)
    for q in b.geoms:
      q.density, q.condim, q.priority = 1000, 4, 1  # priority: object friction wins
      q.friction, q.rgba = [friction, .005, .0001], [.2, .55, .9, 1]
      q.contype, q.conaffinity, q.group = 1, 1, 2
    e = s.add_equality(name='hold', type=mujoco.mjtEq.mjEQ_WELD,
                       objtype=mujoco.mjtObj.mjOBJ_BODY, name1='holder', name2='object')
    e.data[:11] = [0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1]
    e.solref = [.01, 1]
    k = mass / s.compile().body('object').mass[0]
    for q in b.geoms:
      q.density = 1000 * k
    self.model = m = s.compile()
    og = [i for i in range(m.ngeom) if m.geom_bodyid[i] == m.body('object').id]
    if max(m.geom_rbound[i] + np.linalg.norm(m.geom_pos[i]) for i in og) > .3:
      raise ValueError('object is over 0.6 m: mesh files must be in metres')
    self.obj_geom = np.isin(np.arange(m.ngeom), og)
    names = [m.joint(i).name for i in range(m.njnt)]
    if not any(all(f'{s}_{j}' in names for j in ('thumb_cmc', 'index_mcp', 'pinky_pip'))
               for s in ('left', 'right')):
      raise ValueError('not an ORCA v2 model with thumb_cmc/index_mcp joint names')
    self.side = next(n for n in names if n.endswith('_index_mcp')).split('_')[0]
    P = self.side + '_'
    self.joints = [n[len(P):] for n in names if n.startswith(P)]
    self.range = {}
    for j in self.joints:  # stay inside the hardware limits as well as the model's
      (a, b), (c, e) = m.joint(P + j).range, real.limits(j)
      self.range[j] = (max(a, c), min(b, e))
    # Actuator order differs from joint order in this model: always go by name.
    self.qadr = {j: int(m.joint(P + j).qposadr[0]) for j in self.joints}
    self.act = {j: m.actuator(P + j + '_actuator').id for j in self.joints}
    for j in self.joints:
      assert m.actuator_trnid[self.act[j], 0] == m.joint(P + j).id, j
    self.finger = []
    for i in range(m.ngeom):
      n = m.body(m.geom_bodyid[i]).name
      self.finger.append(next((f for f in ('thumb', *KINDS['power']) if f in n), 'palm'))
    # The collision shapes are close to the real skin only on the last segments.
    self.inner = [f != 'palm' and not m.body(m.geom_bodyid[i]).name.endswith('_dp')
                  for i, f in enumerate(self.finger)]
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    self.self_pen = self.self_penetration(d)
    mcp = {f: d.body(P + f + '_pp').xpos.copy() for f in KINDS['power']}
    tip = d.site(P + 'middle_pad').xpos.copy()
    d.qpos[self.qadr['middle_mcp']] = .3
    mujoco.mj_kinematics(m, d)
    n = d.site(P + 'middle_pad').xpos - tip
    x = mcp['pinky'] - mcp['index']
    x /= np.linalg.norm(x)
    n -= x * (n @ x)
    n /= np.linalg.norm(n)
    self.across, self.normal, self.along = x, n, np.cross(n, x)
    self.palm = (.65 * np.mean(list(mcp.values()), axis=0)
                 + .35 * d.body(P + 'carpals').xpos)
    self.base = (d.body(P + 'mount').xpos.copy(), d.body(P + 'mount').xquat.copy())

  def set_ctrl(self, d, q):
    for j, v in q.items():
      d.ctrl[self.act[j]] = v

  def set_hand(self, d, q):
    for j, v in q.items():
      d.qpos[self.qadr[j]] = v

  def joints_of(self, d):
    return {j: float(d.qpos[a]) for j, a in self.qadr.items()}

  def reset(self, d, c):
    mujoco.mj_resetData(self.model, d)
    self.set_hand(d, c['pregrasp'])
    self.set_ctrl(d, c['pregrasp'])
    d.joint('object_free').qpos = [*c['pos'], *c['quat']]
    d.mocap_pos[0], d.mocap_quat[0] = c['pos'], c['quat']
    mujoco.mj_forward(self.model, d)

  def touching(self, d):
    out, pen = set(), 0.
    for c in d.contact:
      a, b = self.obj_geom[c.geom1], self.obj_geom[c.geom2]
      if a != b:
        pen = max(pen, -c.dist)
        if c.dist < .0005:
          i = c.geom2 if a else c.geom1
          out.add(self.finger[i])
          if self.inner[i]:
            out.add('inner')
    return out, pen

  def self_penetration(self, d):
    return max([0.] + [-c.dist for c in d.contact
                       if not (self.obj_geom[c.geom1] or self.obj_geom[c.geom2])])

  def to_hand(self, pos, quat):
    ip, iq, p, q = np.zeros(3), np.zeros(4), np.zeros(3), np.zeros(4)
    mujoco.mju_negPose(ip, iq, *self.base)
    mujoco.mju_mulPose(p, q, ip, iq, np.array(pos, float), np.array(quat, float))
    return p.tolist(), q.tolist()

  def to_world(self, pos, quat):
    p, q = np.zeros(3), np.zeros(4)
    mujoco.mju_mulPose(p, q, *self.base, np.array(pos, float), np.array(quat, float))
    return p, q


def sample(s, d, kind, rng):
  """One random pregrasp, closing target and object pose."""
  P, active = s.side + '_', KINDS[kind]
  pre = {j: 0. for j in s.joints}
  close = dict(pre)
  for f in active:
    pre[f + '_abd'] = close[f + '_abd'] = rng.normal(0, .08)
    for j, lo in (('_mcp', .4), ('_pip', .3)):
      pre[f + j] = rng.uniform(0, .9)
      close[f + j] = pre[f + j] + rng.uniform(lo, 1.2)
  for j in ('thumb_cmc', 'thumb_abd'):
    pre[j] = close[j] = rng.uniform(*s.range[j])
  for j in ('thumb_mcp', 'thumb_dip'):
    pre[j] = rng.uniform(-.2, .6)
    close[j] = pre[j] + rng.uniform(.3, 1.2)
  clip = lambda q: {j: float(np.clip(v, *s.range[j])) for j, v in q.items()}
  pre, close = clip(pre), clip(close)
  if rng.random() < .6:  # align an object axis with a palm axis
    R = np.stack([s.across, s.along, s.normal], axis=1)[:, rng.permutation(3)]
    if np.linalg.det(R) < 0:
      R[:, 0] *= -1
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, R.ravel())
    quat += rng.normal(0, .08, 4)
  else:
    quat = rng.normal(size=4)
  quat /= np.linalg.norm(quat)
  d.qpos[:] = 0
  s.set_hand(d, {j: .5 * (pre[j] + close[j]) for j in pre})
  mujoco.mj_kinematics(s.model, d)
  if kind == 'power':
    pos = s.palm + s.across * rng.normal(0, .012) + s.along * rng.normal(0, .015)
  else:
    pads = np.mean([d.site(P + f + '_pad').xpos for f in active], axis=0)
    pos = .5 * (pads + d.site(P + 'thumb_pad').xpos) + rng.normal(0, .008, 3)
  c = dict(kind=kind, pregrasp=pre, close=close, pos=pos, quat=quat)
  if kind == 'power':  # slide out of the palm until clear, so it sits snugly
    for _ in range(40):
      s.reset(d, c)
      if s.touching(d)[1] <= 0:
        break
      c['pos'] = c['pos'] + s.normal * .003
  c['pos'], c['quat'] = [float(v) for v in c['pos']], quat.tolist()
  return c


def evaluate(s, c, push=2., squeeze=.25, torque=.02, d=None):
  """Approach, close, let go of the object, then load it in 12 directions."""
  m, d = s.model, d or mujoco.MjData(s.model)
  fail = lambda why: {'ok': False, 'why': why}
  s.reset(d, c)
  if s.touching(d)[1] > .0005:
    return fail('starts in collision')
  if s.self_penetration(d) > s.self_pen + .002:
    return fail('hand hits itself')
  for k in range(1, 25):  # straight approach along the palm normal, fingers in pregrasp
    d.joint('object_free').qpos[:3] = np.array(c['pos']) + s.normal * .005 * k
    mujoco.mj_fwdPosition(m, d)
    if s.touching(d)[1] > .001:
      return fail('approach blocked')
  s.reset(d, c)
  step = lambda n: mujoco.mj_step(m, d, nstep=max(1, round(n * .002 / m.opt.timestep)))
  for k in range(1, 16):
    s.set_ctrl(d, {j: c['pregrasp'][j] + (c['close'][j] - c['pregrasp'][j]) * k / 15
                   for j in s.joints})
    step(20)
  step(50)
  grasp = s.joints_of(d)
  need = KINDS[c['kind']]
  target = dict(c['close'])
  for f in (*need, 'thumb'):
    for j in (f + '_mcp', f + ('_dip' if f == 'thumb' else '_pip')):
      target[j] = float(np.clip(grasp[j] + squeeze, *s.range[j]))
  target = dict(c.get('fixed_squeeze', target))  # open loop: no measured angles
  s.set_ctrl(d, target)
  step(100)
  on = s.touching(d)[0]
  if 'thumb' not in on:
    return fail('thumb misses')
  if len(on & set(need)) < (2 if c['kind'] == 'power' else len(need)):
    return fail('fingers miss')
  hold = m.equality('hold').id
  d.eq_active[hold] = 0  # nothing but contact holds it from here
  step(200)
  o = d.joint('object_free')
  if not np.isfinite(d.qpos).all() or d.warning[mujoco.mjtWarning.mjWARN_BADQACC].number:
    return fail('unstable')
  if np.linalg.norm(o.qpos[:3] - c['pos']) > .015:
    return fail('slips on release')
  on, pen = s.touching(d)
  if 'thumb' not in on:
    return fail('thumb lets go')
  if len(on & set(need)) < (2 if c['kind'] == 'power' else len(need)):
    return fail('fingers let go')
  if c['kind'] != 'power' and on - {*need, 'thumb'}:
    return fail('not fingertips only')
  if pen > MAX_PEN:
    return fail('penetrates')
  weld_off = not d.eq_active[hold]
  held = s.joints_of(d)
  hp, hq = o.qpos[:3].copy(), o.qpos[3:].copy()
  state = np.zeros(mujoco.mj_stateSize(m, STATE))
  mujoco.mj_getState(m, d, state, STATE)
  weight = s.args['mass'] * 9.81
  shift = rot = 0.
  for mode in ('force', 'torque'):
    for axis in range(3):
      for sign in (1, -1):
        mujoco.mj_setState(m, d, state, STATE)
        u = np.eye(3)[axis] * sign
        x = d.body('object').xfrc_applied
        x[:3] = u * (weight + (push if mode == 'force' else 0))
        x[3:] = u * (torque if mode == 'torque' else 0)
        for _ in range(10):
          step(25)
          shift = max(shift, float(np.linalg.norm(o.qpos[:3] - hp)))
          rot = max(rot, 2 * math.acos(min(1., abs(float(np.dot(o.qpos[3:], hq))))))
          now, p_now = s.touching(d)
          pen = max(pen, p_now)
          if c['kind'] != 'power' and now - {*need, 'thumb'}:
            return fail('not fingertips only')
          if not (shift < MAX_SHIFT and rot < MAX_ROT):
            return fail(f'fails {mode} test')
          if pen > MAX_PEN:
            return fail('penetrates under load')
        if d.warning[mujoco.mjtWarning.mjWARN_BADQACC].number:
          return fail('unstable')
  return dict(ok=True, why='', shift_mm=shift * 1000, rot_deg=math.degrees(rot),
              penetration_mm=pen * 1000, fingers=sorted(on - {'inner'}), grasp=grasp, squeeze=target,
              held=held, held_pos=hp.tolist(), held_quat=hq.tolist(), weld_off=bool(weld_off),
              score=1 - max(shift / MAX_SHIFT, rot / MAX_ROT))


# How far each failure got; refinement starts from the furthest ones.
PROGRESS = {'not fingertips only': 4, 'fails torque test': 6, 'fails force test': 5, 'penetrates under load': 5,
            'penetrates': 4, 'slips on release': 3, 'thumb lets go': 4, 'fingers let go': 4,
            'fingers miss': 1, '': 7}


def mutate(s, c, rng):
  c = {k: c[k] for k in ('kind', 'pregrasp', 'close', 'pos', 'quat')}
  fingers = (*KINDS[c['kind']], 'thumb')
  delta = {j: rng.normal(0, .12) for j in s.joints if j.split('_')[0] in fingers}
  for k in ('pregrasp', 'close'):
    c[k] = {j: float(np.clip(v + delta.get(j, 0) + (rng.normal(0, .08) if k == 'close' and
                     j in delta and not j.endswith(('abd', 'cmc')) else 0), *s.range[j]))
            for j, v in c[k].items()}
  c['pos'] = (np.array(c['pos']) + rng.normal(0, .003, 3)).tolist()
  q = np.array(c['quat']) + rng.normal(0, .04, 4)
  c['quat'] = (q / np.linalg.norm(q)).tolist()
  return c


def search(s, kind, n, seed=0, push=2., squeeze=.25, torque=.02, workers=None):
  why, hits, pool = collections.Counter(), [], []

  def one(job):
    i, parent = job
    d, rng = mujoco.MjData(s.model), np.random.default_rng([seed, i])
    c = mutate(s, parent, rng) if parent else sample(s, d, kind, rng)
    c['id'] = i
    return c, evaluate(s, c, push, squeeze, torque, d)

  # Half explores; then four rounds refine whatever got furthest.
  # MuJoCo releases the GIL while stepping, so threads use every core.
  edges = [0, *(n // 2 + (n - n // 2) * r // 4 for r in range(5))]
  with ThreadPoolExecutor(workers or os.cpu_count()) as ex:
    for lo, hi in zip(edges, edges[1:]):
      for c, r in ex.map(one, [(i, pool[(i - lo) % len(pool)] if lo and pool else None)
                               for i in range(lo, hi)]):
        why[r['why'] or 'ok'] += 1
        c = {**c, **r}
        if r['why'] in PROGRESS:
          pool.append(c)
        if r['ok']:
          hits.append(c)
      pool = sorted(pool, key=lambda c: (-PROGRESS[c['why']], -c.get('score', 0), c['id']))[:25]
  return sorted(hits, key=lambda h: (-h['score'], h['id'])), why


def long_hold(s, h, seconds=10):
  """Carry the weight in six directions; catches slow slip that short pushes miss."""
  m = s.model

  def holds(axis, sign):
    d = mujoco.MjData(m)
    s.set_hand(d, h['held'])
    s.set_ctrl(d, h['squeeze'])
    d.joint('object_free').qpos = [*h['held_pos'], *h['held_quat']]
    d.eq_active[m.equality('hold').id] = 0
    d.body('object').xfrc_applied[axis] = sign * s.args['mass'] * 9.81
    for _ in range(int(seconds * 4)):
      mujoco.mj_step(m, d, nstep=round(.25 / m.opt.timestep))
      o = d.joint('object_free').qpos
      rot = 2 * math.acos(min(1., abs(float(np.dot(o[3:], h['held_quat'])))))
      if not (np.linalg.norm(o[:3] - h['held_pos']) < MAX_SHIFT and rot < MAX_ROT):
        return False
    return True
  with ThreadPoolExecutor(6) as ex:
    return all(ex.map(lambda a: holds(*a), [(i, j) for i in range(3) for j in (1, -1)]))


def recheck(s, h, push, squeeze, torque):
  """Replay under changed numerics and worse conditions: is it more than sim luck?"""
  out = {}
  for name, over, dt in (('half_timestep', {}, .001),
                         ('friction_-20%', {'friction': s.args['friction'] * .8}, .002),
                         ('mass_+20%', {'mass': s.args['mass'] * 1.2}, .002)):
    out[name] = evaluate(Scene(**{**s.args, **over}, timestep=dt), h, push, squeeze, torque)['ok']
  out['hold_10s'] = long_hold(s, h)
  return out


class Transfer:
  """Open-loop success rate under the errors a hard-coded run on hardware would have.

  shortcut: error sizes are assumptions, replace with values measured on the hand.
  """
  JOINT, POS, ROT = math.radians(2), .002, math.radians(3)  # one sigma

  def __init__(self, s, push, squeeze, torque):
    self.load = push, squeeze, torque
    self.scenes = []
    for k in (1, .75, .5):  # joint strength
      for f in (1, .8, .6):  # friction
        t = Scene(**{**s.args, 'friction': s.args['friction'] * f})
        t.model.actuator_forcerange[:] *= k
        self.scenes.append(t)

  def trial(self, h, i, seed, scale):
    rng = np.random.default_rng([seed, i])
    off = {j: rng.normal(0, self.JOINT * scale) for j in h['pregrasp']}
    c = dict(h)
    for k, src in (('pregrasp', 'pregrasp'), ('close', 'close'), ('fixed_squeeze', 'squeeze')):
      c[k] = {j: v + off[j] for j, v in h[src].items()}
    c['pos'] = (np.array(h['pos']) + rng.normal(0, self.POS * scale, 3)).tolist()
    v, q, out = rng.normal(0, self.ROT * scale, 3), np.zeros(4), np.zeros(4)
    n = float(np.linalg.norm(v))
    mujoco.mju_axisAngle2Quat(q, v / n if n else np.array([1., 0, 0]), n)
    mujoco.mju_mulQuat(out, q, np.array(h['quat']))
    c['quat'] = out.tolist()
    s = self.scenes[i % len(self.scenes) if scale else 0]
    return evaluate(s, c, *self.load)['ok']

  def rates(self, hs, n, seed, scale=1.):
    with ThreadPoolExecutor(os.cpu_count()) as ex:
      r = list(ex.map(lambda x: self.trial(hs[x // n], x % n, seed, scale), range(len(hs) * n)))
    return [float(np.mean(r[k * n:(k + 1) * n])) for k in range(len(hs))]

  def rate(self, h, n, seed, scale=1.):
    return self.rates([h], n, seed, scale)[0]


def finish(h):
  """Hardware angles only for grasps that survive realistic errors."""
  if h['robust'] and h['transfer'] >= .8:
    h['real_deg'] = {k: real.to_real(h[k]) for k in ('pregrasp', 'close', 'squeeze')}
  return h


def distinct(hits, n):
  """Keep different grasps, not small variations of one."""
  top = []
  for h in hits:
    if all(np.linalg.norm(np.subtract(h['pos'], o['pos'])) > .005 or
           max(abs(h['held'][j] - o['held'][j]) for j in h['held']) > .25 for o in top):
      top.append(h)
    if len(top) == n:
      break
  return top


def refine(s, hits, T, seed, rounds=4):
  """Hill-climb on the transfer rate. Seeds differ from the final measurement."""
  order = lambda h: (-h['select'], -h['score'], str(h['id']))
  pool = distinct(hits, 24)
  for h, r in zip(pool, T.rates(pool, 20, seed + 1)):
    h['select'] = r
  for k in range(rounds):
    pool = sorted(pool, key=order)[:24]
    kids = []
    for i in range(48):
      parent = pool[i % min(8, len(pool))]
      c = mutate(s, parent, np.random.default_rng([seed, 10**6 + k, i]))
      c['id'] = f"{parent['id']}.{k}_{i}"
      kids.append(c)
    with ThreadPoolExecutor(os.cpu_count()) as ex:
      res = list(ex.map(lambda c: evaluate(s, c, *T.load), kids))
    kids = [{**c, **r} for c, r in zip(kids, res) if r['ok']]
    for h, r in zip(kids, T.rates(kids, 20, seed + 2 + k)):
      h['select'] = r
    pool += kids
  # The small selection sample favours lucky candidates: remeasure the leaders.
  pool = sorted(pool, key=order)[:24]
  for h, r in zip(pool, T.rates(pool, 60, seed + 500)):
    h['select'] = r
  return sorted(pool, key=order)


def main():
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument('--hand', required=True, help='ORCA v2 scene_right.xml')
  p.add_argument('--object', required=True,
                 help='box:x,y,z cylinder:diameter,height sphere:diameter mesh:file_or_folder')
  p.add_argument('--kind', choices=KINDS, default='power')
  p.add_argument('--mass', type=float, default=.1)
  p.add_argument('--friction', type=float, default=.7)
  p.add_argument('--push', type=float, default=2., help='N, on top of the weight')
  p.add_argument('--torque', type=float, default=.02, help='Nm')
  p.add_argument('--squeeze', type=float, default=.25, help='rad past contact')
  p.add_argument('--samples', type=int, default=1000)
  p.add_argument('--seed', type=int, default=0)
  p.add_argument('--top', type=int, default=10)
  p.add_argument('--out', default='grasps.json')
  a = p.parse_args()
  try:
    s = Scene(a.hand, a.object, a.mass, a.friction)
  except ValueError as e:
    p.error(str(e))
  hits, why = search(s, a.kind, a.samples, a.seed, a.push, a.squeeze, a.torque)
  T = Transfer(s, a.push, a.squeeze, a.torque)
  top = distinct(refine(s, hits, T, a.seed), a.top) if hits else []
  # Fresh errors, never used for choosing, so the reported rate is not flattered.
  for h, r in zip(top, T.rates(top, 100, a.seed + 1000)):
    h['transfer'] = r
    h['recheck'] = recheck(s, h, a.push, a.squeeze, a.torque)
    h['robust'] = all(h['recheck'].values())
    h['object_pos_in_mount'], h['object_quat_in_mount'] = s.to_hand(h['pos'], h['quat'])
    finish(h)
  top.sort(key=lambda h: ('real_deg' not in h, -h['transfer']))
  with open(a.out, 'w') as f:
    json.dump({'scene': s.args, 'push': a.push, 'torque': a.torque, 'squeeze_rad': a.squeeze,
               'side': s.side, 'outcomes': dict(why), 'grasps': top}, f, indent=1)
  print('outcomes:', dict(why.most_common()))
  for i, h in enumerate(top):
    print(f"#{i} id={h['id']} transfer={h['transfer']:.0%} robust={h['robust']} score={h['score']:.2f} "
          f"shift={h['shift_mm']:.1f}mm rot={h['rot_deg']:.1f}deg "
          f"pen={h['penetration_mm']:.2f}mm {','.join(h['fingers'])} "
          f"failed={[k for k, v in h['recheck'].items() if not v]}")
  print(f"{len(hits)} passed, {sum('real_deg' in h for h in top)} of top {len(top)} ready for a hardware trial "
        f"-> {os.path.abspath(a.out)}")
  return 0 if top else 1


if __name__ == '__main__':
  raise SystemExit(main())
