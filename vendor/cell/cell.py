"""UR5 CB3 + ORCA v2.1: reach, grasp, lift and hold a screwdriver. Simulation only."""
import copy
import json
import math
import sys
from pathlib import Path

import mujoco
import numpy as np

import config as cfg

sys.path[:0] = [str(cfg.SKILL), str(cfg.WORKBENCH)]
import grasp as g  # noqa: E402  (the orca-grasp-search skill)
import real  # noqa: E402
import ur5_hand_preview as preview  # noqa: E402  (paths and positions of the CAD table)

ARM = ('shoulder_pan_joint', 'shoulder_lift_joint', 'elbow_joint',
       'wrist_1_joint', 'wrist_2_joint', 'wrist_3_joint')
TORQUE = (150, 150, 150, 28, 28, 28)
P = 'orca_right_'
BOX, CYL = mujoco.mjtGeom.mjGEOM_BOX, mujoco.mjtGeom.mjGEOM_CYLINDER
TOP = preview.TABLE_Z + cfg.FIXTURE_HEIGHT
# The rotary (scanning) table that stays on the bench: centre, radius and height above the bench.
# From the area exports and the plateau drawing; the taller of the two exported heights.
ROTARY_XY, ROTARY_R, ROTARY_H = (.0047, -.1708), .200, .104


def kuka_surface(n=30000):
  """Points spread over the parked KUKA's real surface (world frame)."""
  s, A = mujoco.MjSpec(), preview.ASSETS
  preview.add_visual(s.worldbody, s, 'kuka_fixed_base', A / 'kuka_fixed_base.obj', [1, 1, 1, 1])
  yaw = math.radians(preview.KUKA_PARK_YAW_DEG) / 2
  k = s.worldbody.add_body(pos=preview.KUKA_BASE, quat=[math.cos(yaw), 0, 0, math.sin(yaw)])
  preview.add_visual(k, s, 'kuka_upper_links', A / 'kuka_upper_links.obj', [1, 1, 1, 1])
  m = s.compile()
  d, rng, out = mujoco.MjData(m), np.random.default_rng(0), []
  mujoco.mj_forward(m, d)
  for g in range(m.ngeom):
    i = m.geom_dataid[g]
    v = m.mesh_vert[m.mesh_vertadr[i]:][:m.mesh_vertnum[i]] @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g]
    t = v[m.mesh_face[m.mesh_faceadr[i]:][:m.mesh_facenum[i]]]
    area = np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1)
    a, b = rng.random((2, n, 1))
    a, b = np.where(a + b > 1, 1 - a, a), np.where(a + b > 1, 1 - b, b)
    t = t[rng.choice(len(t), n, p=area / area.sum())]
    out += [v, t[:, 0] + a * (t[:, 1] - t[:, 0]) + b * (t[:, 2] - t[:, 0])]
  p = np.vstack(out)
  # The CAD mesh also holds the UR5's own base plate, which is not the KUKA.
  plate = (np.linalg.norm(p[:, :2] - preview.UR5_BASE[:2], axis=1) < .3) & (p[:, 2] < preview.TABLE_Z + .03)
  return p[~plate]


def kuka_cells(size=.12):
  """Convex pieces that cover the KUKA, grown by the safety margin on every side."""
  p = kuka_surface()
  key, grow = np.floor(p / size).astype(int), getattr(cfg, 'KUKA_MARGIN', .05)
  corners = grow * np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)])
  for k in np.unique(key, axis=0):
    q = p[(key == k).all(1)]
    box = np.array([[x, y, z] for x in (q[:, 0].min(), q[:, 0].max()) for y in (q[:, 1].min(), q[:, 1].max())
                    for z in (q[:, 2].min(), q[:, 2].max())])
    yield np.vstack([b + corners for b in box])


def build():
  s = mujoco.MjSpec()
  s.modelname = 'UR5 CB3 + ORCA screwdriver'
  s.compiler.fusestatic = False
  o = s.option
  o.timestep, o.cone, o.impratio = .002, mujoco.mjtCone.mjCONE_ELLIPTIC, 10
  o.noslip_iterations = 10  # else a held object creeps out of the hand
  o.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
  s.stat.center, s.stat.extent = [.2, 0, 1.1], 1.2
  w = s.worldbody
  w.add_geom(name='floor', type=mujoco.mjtGeom.mjGEOM_PLANE, size=[3, 3, .1], rgba=[.22, .25, .28, 1])
  w.add_light(pos=[0, 0, 3], dir=[0, 0, -1], diffuse=[.8, .8, .8])
  A, kuka = preview.ASSETS, [.85, .36, .13, 1]
  preview.add_visual(w, s, 'cobot_table', A / 'cobot_station_visual.obj', [.65, .69, .74, 1])
  preview.add_visual(w, s, 'kuka_fixed_base', A / 'kuka_fixed_base.obj', kuka)
  yaw = math.radians(preview.KUKA_PARK_YAW_DEG) / 2
  k = w.add_body(name='kuka_parked', pos=preview.KUKA_BASE, quat=[math.cos(yaw), 0, 0, math.sin(yaw)])
  preview.add_visual(k, s, 'kuka_upper_links', A / 'kuka_upper_links.obj', kuka)
  for i, pts in enumerate(kuka_cells()):
    s.add_mesh(name=f'kuka_hull{i}', uservert=pts.ravel())
    w.add_geom(name=f'kuka_hull{i}', type=mujoco.mjtGeom.mjGEOM_MESH, meshname=f'kuka_hull{i}',
               rgba=[0, 0, 0, 0], group=4)
  preview.add_visual(w.add_body(name='rotary_table', pos=[0, 0, preview.TABLE_Z]), s, 'rotary_table',
                     Path(__file__).resolve().parent / 'rotary_table.obj', [.12, .12, .13, 1])
  grow = getattr(cfg, 'ROTARY_MARGIN', .03)  # solid down to the bench: nothing may reach under the disc
  h = (ROTARY_H + grow) / 2
  w.add_geom(name='rotary_keep_out', type=CYL, pos=[*ROTARY_XY, preview.TABLE_Z + h],
             size=[ROTARY_R + grow, h, 0], rgba=[0, 0, 0, 0], group=4)
  w.add_geom(name='tabletop', type=BOX, pos=[-.09, 0, preview.TABLE_Z - .02], size=[.84, .405, .02],
             rgba=[0, 0, 0, 0])

  f = w.add_body(name='fixture', pos=[*cfg.FIXTURE_XY, preview.TABLE_Z])
  a, b, z = cfg.SHAFT_RADIUS + cfg.HOLE_CLEARANCE, cfg.FIXTURE_HALF, cfg.FIXTURE_HEIGHT / 2
  low = getattr(cfg, 'FIXTURE_FROM', 0.)  # the post may start above a mechanism
  for i, (x, y, sx, sy) in enumerate((((a + b) / 2, 0, (b - a) / 2, b), (-(a + b) / 2, 0, (b - a) / 2, b),
                                      (0, (a + b) / 2, a, (b - a) / 2), (0, -(a + b) / 2, a, (b - a) / 2))):
    f.add_geom(name=f'fixture{i}', type=BOX, pos=[x, y, z + low / 2], size=[sx, sy, z - low / 2],
                 rgba=[.3, .32, .36, 1])

  if hasattr(cfg, 'TARGET_XY'):
    p = w.add_body(name='target', pos=[*cfg.TARGET_XY, preview.TABLE_Z])
    p.add_geom(name='target', type=BOX, pos=[0, 0, z], size=[cfg.TARGET_HALF, cfg.TARGET_HALF, z],
               rgba=[.2, .5, .3, 1])

  arm = mujoco.MjSpec.from_file(str(preview.UR5))
  for mesh in arm.meshes:
    mesh.file = str(preview.UR5.parent / mesh.file)
  for q in arm.geoms:
    q.rgba = [.64, .71, .79, 1]
  for j, t in zip(ARM, TORQUE):
    joint = arm.joint(j)
    joint.armature, joint.damping = .1, np.array([1., 0, 0])
    kp = 8000 if t > 100 else 2500
    u = arm.add_actuator(name=j, target=j, trntype=mujoco.mjtTrn.mjTRN_JOINT)
    u.gaintype, u.biastype = mujoco.mjtGain.mjGAIN_FIXED, mujoco.mjtBias.mjBIAS_AFFINE
    u.gainprm[0] = kp
    u.biasprm[:3] = [0, -kp, -.08 * kp]
    u.forcelimited, u.forcerange = True, [-t, t]
  s.attach(arm, frame=w.add_frame(pos=preview.UR5_BASE), prefix='ur5_')

  hand = mujoco.MjSpec.from_file(str(preview.ORCA))
  for mesh in hand.meshes:
    mesh.file = str(preview.ORCA.parent / mesh.file)
  hand.delete(hand.geom('floor'))
  for light in list(hand.lights):
    hand.delete(light)
  mount = hand.body('right_mount')
  mount.pos = [0, 0, 0]
  mount.alt.type = mujoco.mjtOrientation.mjORIENTATION_QUAT
  mount.quat = [1, 0, 0, 0]
  tool, half = s.body('ur5_tool0'), math.radians(cfg.ADAPTER_YAW_DEG) / 2
  tool.add_geom(name='adapter', type=CYL, pos=[0, 0, cfg.ADAPTER_LENGTH / 2],
                size=[.042, cfg.ADAPTER_LENGTH / 2, 0], rgba=[.16, .17, .19, 1], contype=0, conaffinity=0)
  # Fingers (hand +y) point straight out of the flange (+z), then turn about it.
  out, turn, q = np.array([math.sqrt(.5), math.sqrt(.5), 0, 0]), np.array([math.cos(half), 0, 0, math.sin(half)]), np.zeros(4)
  mujoco.mju_mulQuat(q, turn, out)
  s.attach(hand, frame=tool.add_frame(pos=[0, 0, cfg.ADAPTER_LENGTH + cfg.FOREARM_BASE], quat=q), prefix='orca_')
  s.add_exclude(bodyname1='ur5_wrist_3_link', bodyname2='orca_right_forearm')
  s.add_exclude(bodyname1='ur5_base_link_inertia', bodyname2='ur5_shoulder_link')  # neighbours
  for body in s.bodies:  # the UR controller compensates its own and the payload's weight
    if body.name.startswith(('ur5_', 'orca_')):
      body.gravcomp = 1

  obj = w.add_body(name='object', pos=[*cfg.FIXTURE_XY, TOP - cfg.HANDLE_BOTTOM])
  obj.add_freejoint(name='object_free')
  g.add_object(s, obj, f'mesh:{cfg.OBJECT}')
  for q in obj.geoms:
    q.density, q.condim, q.priority, q.contype, q.conaffinity = 1000, 4, 1, 1, 1
    q.friction, q.rgba = [cfg.FRICTION, .005, .0001], [.95, .45, .1, 1]
  if hasattr(cfg, 'extra'):
    cfg.extra(s)
  k = cfg.MASS / s.compile().body('object').mass[0]
  for q in obj.geoms:
    q.density = 1000 * k
  return s


def smooth(x):
  return x * x * (3 - 2 * x)


class Cell:
  def __init__(self):
    self.spec = build()
    self.model = m = self.spec.compile()
    self.qarm = np.array([m.joint('ur5_' + j).qposadr[0] for j in ARM])
    self.varm = np.array([m.joint('ur5_' + j).dofadr[0] for j in ARM])
    self.uarm = np.array([m.actuator('ur5_' + j).id for j in ARM])
    self.joints = list(real.ROM_DEG)
    self.qhand = {j: m.joint(P + j).qposadr[0] for j in self.joints}
    self.uhand = {j: m.actuator(P + j + '_actuator').id for j in self.joints}
    name = [m.body(m.geom_bodyid[i]).name for i in range(m.ngeom)]
    kind = lambda n: ('arm' if n.startswith('ur5_') else 'hand' if n.startswith('orca_') else
                      'object' if n == 'object' else 'switch' if n.startswith('sw_') else 'world')
    self.kind = [kind(n) for n in name]
    self.mount = m.body('orca_right_mount').id
    self.home = np.radians(cfg.HOME_DEG)

  def command(self, d, arm, hand):
    d.ctrl[self.uarm] = arm
    for j, v in hand.items():
      d.ctrl[self.uhand[j]] = v

  def pose(self, d, arm, hand):
    d.qpos[self.qarm] = arm
    for j, v in hand.items():
      d.qpos[self.qhand[j]] = v

  def bad_contact(self, d, allow_object=.0):
    """Arm or hand touching anything it should not. Returns a short label or None."""
    for c in d.contact:
      k = {self.kind[c.geom1], self.kind[c.geom2]}
      if k == {'arm', 'hand'} or k == {'arm'} or ('world' in k and k & {'arm', 'hand'}) or k == {'arm', 'object'}:
        if c.dist < .0005:  # predicted contacts push slightly before they overlap
          m = self.model
          return f"{m.body(m.geom_bodyid[c.geom1]).name}/{m.geom(c.geom1).name} hits " \
                 f"{m.body(m.geom_bodyid[c.geom2]).name}/{m.geom(c.geom2).name}"
      if k == {'hand', 'object'} and -c.dist > allow_object:
        return 'hand hits object early'
    return None

  def mount_pose(self, d):
    return d.xpos[self.mount].copy(), d.xquat[self.mount].copy()

  def ik(self, d, pos, quat, seed, iters=120):
    m, q = self.model, np.array(seed, float)
    J, Jr, e, dq = np.zeros((3, m.nv)), np.zeros((3, m.nv)), np.zeros(6), np.zeros(4)
    for _ in range(iters):
      d.qpos[self.qarm] = q
      mujoco.mj_kinematics(m, d)
      mujoco.mj_comPos(m, d)
      p, r = self.mount_pose(d)
      e[:3] = pos - p
      inv = np.zeros(4)
      mujoco.mju_negQuat(inv, r)
      mujoco.mju_mulQuat(dq, quat, inv)
      mujoco.mju_quat2Vel(e[3:], dq, 1.)
      if np.linalg.norm(e[:3]) < 1e-5 and np.linalg.norm(e[3:]) < 1e-4:
        lo, hi = m.jnt_range[[m.joint('ur5_' + j).id for j in ARM]].T
        return q if np.all((q > lo) & (q < hi)) else None
      mujoco.mj_jacBody(m, d, J, Jr, self.mount)
      A = np.vstack([J, Jr])[:, self.varm]
      q = q + np.clip(A.T @ np.linalg.solve(A @ A.T + 1e-5 * np.eye(6), e), -.2, .2)
    return None

  # ---- running -------------------------------------------------------------
  def run(self, plan, error=None, seed_hand=None, on_step=None):
    """Open-loop run. `error` perturbs what a hard-coded run cannot see."""
    e = error or {}
    m = self.model
    if e:
      m = copy.copy(self.model)
      obj = [i for i, k in enumerate(self.kind) if k == 'object']
      m.geom_friction[obj, 0] = e.get('friction', cfg.FRICTION)
      m.body_mass[m.body('object').id] *= e.get('mass', 1.)
      m.body_inertia[m.body('object').id] *= e.get('mass', 1.)
      for u in self.uhand.values():
        m.actuator_forcerange[u] *= e.get('strength', 1.)
      m.body_pos[m.body('fixture').id][:2] += e.get('shift', (0, 0))
      if hasattr(cfg, 'TARGET_XY'):
        m.body_pos[m.body('target').id][:2] += e.get('target', (0, 0))
      for n in getattr(cfg, 'WITH_FIXTURE', ()):
        m.body_pos[m.body(n).id][:2] += e.get('shift', (0, 0))
      if hasattr(cfg, 'CUTTER_XY'):
        m.body_pos[m.body('cutter').id][:2] += e.get('target', (0, 0))
      if hasattr(cfg, 'PANEL_XY'):
        m.body_pos[m.body('panel').id] += e.get('panel', (0, 0, 0))
    d = mujoco.MjData(m)
    off_hand, off_arm = e.get('hand', {}), np.array(e.get('arm', np.zeros(6)))
    H = {k: {j: v + off_hand.get(j, 0) for j, v in q.items()} for k, q in plan['hand'].items()}
    d.joint('object_free').qpos[:2] += e.get('shift', (0, 0))
    for j, v in plan.get('init', {}).items():
      d.joint(j).qpos[0] = v
    if 'object_quat' in plan:
      d.joint('object_free').qpos[3:] = plan['object_quat']
    self.pose(d, np.array(plan['arm']['reach'][0]) + off_arm, H['pregrasp'])
    self.command(d, np.array(plan['arm']['reach'][0]) + off_arm, H['pregrasp'])
    mujoco.mj_forward(m, d)
    o = d.joint('object_free')
    out = dict(ok=False, why='', lift_mm=0., slip_mm=0., tilt_deg=0., peak_speed=0.,
               peak_arm_torque=0., phase='', **self.extra)
    seen = {}
    for name, n, cmds in commands(plan, m.opt.timestep):
      for i, (q, hand) in enumerate(cmds):
        self.command(d, q + off_arm, {j: v + off_hand.get(j, 0) for j, v in hand.items()})
        mujoco.mj_step(m, d)
        if on_step:
          on_step(d, name)
        if i % 5 == 0:
          out['peak_speed'] = max(out['peak_speed'], float(np.abs(d.qvel[self.varm]).max()))
          out['peak_arm_torque'] = max(out['peak_arm_torque'],
                                       float(np.max(np.abs(d.actuator_force[self.uarm]) / TORQUE)))
          bad = None if name == 'settle' else self.bad_contact(d, allow_object=.01)
          if bad:
            return {**out, 'why': bad, 'phase': name}
      if not np.isfinite(d.qpos).all() or d.warning[mujoco.mjtWarning.mjWARN_BADQACC].number:
        return {**out, 'why': 'unstable', 'phase': name}
      why = self.check(name, d, out, seen)
      if why:
        return {**out, 'why': why, 'phase': name}
    why = self.finish(d, out)
    return {**out, 'ok': not why, 'why': why, 'phase': 'done' if not why else name}

  # ---- what counts as success (other tasks override these) -------------------
  def in_hand(self, d):
    o = d.joint('object_free')
    ip, iq, p, q = np.zeros(3), np.zeros(4), np.zeros(3), np.zeros(4)
    mujoco.mju_negPose(ip, iq, *self.mount_pose(d))
    mujoco.mju_mulPose(p, q, ip, iq, o.qpos[:3].copy(), o.qpos[3:].copy())
    return p, q

  held_phases, extra = ('lift', 'hold'), {}

  def check(self, name, d, out, seen):
    """After each phase: why the run has failed, or an empty string."""
    z = float(d.joint('object_free').qpos[2])
    if name == 'settle':
      seen['z0'] = z
    if name == 'squeeze':
      seen['grip'] = self.in_hand(d)
    if name in self.held_phases:
      (p, q), (p0, q0) = self.in_hand(d), seen['grip']
      out['slip_mm'] = float(np.linalg.norm(p - p0) * 1000)
      out['tilt_deg'] = math.degrees(2 * math.acos(min(1., abs(float(np.dot(q, q0))))))
      out['lift_mm'] = max(out['lift_mm'], (z - seen['z0']) * 1000)
      if name != 'lower' and (z - seen['z0']) * 1000 < 1000 * cfg.LIFT - 30:
        return 'not lifted'
      if out['slip_mm'] > 15:
        return 'slips'
      if out['tilt_deg'] > 20:
        return 'turns in the hand'
    return ''

  def touching(self, d):
    return ({self.kind[c.geom1] for c in d.contact if self.kind[c.geom2] == 'object'} |
            {self.kind[c.geom2] for c in d.contact if self.kind[c.geom1] == 'object'})

  def finish(self, d, out):
    on = self.touching(d)
    return '' if on == {'hand'} else f'ends touching {on}'

  def errors(self, i, seed):
    """One random set of real-world errors (one sigma; assumptions, replace when measured)."""
    r = np.random.default_rng([seed, i])
    return dict(hand={j: r.normal(0, math.radians(2)) for j in self.joints},
                arm=r.normal(0, math.radians(.1), 6).tolist(), shift=r.normal(0, .002, 2).tolist(),
                strength=(1, .75, .5)[i % 3], friction=cfg.FRICTION * (1, .8, .6)[i // 3 % 3],
                mass=float(r.uniform(.8, 1.2)), target=r.normal(0, .002, 2).tolist(),
                panel=(r.normal(0, 1, 3) * (.002, .002, .0005)).tolist())

  def stress(self, plan, n, seed):
    from concurrent.futures import ThreadPoolExecutor
    import os
    with ThreadPoolExecutor(os.cpu_count()) as ex:
      return list(ex.map(lambda i: self.run(plan, self.errors(i, seed)), range(n)))


def seconds(path):
  q = np.array(path)
  # 1.5 is the peak-to-mean speed of the smoothstep profile.
  return max(.5, 1.5 * float(np.max(np.sum(np.abs(np.diff(q, axis=0)), axis=0))) / cfg.MAX_SPEED)


def timeline(plan):
  """(name, seconds, arm path, hand pose at start, hand pose at end)"""
  a = plan['arm']
  if 'phases' in plan:  # (name, arm path, hand at start, hand at end, shortest time)
    return [(n, max(t, seconds(a[p])) if len(a[p]) > 1 else t, a[p], h0, h1)
            for n, p, h0, h1, t in plan['phases']]
  end = [a['approach'][-1]]
  return [('settle', .5, [a['reach'][0]], 'pregrasp', 'pregrasp'),
          ('reach', seconds(a['reach']), a['reach'], 'pregrasp', 'pregrasp'),
          ('approach', seconds(a['approach']) + .5, a['approach'], 'pregrasp', 'pregrasp'),
          ('pause', .3, end, 'pregrasp', 'pregrasp'),
          ('close', 1., end, 'pregrasp', 'close'),
          ('squeeze', .5, end, 'close', 'squeeze'),
          ('settle_grip', .3, end, 'squeeze', 'squeeze'),
          ('lift', seconds(a['lift']) + .5, a['lift'], 'squeeze', 'squeeze'),
          ('hold', cfg.HOLD_SECONDS, [a['lift'][-1]], 'squeeze', 'squeeze')]


def commands(plan, dt):
  """(phase, steps, iterator of (arm angles, hand angles)), one per simulation step."""
  for name, secs, path, h0, h1 in timeline(plan):
    n, Q, a, b = max(1, round(secs / dt)), np.array(path), plan['hand'][h0], plan['hand'][h1]

    def steps(n=n, Q=Q, a=a, b=b):
      for i in range(n):
        at = (smooth((i + 1) / n) if len(Q) > 1 else 0.) * (len(Q) - 1)
        lo = min(int(at), max(len(Q) - 2, 0))
        y = (i + 1) / n
        yield (Q[lo] + (Q[min(lo + 1, len(Q) - 1)] - Q[lo]) * (at - lo),
               {j: a[j] + (b[j] - a[j]) * y for j in a})
    yield name, n, steps()


def load_plan():
  with open(cfg.HERE / 'plan.json', encoding='utf8') as f:
    return json.load(f)


def export(plan, result, rate):
  """Angles for both robots. Refuses anything that did not survive the stress test."""
  if not result['ok'] or rate < .8:
    raise ValueError(f"not exported: nominal ok={result['ok']}, stress success {rate:.0%} (80% needed)")
  return {'simulation_only': 'never run on hardware; placeholder object, adapter and layout',
          'stress_success': rate,
          'hand_deg': {k: real.to_real(q) for k, q in plan['hand'].items()},
          'arm_joint_names': list(ARM),
          'sequence': [dict(name=n, seconds=round(t, 3), hand_from=a, hand_to=b,
                            arm_rad=[list(map(float, q)) for q in p]) for n, t, p, a, b in timeline(plan)]}
