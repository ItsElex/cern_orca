"""Rotary-table bottle experiment using the UR5 and existing ORCA cap controller."""
import math
from pathlib import Path
import sys

import mujoco
import numpy as np

from simulation import bench
from simulation import planner

SOURCE = Path(__file__).resolve().parents[1] / 'vendor' / 'orca-hand-bottle-cap'
sys.path.insert(0, str(SOURCE))
import bottle_controller as control
import bottle_scene as source

G = mujoco.mjtGeom
ROTARY_XY = bench.cell.ROTARY_XY
TABLE_Z = bench.T + bench.cell.ROTARY_H + .060
CENTER = np.array([*ROTARY_XY, TABLE_Z])
# The source hand's mount XML rotation composes with the carriage frame.
HANDSHAKE = np.array([.50000092, -.49999908, .50000092, .49999908])
CARRIAGE_ORIGIN = np.array([.180, .048, .068])


def add(spec):
  visual = spec.add_default('bottle_visual', None)
  visual.geom.group = 2
  visual.geom.mass = 0.
  visual.geom.contype = visual.geom.conaffinity = 0
  contact = spec.add_default('bottle_collision', None)
  contact.geom.group = 3
  materials = {
      'mat_brushed_alu': ([.82, .85, .89, 1], .82),
      'mat_neck_steel': ([.62, .66, .72, 1], .8),
      'mat_stainless': ([.92, .94, .96, 1], .86),
      'mat_mouth_void': ([.03, .04, .05, 1], 0),
      'mat_canister_body': ([.16, .21, .29, 1], .48),
      'mat_cap_dark': ([.14, .17, .22, 1], .22),
      'mat_dark_rubber': ([.10, .11, .13, 1], 0),
      'mat_dark_steel': ([.15, .18, .22, 1], .78),
      'mat_cern_orange': ([.99, .44, .05, 1], .12),
      'mat_cern_blue': ([.10, .50, .95, 1], .12),
      'mat_gold_accent': ([.95, .76, .18, 1], .88),
      'mat_white_tick': ([.94, .96, .98, 1], .05),
  }
  for name, (rgba, metallic) in materials.items():
    spec.add_material(name=name, rgba=rgba, metallic=metallic, roughness=.38)
  source._add_cern_canister_and_cap(spec, visual, contact)
  # The source adds hinge limits in radians. The workshop spec may use degrees.
  if spec.compiler.degree:
    hinge = spec.joint('cap_hinge')
    hinge.range = np.degrees(hinge.range)
  for name in ('workbench_pad', 'canister_body', 'cap_body'):
    spec.body(name).pos[:] += CENTER
  # Recess the cup so the recorded bottle base stays at TABLE_Z.
  for name in ('pad_ring_outer', 'pad_ring_inner'):
    spec.delete(spec.geom(name))
  spec.worldbody.add_geom(name='bottle_rotary_support', type=G.mjGEOM_CYLINDER,
                          pos=[*ROTARY_XY, TABLE_Z - .03125], size=[.031, .02875, 0],
                          rgba=[.20, .26, .30, 1], friction=[.8, .01, .001], condim=4)
  cup = spec.worldbody.add_body(name='bottle_guide', pos=[*ROTARY_XY, TABLE_Z - .0025])
  path = Path(__file__).resolve().parents[1] / 'fabrication/bottle_kit/04_bottle_guide_cup.stl'
  spec.add_mesh(name='guide_print', file=str(path), scale=[.001] * 3)
  cup.add_geom(visual, type=G.mjGEOM_MESH, meshname='guide_print', material='mat_cern_blue')
  cup.add_geom(contact, name='cup_col_floor', type=G.mjGEOM_CYLINDER,
               pos=[0, 0, .00125], size=[.0345, .00125, 0], priority=1,
               friction=[.50, .005, .0005], condim=4, solref=[.004, 1.])
  # Sweep each convex section of guide_cup() separately to keep the bore open.
  step = math.tau / 24
  for part, profile in (('wall', [(25.95, 2.5), (34.5, 2.5), (34.5, 8.5), (25.95, 8.5)]),
                        ('flare', [(25.95, 8.5), (34.5, 8.5), (34.5, 13.2),
                                   (33.7, 14.), (31.5, 14.)])):
    vertices = [[r * math.cos(a), r * math.sin(a), z] for r, z in profile for a in (0., step)]
    mesh = 'guide_' + part
    spec.add_mesh(name=mesh, uservert=np.ravel(vertices) * .001)
    for i in range(24):
      a = i * step / 2
      cup.add_geom(contact, name=f'cup_col_{part}_{i}', type=G.mjGEOM_MESH, meshname=mesh,
                   quat=[math.cos(a), 0, 0, math.sin(a)], priority=1,
                   friction=[.30, .005, .0005], solref=[.004, 1.])


class Cell(bench.Cell):
  def __init__(self):
    super().__init__()
    add(self.spec)
    self.model = self.spec.compile()
    names = [self.model.body(i).name for i in self.model.geom_bodyid]
    self.kind = [
        'bottle' if n in ('canister_body', 'cap_body') else
        'arm' if n.startswith('ur5_') else 'hand' if n.startswith('orca_') else
        'object' if n in ('object', 'object_bit') else
        'switch' if n.startswith('sw_') else 'world'
        for n in names
    ]


class Controller(control.BottleCapController):
  """Translate the source controller's wrist commands into UR5 IK targets."""
  def __init__(self, cell, data, on_event=None):
    super().__init__(cell.model, data, on_event=on_event)
    self.cell = cell
    self.scratch = mujoco.MjData(self.m)
    self.arm = cell.home.copy()
    self.last_mount = None
    self.requested_mount = None
    self.failure = ''
    self.yaw, self.arm = self._find_start()

  def mount_target(self, cmd, yaw):
    q = np.array(bench.yawed(yaw))
    t = CARRIAGE_ORIGIN + [cmd[name] for name in control.WRIST_J[:3]]
    pos, rot = np.zeros(3), np.zeros(4)
    mujoco.mju_rotVecQuat(pos, t, q)
    for name, axis in zip(control.WRIST_J[3:], np.eye(3)[::-1]):
      turn = np.zeros(4)
      mujoco.mju_axisAngle2Quat(turn, axis, cmd[name])
      mujoco.mju_mulQuat(q, q.copy(), turn)
    mujoco.mju_mulQuat(rot, q, HANDSHAKE)
    return CENTER + pos, rot

  def _find_start(self):
    prep = dict(self.cmd, hand_tx=-.016, hand_ty=-.012, hand_tz=-.014)
    raised = dict(prep, hand_tz=.096)
    hand = self.hand_targets(self.cmd)
    rng = np.random.default_rng(12)
    rejected = set()
    for yaw in (0, 45, -45, 90, -90, 135, -135, 180):
      start = self.mount_target(self.cmd, yaw)
      approach = self.mount_target(prep, yaw)
      lift = self.mount_target(raised, yaw)
      for seed in (self.cell.home, *(planner.elbow_up(rng) for _ in range(20))):
        q = self.cell.ik(self.scratch, *start, seed)
        if q is None:
          continue
        path = planner.follow(self.cell, self.scratch, q,
                              planner.line(start[0], approach[0], start[1], 9)
                              + planner.line(approach[0], lift[0], lift[1], 9))
        if path is not None:
          transit = np.linspace(self.cell.home, q, 40)
          collision = planner.free(self.cell, self.scratch, [*transit, *path], hand, 0)
          if not collision:
            return yaw, q
          rejected.add(collision)
    raise RuntimeError('No clear UR5 approach to the bottle: ' + ', '.join(sorted(rejected)))

  @staticmethod
  def hand_targets(cmd):
    return {name.removeprefix('orca_right_'): value for name, value in cmd.items()
            if name.startswith('orca_right_')}

  def _q(self, name):
    if name in control.WRIST_J:
      return self.cmd[name]
    return super()._q(name)

  def _apply_targets(self, targets):
    key = tuple(targets[name] for name in control.WRIST_J)
    if self.last_mount != key:
      self.requested_mount = self.mount_target(targets, self.yaw)
      arm = self.cell.ik(self.scratch, *self.requested_mount, self.arm, iters=35)
      if arm is None or np.max(np.abs(arm-self.arm)) > .10:
        self.failure = 'UR5 inverse kinematics did not follow the wrist target'
        return
      self.arm = arm
      self.last_mount = key
    self.cell.command(self.d, self.arm, self.hand_targets(targets))

  def _detach_lift_and_replace_cap(self, base_hold):
    if self.cap_deg() < source.UNSCREW_TARGET_DEG:
      self.failure = 'Cap stopped before it cleared the threads'
      return
    yield from super()._detach_lift_and_replace_cap(base_hold)

  def _set_down_upright(self, p_wide):
    """Level wrist, center dead-center over stand, seat base flush on puck, then open & retract."""
    self.wrist_locked = False
    leveled = dict(p_wide)
    leveled['hand_pitch'] = +0.06
    yield from self._seg('Final: Leveling wrist above stand', leveled, 0.25)
    err_world = np.array([
        ROTARY_XY[0] - float(self.d.xpos[self.can_bid, 0]),
        ROTARY_XY[1] - float(self.d.xpos[self.can_bid, 1]),
        0.0,
    ])
    q_inv = np.zeros(4)
    mujoco.mju_negQuat(q_inv, np.array(bench.yawed(self.yaw)))
    delta_local = np.zeros(3)
    mujoco.mju_rotVecQuat(delta_local, err_world, q_inv)
    centered = dict(leveled)
    centered['hand_tx'] += float(np.clip(delta_local[0], -0.035, 0.035))
    centered['hand_ty'] += float(np.clip(delta_local[1], -0.035, 0.035))
    yield from self._seg('Final: Centering sealed bottle over stand', centered, 0.35)

    # Lower gently until the bottle base is actually seated flush on the stand (z ~= TABLE_Z)!
    put_down = dict(centered)
    put_down['hand_tz'] = -0.006
    yield from self._seg('Final: Setting sealed bottle gently back onto workbench', put_down, 0.70)
    z_gap = max(0.0, float(self.d.xpos[self.can_bid, 2] - TABLE_Z))
    put_down2 = dict(put_down)
    put_down2['hand_tz'] = put_down['hand_tz'] - min(0.028, z_gap + 0.002)
    yield from self._seg('Final: Seating bottle base flat on stand', put_down2, 0.40)

    open_pip = dict(put_down2)
    open_pip.update({
        'orca_right_middle_pip': 0.05,
        'orca_right_ring_pip': 0.05,
        'orca_right_pinky_pip': 0.05,
    })
    yield from self._seg('Final: Un-curling fingertips off bottle', open_pip, 0.30)
    open_fingers = dict(open_pip)
    open_fingers.update({
        'orca_right_middle_mcp': -0.35, 'orca_right_middle_pip': -0.10,
        'orca_right_ring_mcp': -0.35, 'orca_right_ring_pip': -0.10,
        'orca_right_pinky_mcp': -0.35, 'orca_right_pinky_pip': -0.10,
    })
    yield from self._seg('Final: Opening palm cleanly off upright bottle', open_fingers, 0.35)
    rel = dict(open_fingers)
    rel['hand_ty'] = +0.090
    rel['hand_tz'] = +0.002
    rel['hand_pitch'] = 0.0
    yield from self._seg('Final: Retracting hand clear of sealed bottle', rel, 0.55)
    yield from self._seg('Settled upright on stand', rel, 0.45)
    self.on_event('6_done')


def cap_transition(m, d, event):
  """Apply the bottle controller's clearance and reseating checks at phase boundaries."""
  weld = m.equality('cap_thread_weld').id
  if event == 'release':
    turn = math.degrees(d.joint('cap_hinge').qpos[0])
    if turn >= source.UNSCREW_TARGET_DEG:
      d.eq_active[weld] = 0
      return 'Detached'
    return f'Release failed ({turn:.1f}° of {source.UNSCREW_TARGET_DEG:.0f}°)'
  if event == 'seat' and not d.eq_active[weld]:
    can = d.body('canister_body').xmat.reshape(3, 3)
    cap = d.body('cap_body')
    cap_mat = cap.xmat.reshape(3, 3)
    offset = can.T @ (cap.xpos - d.site('neck_top_site').xpos)
    cosine = np.dot(can[:, 2], cap_mat[:, 2])
    # Strict physical lead-in tolerances: cap must sit squarely on top of neck (no snap-cheating)
    if (np.linalg.norm(offset[:2]) < .003 and .006 <= offset[2] <= .011
        and cosine > math.cos(math.radians(8))):
      # Sync the massless thread carrier to the cap's actual yaw so engaging the thread
      # does not snap/twist the cap in mid-air.
      rel = can.T @ cap_mat
      actual_yaw = math.atan2(float(rel[1, 0]), float(rel[0, 0]))
      hinge = d.joint('cap_hinge')
      slide = d.joint('cap_slide')
      h0 = float(hinge.qpos[0])
      delta_yaw = math.atan2(math.sin(actual_yaw - h0), math.cos(actual_yaw - h0))
      lo, hi = m.jnt_range[m.joint('cap_hinge').id]
      h_sync = float(np.clip(h0 + delta_yaw, lo, hi))
      hinge.qpos[0] = h_sync
      slide.qpos[0] = h_sync * (source.CAP_PITCH_M_PER_REV / math.tau)
      hinge.qvel[0] = 0.0
      slide.qvel[0] = 0.0
      mujoco.mj_kinematics(m, d)
      d.eq_active[weld] = 1
      return 'Reseated'
    return 'Missed seat'


def reset_workpiece(m, d):
  for name in ('canister_free', 'cap_free', 'cap_slide', 'cap_hinge'):
    joint = m.joint(name)
    q, v = joint.qposadr[0], joint.dofadr[0]
    nq, nv = (7, 6) if name.endswith('_free') else (1, 1)
    d.qpos[q:q + nq] = m.qpos0[q:q + nq]
    d.qvel[v:v + nv] = 0.
  d.eq_active[m.equality('cap_thread_weld').id] = 1
  mujoco.mj_forward(m, d)


def job_commands(cell, data, initial_hand, on_event=None):
  """Approach from the workshop home pose, manipulate, then return home."""
  ctl = Controller(cell, data, on_event=on_event)
  dt = cell.model.opt.timestep

  def transition(phase, q0, q1, h0, h1, seconds):
    steps = round(seconds / dt)
    for i in range(steps):
      u = bench.cell.smooth((i + 1) / steps)
      yield phase, i, q0 + u * (q1 - q0), {j: h0[j] + u * (h1[j] - h0[j]) for j in h1}

  ready_hand = ctl.hand_targets(ctl.cmd)
  yield from transition('Opening for the bottle', cell.home, cell.home, initial_hand, ready_hand, .45)
  arrival_seconds = max(1.8, 1.15 * np.abs(ctl.arm - cell.home).max() / .9)
  yield from transition('Approaching the rotary table', cell.home, ctl.arm, ready_hand,
                        ready_hand, arrival_seconds)
  for i in range(round(90. / dt)):
    ctl.step()
    if ctl.failure:
      raise RuntimeError(ctl.failure)
    if ctl.finished:
      if not ctl.succeeded:
        raise RuntimeError(ctl.phase_label)
      break
    yield ctl.phase_label, i, ctl.arm.copy(), {j: data.ctrl[u] for j, u in cell.uhand.items()}
  else:
    raise RuntimeError('Bottle task timed out')
  finish = ctl.hand_targets(ctl.cmd)
  scratch = ctl.scratch
  scratch.qpos[:] = data.qpos
  route = np.linspace(ctl.arm, cell.home, 50)
  collision = planner.free(cell, scratch, route, finish, 0)
  if collision:
    raise RuntimeError('Bottle return path: ' + collision)
  return_seconds = max(1.8, 1.15 * np.abs(ctl.arm - cell.home).max() / .9)
  yield from transition('Returning to home', ctl.arm, cell.home, finish, finish, return_seconds)


def closeup():
  return CENTER + [0., 0., .13], .43, 85., -24.


def replay(cell=None, on_step=None):
  cell = cell or Cell()
  m = cell.model
  d = mujoco.MjData(m)
  ctl = Controller(cell, d, on_event=lambda tag: print(tag, ctl.cap_deg(),
                                                        ctl.cap_sep_mm(),ctl.canister_z_mm()-TABLE_Z*1000, flush=True))
  hand = ctl.hand_targets(ctl.cmd)
  cell.pose(d, ctl.arm, hand)
  cell.command(d, ctl.arm, hand)
  mujoco.mj_forward(m, d)
  while not ctl.finished and not ctl.failure:
    ctl.step()
    mujoco.mj_step(m, d)
    collision = cell.step_failure(d, ctl.phase_label, check_contacts=True)
    if collision:
      ctl.failure = collision
    if on_step is not None:
      on_step(m, d, ctl)
  print(ctl.phase_label, ctl.failure)
  return ctl.succeeded and not ctl.failure


if __name__ == '__main__':
  raise SystemExit(0 if replay() else 1)

