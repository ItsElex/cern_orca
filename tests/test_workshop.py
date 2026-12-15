"""Run from the root with python -B -m unittest tests.test_workshop."""
import copy
import json
import math
import unittest

import mujoco
import numpy as np

import config as cfg
from simulation import bench
import cell
from simulation import finger_screw
from simulation import planner
import real


class Models(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    cls.c = bench.Cell()

  def fresh(self, settle=.6):
    m = cell.copy.copy(self.c.model)
    d = mujoco.MjData(m)
    self.c.pose(d, self.c.home, {})
    self.c.command(d, self.c.home, {})
    mujoco.mj_step(m, d, round(settle / m.opt.timestep))
    return m, d

  def hold_cutter(self, m, d, below=cfg.WIRE_BELOW):
    """Put the cutters at the wire by hand, held by a stiff spring on half A."""
    w = d.body('wire')
    a, v = m.joint('cutter_free').qposadr[0], m.joint('cutter_free').dofadr[0]
    target = w.xpos + [0, 0, cfg.PIVOT_Z - cfg.PLATE[2] + below - cfg.WIRE_BELOW]  # lower by the same amount as `below` is smaller
    d.qpos[a:a + 3], d.qpos[a + 3:a + 7] = target, bench.standing(cfg.WIRE_YAW_DEG)
    mujoco.mj_forward(m, d)

    def step(torque):
      d.qfrc_applied[:] = 0
      d.qfrc_applied[v:v + 3] = 4000 * (target - d.qpos[a:a + 3]) - 30 * d.qvel[v:v + 3]
      d.qfrc_applied[v + 3:v + 6] = -.01 * d.qvel[v + 3:v + 6]
      d.qfrc_applied[m.joint('cutter').dofadr[0]] = -torque
      mujoco.mj_step(m, d)
      return bench.update(m, d)
    return step

  def test_finger_strength_is_the_published_one(self):
    m = self.c.model
    for u in self.c.uhand.values():
      self.assertEqual(tuple(m.actuator_forcerange[u]), (-1, 1))
      self.assertEqual(m.actuator_gainprm[u, 0], 2)

  def test_only_the_wire_and_the_thread_are_constrained(self):
    m = self.c.model
    self.assertEqual({m.equality(i).name for i in range(m.neq)}, {'wire_a', 'wire_b', 'thread'})
    self.assertEqual(m.nmocap, 0)

  def test_tools_stand_still_in_their_holders(self):
    m, d = self.fresh(2.)
    self.assertTrue(self.c.stands(m, d, 'sw_cutter', 'cutter_free'))
    self.assertTrue(self.c.stands(m, d, 'object', 'object_free'))
    self.assertLess(np.abs(d.qvel).max(), .2)

  def test_cutters_spring_open(self):
    m, d = self.fresh()
    d.joint('cutter').qpos[0] = 0
    mujoco.mj_step(m, d, 800)
    self.assertGreater(float(d.joint('cutter').qpos[0]), .8 * bench.OPEN)

  def test_wire_needs_the_stated_blade_force(self):
    need = cfg.WIRE_FORCE * cfg.WIRE_BELOW
    for f, cut in ((.5, False), (.8, False), (1.4, True)):
      m, d = self.fresh()
      step, done = self.hold_cutter(m, d), False
      for i in range(1500):
        done = step(min(1., i / 800) * (f * need + cfg.SPRING_CLOSED))
      self.assertEqual(done, cut, (f, bench.blade_force(m, d)))

  def test_cutting_beside_the_wire_does_nothing(self):
    m, d = self.fresh()
    step, done = self.hold_cutter(m, d, below=.075), False
    for i in range(1500):
      done = step(min(1., i / 800) * 1.)
    self.assertFalse(done)

  def test_cut_wire_stays_cut_and_springs_apart(self):
    m, d = self.fresh()
    d.eq_active[[m.equality('wire_a').id, m.equality('wire_b').id]] = 0
    mujoco.mj_step(m, d, 600)
    self.assertTrue(bench.update(m, d))
    self.assertGreater(float(d.joint('wire_a').qpos[0] + d.joint('wire_b').qpos[0]), .004)

  def test_bolt_needs_the_stated_torque_and_follows_its_thread(self):
    for f, turns in ((.8, False), (1.5, True)):
      m, d = self.fresh(.1)
      d.qfrc_applied[m.joint('sw_screw').dofadr[0]] = f * cfg.SCREW_TORQUE
      while d.time < 1.5 and d.joint('sw_screw').qpos[0] < math.radians(360):
        mujoco.mj_step(m, d)
      turn = float(d.joint('sw_screw').qpos[0])
      self.assertEqual(turn > math.radians(180), turns, f)
      self.assertAlmostEqual(float(d.joint('bolt_z').qpos[0]), -cfg.PITCH * turn / 2 / math.pi, delta=1e-4)

  def test_driver_dropped_into_the_guide_drives_the_bolt(self):
    """From any relative angle: it finds the hexagon, engages and turns the bolt."""
    for deg in (0, 15, 30, 45):
      m, d = self.fresh(.1)
      a, v = m.joint('object_free').qposadr[0], m.joint('object_free').dofadr[0]
      d.qpos[a:a + 3] = [*cfg.BOLT_XY, bench.T + cfg.BLOCK_TOP + .0016 + cfg.PROUD + .022]
      d.qpos[a + 3:a + 7] = bench.yawed(deg)
      d.qvel[:] = 0
      mujoco.mj_step(m, d, 400)
      for _ in range(3000):
        d.qfrc_applied[v + 5] = -2 * cfg.SCREW_TORQUE if d.qvel[v + 5] > -6 else 0
        bench.update(m, d)
        mujoco.mj_step(m, d)
        if d.joint('sw_screw').qpos[0] > 2:
          break
      self.assertGreater(float(d.joint('sw_screw').qpos[0]), 1.9, deg)

  def test_ratchet_turns_the_bit_forwards_only(self):
    for sign, drives in ((-1, True), (1, False)):  # -z is forwards
      m, d = self.fresh(.1)
      a, v = m.joint('object_free').qposadr[0], m.joint('object_free').dofadr[0]
      d.qpos[a:a + 3] = [*cfg.BOLT_XY, bench.T + cfg.BLOCK_TOP + .0016 + cfg.PROUD + .022]
      mujoco.mj_step(m, d, 400)
      for _ in range(1500):
        d.qfrc_applied[v + 5] = sign * 2 * cfg.SCREW_TORQUE if abs(d.qvel[v + 5]) < 6 else 0
        bench.update(m, d)
        mujoco.mj_step(m, d)
      self.assertEqual(float(d.joint('sw_screw').qpos[0]) > 1, drives, sign)
      self.assertGreater(abs(float(d.joint('object_free').qpos[6])), .1, 'the handle turns either way')

  def test_driver_beside_the_bolt_turns_nothing(self):
    m, d = self.fresh()
    v = m.joint('object_free').dofadr[0]
    for _ in range(1500):  # spinning in its rack
      d.qfrc_applied[v + 5] = -.05 if d.qvel[v + 5] > -6 else 0
      mujoco.mj_step(m, d)
    self.assertLess(abs(float(d.joint('sw_screw').qpos[0])), .01)

  def test_layout_is_clear_of_the_rotary_table_and_the_channel_fixtures(self):
    lo, hi = np.subtract(cfg.PLATE_XY, cfg.PLATE[:2]), np.add(cfg.PLATE_XY, cfg.PLATE[:2])
    near = np.clip(cell.ROTARY_XY, lo, hi)
    self.assertGreater(np.linalg.norm(near - cell.ROTARY_XY), cell.ROTARY_R + .03)
    self.assertLess(hi[1], .17)
    self.assertLessEqual(hi[0], .6247)  # fully inside the slotted bench planks (bench edge is .7047)


class Tasks(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    f = cfg.PLANS / 'tasks.json'
    if not f.exists():
      raise unittest.SkipTest('run plan_workshop.py first')
    cls.c, cls.tasks = bench.Cell(), json.loads(f.read_text())
    cls.tasks['screw'] = finger_screw.make_plan(cls.tasks['screw'])

  def test_both_tasks_work(self):
    self.assertEqual(set(self.tasks), {'cut', 'screw'})
    for n, t in self.tasks.items():
      arm_targets, arm_positions = [], []
      def record(m, d, phase):
        if finger_screw.arm_held(phase):
          arm_targets.append(d.ctrl[self.c.uarm].copy())
          arm_positions.append(d.qpos[self.c.qarm].copy())
      r = self.c.run(t, on_step=record if n == 'screw' else None)
      self.assertTrue(r['ok'], (n, r))
      if n == 'screw':
        self.assertGreaterEqual(r['turn_deg'], cfg.SCREW_GOAL_DEG)
        self.assertEqual(float(np.ptp(arm_targets, axis=0).max()), 0.)
        self.assertLess(float(np.degrees(np.ptp(arm_positions, axis=0)).max()), .15)

  def test_misaligned_driver_stops_before_release(self):
    c = copy.copy(self.c)
    c.goal = 'screw'
    m, d = c.model, mujoco.MjData(c.model)
    d.joint('object_free').qpos[0] += .025
    self.assertIn('driver outside rack before release', c.check('place', m, d, {}))

  def test_without_a_grip_nothing_is_picked_up(self):
    for n in ('cut', 'screw'):
      t = copy.deepcopy(self.tasks[n])
      for k in t['hand']:
        t['hand'][k] = t['hand']['pregrasp']
      self.assertFalse(self.c.run(t)['ok'])

  def test_holding_without_squeezing_does_not_cut(self):
    t = copy.deepcopy(self.tasks['cut'])
    t['hand']['squeeze'] = t['hand']['hold']
    r = self.c.run(t)
    self.assertEqual(r['why'], 'wire not cut', r)

  def test_tough_wire_is_not_cut(self):
    old = cfg.WIRE_FORCE
    cfg.WIRE_FORCE = 10 * old
    try:
      self.assertFalse(self.c.run(self.tasks['cut'])['ok'])
    finally:
      cfg.WIRE_FORCE = old

  def test_not_turning_does_not_drive(self):
    t = copy.deepcopy(self.tasks['screw'])
    t['hand']['ratchet_turn'] = t['hand']['squeeze']
    r = self.c.run(t)
    self.assertEqual(r['phase'], 'driven', r)
    self.assertLess(abs(r['turn_deg']), 2., r)

  def test_stuck_bolt_fails(self):
    c = bench.Cell()
    c.model.dof_frictionloss[c.model.joint('sw_screw').dofadr[0]] = 5.
    self.assertFalse(c.run(self.tasks['screw'])['ok'])

  def test_missing_parts_fail(self):
    for n, k in (('cut', 'cradle'), ('cut', 'wire'), ('screw', 'shift'), ('screw', 'bolt')):
      e = dict(friction=cfg.FRICTION, mass=1., strength=1., **{k: (.06, .03)})
      self.assertFalse(self.c.run(self.tasks[n], e)['ok'], k)

  def test_paths_are_calm_and_start_and_end_at_home(self):
    for n, t in self.tasks.items():
      r = planner.measure(self.c, t)
      self.assertLess(r['swing_deg'], cfg.MAX_SWING_DEG, n)
      self.assertLess(r['above_table_m'], cfg.MAX_HEIGHT, n)
      self.assertLess(r['speed_m_s'], cfg.MAX_POINT_SPEED, n)
      for q in (t['arm'][t['phases'][0][1]][0], t['arm'][t['phases'][-1][1]][-1]):
        self.assertLess(np.abs(np.array(q) - self.c.home).max(), 1e-6)

  def test_commands_are_inside_the_real_limits(self):
    for n, t in self.tasks.items():
      for q in t['hand'].values():
        for j, v in real.to_real(q).items():
          self.assertTrue(real.ROM_DEG[j][0] <= v <= real.ROM_DEG[j][1], (n, j, v))


if __name__ == '__main__':
  unittest.main(verbosity=2)
