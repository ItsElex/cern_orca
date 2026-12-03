"""Run: python -B test_grasp.py --hand <scene_right.xml>"""
import argparse, copy, sys, unittest
import numpy as np, mujoco
import grasp as g

p = argparse.ArgumentParser(); p.add_argument('--hand', required=True)
args, rest = p.parse_known_args(); HAND = args.hand

class Test(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    cls.scene = g.Scene(HAND, 'sphere:0.06', mass=.1, friction=.8)
    cls.hits, cls.why = g.search(cls.scene, 'power', 1000, seed=1, push=2)

  def setUp(self):
    self.assertTrue(self.hits, f'nothing to test: {self.why}')  # no vacuous passes

  def test_controls_are_mapped_by_name(self):
    s = self.scene
    d = mujoco.MjData(s.model)
    s.set_ctrl(d, {'index_pip': .7})
    self.assertEqual(d.actuator(s.side + '_index_pip_actuator').ctrl[0], .7)
    self.assertEqual(np.count_nonzero(d.ctrl), 1)

  def test_finds_power_grasps(self):
    self.assertGreater(len(self.hits), 0, self.why)

  def test_same_seed_same_result(self):
    again, _ = g.search(self.scene, 'power', 1000, seed=1, push=2)
    self.assertEqual([h['id'] for h in again], [h['id'] for h in self.hits])

  def test_weld_is_off_during_tests(self):
    self.assertTrue(all(h['weld_off'] for h in self.hits))

  def test_near_frictionless_object_is_rejected(self):
    s = g.Scene(HAND, 'sphere:0.04', mass=.1, friction=.001)
    hits, _ = g.search(s, 'pinch', 1000, seed=1, push=2)
    self.assertEqual(hits, [])

  def test_absurd_push_is_rejected(self):
    for h in self.hits[:3]:
      r = g.evaluate(self.scene, h, push=500)
      self.assertFalse(r['ok'])

  def test_open_hand_is_rejected(self):
    h = copy.deepcopy(self.hits[0]); h['close'] = dict(h['pregrasp'])
    self.assertFalse(g.evaluate(self.scene, h, push=2, squeeze=0)['ok'])

  def test_object_out_of_reach_is_rejected(self):
    h = copy.deepcopy(self.hits[0]); h['pos'] = [5., 5., 5.]
    self.assertFalse(g.evaluate(self.scene, h, push=2)['ok'])

  def test_hand_frame_matches_pose_round_trip(self):
    h = self.hits[0]
    pos, quat = self.scene.to_hand(h['pos'], h['quat'])
    p2, q2 = self.scene.to_world(pos, quat)
    np.testing.assert_allclose(p2, h['pos'], atol=1e-9)
    self.assertGreater(abs(np.dot(q2, h['quat'])), 1 - 1e-9)

  def test_requested_mass_and_friction_are_used(self):
    s = self.scene
    self.assertAlmostEqual(s.model.body('object').mass[0], .1, places=6)
    d = mujoco.MjData(s.model); seen = 0
    h = self.hits[0]; s.reset(d, h)
    s.set_ctrl(d, h['close']); mujoco.mj_step(s.model, d, 300)
    for c in d.contact:
      if s.obj_geom[c.geom1] != s.obj_geom[c.geom2]:
        self.assertAlmostEqual(c.friction[0], .8, places=6); seen += 1
    self.assertGreater(seen, 0)

  def test_pinch_uses_only_thumb_and_index(self):
    s = g.Scene(HAND, 'box:0.03,0.03,0.03', mass=.1, friction=.8)
    hits, why = g.search(s, 'pinch', 2000, seed=0)
    self.assertTrue(hits, why)
    for h in hits: self.assertEqual(h['fingers'], ['index', 'thumb'])

  def test_unsupported_hand_is_a_clear_error(self):
    import os, tempfile
    with tempfile.TemporaryDirectory() as t:
      f = os.path.join(t, 'x.xml')
      open(f, 'w').write('<mujoco><worldbody><body><joint name="left_t-pip"/><geom size=".1"/></body></worldbody></mujoco>')
      with self.assertRaisesRegex(ValueError, 'not an ORCA v2'): g.Scene(f, 'sphere:0.04')

  def test_long_hold_catches_slow_slip(self):
    h = self.hits[0]
    self.assertTrue(g.long_hold(self.scene, h))
    s = g.Scene(HAND, 'sphere:0.06', mass=.1, friction=.8)
    s.model.opt.noslip_iterations = 0  # known to creep and drop the ball
    self.assertFalse(g.long_hold(s, h, seconds=20))

  def test_spread_joints_are_flipped_for_the_real_hand(self):
    import real
    q = {'index_abd': .2, 'middle_abd': -.1, 'index_mcp': .5, 'thumb_abd': .3, 'wrist': .1}
    r = real.to_real(q)
    for j, sign in (('index_abd', -1), ('middle_abd', -1), ('index_mcp', 1), ('thumb_abd', 1), ('wrist', 1)):
      self.assertAlmostEqual(r[j], sign * np.degrees(q[j]))

  def test_every_command_is_inside_the_real_limits(self):
    import real
    for h in self.hits:
      for k in ('pregrasp', 'close', 'squeeze'):
        for j, v in real.to_real(h[k]).items():
          lo, hi = real.ROM_DEG[j]
          self.assertTrue(lo <= v <= hi, (k, j, v))

  def test_open_loop_squeeze_ignores_measured_angles(self):
    h = self.hits[0]
    fixed = {**h, 'fixed_squeeze': h['squeeze']}
    self.assertEqual(g.evaluate(self.scene, fixed, 2)['squeeze'], h['squeeze'])
    weak = {**h, 'fixed_squeeze': h['pregrasp']}
    self.assertFalse(g.evaluate(self.scene, weak, 2)['ok'])

  def test_transfer_rate_falls_with_error_and_is_repeatable(self):
    T, h = g.Transfer(self.scene, 2, .25, .02), self.hits[0]
    exact = T.rate(h, 10, 5, scale=0)
    real_ = T.rate(h, 30, 5)
    self.assertEqual(real_, T.rate(h, 30, 5))
    self.assertEqual(exact, 1)
    self.assertLess(T.rate(h, 30, 5, scale=5), exact)

  def test_real_angles_only_for_grasps_that_transfer(self):
    import real
    h = {**self.hits[0], 'robust': True}
    self.assertIn('real_deg', g.finish({**h, 'transfer': .85}))
    self.assertNotIn('real_deg', g.finish({**h, 'transfer': .5}))
    self.assertNotIn('real_deg', g.finish({**h, 'transfer': .85, 'robust': False}))

  def test_pinch_and_tripod_touch_with_fingertips_only(self):
    for obj, kind in (('box:0.03,0.03,0.03', 'pinch'), ('box:0.04,0.04,0.04', 'tripod')):
      s = g.Scene(HAND, obj, mass=.1, friction=.8)
      hits, why = g.search(s, kind, 3000, seed=0, squeeze=.45)
      self.assertTrue(hits, (kind, why))
      for h in hits:
        d = mujoco.MjData(s.model)
        s.set_hand(d, h['held'])
        d.joint('object_free').qpos = [*h['held_pos'], *h['held_quat']]
        mujoco.mj_forward(s.model, d)
        for c in d.contact:
          if s.obj_geom[c.geom1] != s.obj_geom[c.geom2] and c.dist < 0:
            x = c.geom2 if s.obj_geom[c.geom1] else c.geom1
            self.assertTrue(s.model.body(s.model.geom_bodyid[x]).name.endswith('_dp'), (kind, h['id']))

  def test_bad_input_is_a_clear_error(self):
    for bad in ('box:1', 'sphere:-1', 'nope:1', 'mesh:missing.obj', 'box:50,50,50'):
      with self.assertRaises(ValueError, msg=bad): g.Scene(HAND, bad)
    for kw in ({'mass': 0}, {'friction': -1}):
      with self.assertRaises(ValueError): g.Scene(HAND, 'sphere:0.04', **kw)

if __name__ == '__main__':
  unittest.main(argv=[sys.argv[0], *rest], verbosity=2)
