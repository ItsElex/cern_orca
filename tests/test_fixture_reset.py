"""End-to-end test: Displaced & rotated bottle -> Pick-and-Reset into guide cup -> 5-turn unscrew."""
from __future__ import annotations

import math
import unittest

import mujoco
import numpy as np

from simulation import rj45_workshop
from vision import fixture_reset as fr
from vision import stereo_servoing as vs
from vision.stereo_gantry import StereoWorkbenchCell


class FixtureResetTest(unittest.TestCase):
  def test_displaced_and_rotated_bottle_resets_into_guide_cup_then_unscrews(self):
    # 1. Measure nominal bottle cap stereo 3D position (inside blue guide cup)
    c0 = StereoWorkbenchCell()
    d0 = mujoco.MjData(c0.model)
    rj45_workshop.reset_workpiece(c0.model, d0)
    c0.pose(d0, c0.home, {})
    mujoco.mj_forward(c0.model, d0)
    nom_xyz = vs.localize_target_3d(c0, d0, target='bottle_cap')['xyz_m']

    # 2. Spawn bottle OUTSIDE its blue guide cup, resting flat on the rotary table surface:
    #    (+65 mm X, +45 mm Y, -12.1 mm Z below the guide cup floor, rotated 40 deg yaw)
    c = StereoWorkbenchCell()
    d = mujoco.MjData(c.model)
    rj45_workshop.reset_workpiece(c.model, d)
    shift_xyz = np.array([0.065, 0.045, -0.012], dtype=float)
    yaw = math.radians(40.0)
    q_yaw = np.array([math.cos(yaw / 2.0), 0.0, 0.0, math.sin(yaw / 2.0)], dtype=float)
    for jname in ('canister_free', 'cap_free'):
      qadr = c.model.joint(jname).qposadr[0]
      d.qpos[qadr:qadr + 3] += shift_xyz
      d.qpos[qadr + 3:qadr + 7] = q_yaw
    c.pose(d, c.home, {})
    mujoco.mj_forward(c.model, d)
    # Let bottle settle peacefully on the rotary table outside the guide cup
    for _ in range(100):
      mujoco.mj_step(c.model, d)

    # 3. Run 2-stage Fixture Reset -> Canonical 5-Turn Bottle Task!
    res = fr.reset_bottle_and_run_task(c, d, nominal_cap_xyz=nom_xyz)
    print(f'\n[Fixture Reset -> 5-Turn Bottle] {res}', flush=True)
    self.assertTrue(res['reset_performed'])
    self.assertGreater(res['err_before_mm'], 50.0)
    self.assertLess(res['err_after_reset_mm'], 5.0, f'Bottle did not re-center in guide cup: {res}')
    self.assertIsNotNone(res['release_deg'])
    self.assertGreaterEqual(res['release_deg'], 360.0)
    self.assertGreaterEqual(res['sep_mm'], 25.0)
    self.assertEqual(res['thread'], 'Reseated')
    self.assertLessEqual(abs(res['final_deg']), 30.0)


if __name__ == '__main__':
  unittest.main()
