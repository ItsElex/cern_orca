"""Tests for Vision -> Approach -> XC330 Current-Based Contact Detection (hit & miss)."""
from __future__ import annotations

import json
from pathlib import Path
import unittest

import mujoco
import numpy as np

from simulation import rj45_workshop
from vision import contact_grasp as cg
from vision import stereo_servoing as vs
from vision.stereo_gantry import StereoWorkbenchCell
from workbench_dynamixel import dynamixel_model as dxl

ROOT = Path(__file__).resolve().parents[1]


class VisionContactGraspTest(unittest.TestCase):
  def test_vision_guided_drill_confirms_contact_and_executes(self):
    # Nominal reference localization
    c0 = StereoWorkbenchCell()
    d0 = mujoco.MjData(c0.model)
    rj45_workshop.reset_workpiece(c0.model, d0)
    c0.pose(d0, c0.home, {})
    mujoco.mj_forward(c0.model, d0)
    nom_xyz = vs.localize_target_3d(c0, d0, target='drill')['xyz_m']

    # Displace drill + its dock cleanly by (+18 mm X, -14 mm Y)
    delta = np.array([0.018, -0.014, 0.0], dtype=float)
    c1 = StereoWorkbenchCell()
    c1.model.body_pos[c1.model.body('dewalt_drill').id] += delta
    for gid in range(c1.model.ngeom):
      nm = c1.model.geom(gid).name or ''
      if 'dock' in nm.lower():
        c1.model.geom_pos[gid] += delta
    qadr = c1.model.joint('dewalt_drill_free').qposadr[0]
    c1.model.qpos0[qadr:qadr + 3] += delta

    d1 = mujoco.MjData(c1.model)
    rj45_workshop.reset_workpiece(c1.model, d1)
    c1.pose(d1, c1.home, {})
    mujoco.mj_forward(c1.model, d1)

    res = cg.run_vision_contact_drill(c1, d1, nominal_drill_xyz=nom_xyz, contact_ma=140.0)
    print(f'\n[Vision+Contact HIT] status={res["contact"].status} contacted={res["contact"].contacted_joints} '
          f't={res["contact"].contact_time_s}s lift={res["peak_lift_mm"]}mm trig={res["peak_trigger_mm"]}mm', flush=True)
    self.assertFalse(res['aborted'])
    self.assertEqual(res['contact'].status, 'CONTACT_CONFIRMED')
    self.assertGreaterEqual(len(res['contact'].contacted_joints), 2)
    self.assertGreaterEqual(res['peak_lift_mm'], 40.0)
    self.assertGreaterEqual(res['peak_trigger_mm'], 4.0)

  def test_empty_air_grasp_triggers_missed_grasp_abort(self):
    # Close fingers in free air at Home -> XC330 currents stay below contact threshold
    c = StereoWorkbenchCell()
    d = mujoco.MjData(c.model)
    rj45_workshop.reset_workpiece(c.model, d)
    motors = dxl.OrcaDynamixelController(c, model=c.model)
    motors.set_group_currents(dxl.task_group_currents('drill'))

    wps = json.loads((ROOT / 'trajectories' / 'combined' / 'waypoints_drill.json').read_text(encoding='utf-8'))
    hand_open = {j: 0.0 for j in c.uhand}
    hand_closed = wps[4]['hand']
    c.pose(d, c.home, hand_open)
    mujoco.mj_forward(c.model, d)

    res = cg.close_until_contact(
        c, d, motors,
        q_arm=c.home,
        hand_start=hand_open,
        hand_target=hand_closed,
        contact_ma=140.0,
        duration_s=0.6,
    )
    watched_peaks = {j: res.peak_currents_ma[j] for j in ('middle_mcp', 'ring_mcp', 'pinky_mcp', 'thumb_mcp')}
    print(f'[Vision+Contact MISS] status={res.status} watched_peaks_mA={watched_peaks}', flush=True)
    self.assertEqual(res.status, 'MISSED_GRASP')
    self.assertLess(len(res.contacted_joints), 2)

  def test_mid_approach_drill_bump_recovered_by_pbvs(self):
    # Drill starts at nominal; AFTER initial look (while arm is mid-approach),
    # someone bumps the drill + dock sideways by (+22 mm X, -14 mm Y)!
    # Overhead PBVS or MISSED_GRASP -> Retract -> Re-localize recovers and completes the lift+trigger!
    c = StereoWorkbenchCell()
    d = mujoco.MjData(c.model)
    rj45_workshop.reset_workpiece(c.model, d)
    c.pose(d, c.home, {})
    mujoco.mj_forward(c.model, d)
    nom_xyz = vs.localize_target_3d(c, d, target='drill')['xyz_m']

    bump = np.array([0.0, -0.110, 0.0], dtype=float)
    bumped = {'done': False}

    def inject_mid_motion_bump(stage: str, attempt: int, cell_ref, data_ref):
      if stage == 'Reach' and not bumped['done']:
        bumped['done'] = True
        qadr = cell_ref.model.joint('dewalt_drill_free').qposadr[0]
        data_ref.qpos[qadr:qadr + 3] += bump
        vadr = cell_ref.model.joint('dewalt_drill_free').dofadr[0]
        data_ref.qvel[vadr:vadr + 6] = 0.0
        for gid in range(cell_ref.model.ngeom):
          nm = cell_ref.model.geom(gid).name or ''
          if 'dock' in nm.lower():
            cell_ref.model.geom_pos[gid] += bump
        mujoco.mj_forward(cell_ref.model, data_ref)

    res = cg.run_vision_contact_drill(c, d, nominal_drill_xyz=nom_xyz, on_waypoint=inject_mid_motion_bump)
    print(f'[Mid-Motion Bump Recovery] pbvs_updates={res["pbvs_updates_mm"]} attempts={res["attempts"]} '
          f'status={res["contact"].status} lift={res["peak_lift_mm"]}mm trig={res["peak_trigger_mm"]}mm', flush=True)
    self.assertTrue(res['pbvs_updates_mm'] or res['attempts'] >= 2, 'Expected PBVS update or retry after bump')
    self.assertFalse(res['aborted'])
    self.assertEqual(res['contact'].status, 'CONTACT_CONFIRMED')
    self.assertGreaterEqual(res['peak_lift_mm'], 40.0)
    self.assertGreaterEqual(res['peak_trigger_mm'], 4.0)


if __name__ == '__main__':
  unittest.main()
