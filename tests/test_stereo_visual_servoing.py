"""Tests for overhead stereo camera gantry, RGB 3D triangulation, and bottle visual servoing."""
from __future__ import annotations

import json
from pathlib import Path
import unittest

import mujoco
import numpy as np

import motion_editor as editor
from simulation import rj45_workshop
from vision import stereo_servoing as vs
from vision.stereo_gantry import StereoWorkbenchCell

ROOT = Path(__file__).resolve().parents[1]


class StereoVisualServoingTest(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    cls.cell = StereoWorkbenchCell()

  def test_stereo_cameras_localize_nominal_targets(self):
    d = mujoco.MjData(self.cell.model)
    rj45_workshop.reset_workpiece(self.cell.model, d)
    # Park arm at Home so overhead stereo cameras have a clear view of all stations
    self.cell.pose(d, self.cell.home, {})
    mujoco.mj_forward(self.cell.model, d)

    loc = vs.localize_target_3d(self.cell, d, target='bottle_cap')
    gt = d.body('cap_body').xpos.copy()
    err_xy_mm = float(np.linalg.norm(loc['xyz_m'][:2] - gt[:2])) * 1000.0
    self.assertLess(loc['reproj_px'], 2.5, loc['reproj_px'])
    self.assertLess(err_xy_mm, 5.0, f'Stereo XY error too high: {err_xy_mm:.2f} mm')

    # Also verify drill is clearly localized in both overhead stereo views
    res_drill = vs.localize_target_3d(self.cell, d, target='drill')
    self.assertLess(res_drill['reproj_px'], 6.0, f'drill reproj={res_drill["reproj_px"]:.2f} px')

  def test_displaced_bottle_visual_servoing_full_cycle(self):
    # 1. Measure nominal bottle cap 3D position from stereo RGB
    d0 = mujoco.MjData(self.cell.model)
    rj45_workshop.reset_workpiece(self.cell.model, d0)
    self.cell.pose(d0, self.cell.home, {})
    mujoco.mj_forward(self.cell.model, d0)
    loc0 = vs.localize_target_3d(self.cell, d0, target='bottle_cap')

    # 2. Displace bottle + guide cup + support by (+15 mm X, -12 mm Y) — far beyond open-loop tolerance!
    delta_true = np.array([0.015, -0.012, 0.0], dtype=float)
    cell_disp = StereoWorkbenchCell()
    for bname in ('canister_body', 'cap_body', 'bottle_guide'):
      bid = cell_disp.model.body(bname).id
      cell_disp.model.body_pos[bid] += delta_true
    sup_gid = cell_disp.model.geom('bottle_rotary_support').id
    cell_disp.model.geom_pos[sup_gid] += delta_true
    # Also update qpos0 for free joints so reset_workpiece spawns at displaced pose
    for jname in ('canister_free', 'cap_free'):
      qadr = cell_disp.model.joint(jname).qposadr[0]
      cell_disp.model.qpos0[qadr:qadr + 3] += delta_true

    d1 = mujoco.MjData(cell_disp.model)
    rj45_workshop.reset_workpiece(cell_disp.model, d1)
    cell_disp.pose(d1, cell_disp.home, {})
    mujoco.mj_forward(cell_disp.model, d1)

    # 3. Localize displaced bottle cap purely from overhead stereo RGB cameras
    loc1 = vs.localize_target_3d(cell_disp, d1, target='bottle_cap')
    delta_est = loc1['xyz_m'] - loc0['xyz_m']
    delta_est[2] = 0.0  # planar tabletop displacement on rotary table
    est_err_mm = float(np.linalg.norm(delta_est[:2] - delta_true[:2])) * 1000.0
    print(f'\n[Stereo Visual Servoing] true_delta=({delta_true[0]*1000:+.1f}, {delta_true[1]*1000:+.1f}) mm | '
          f'stereo_est=({delta_est[0]*1000:+.1f}, {delta_est[1]*1000:+.1f}) mm | '
          f'err={est_err_mm:.2f} mm | reproj={loc1["reproj_px"]:.2f} px', flush=True)
    self.assertLess(est_err_mm, 2.0, f'Stereo delta error {est_err_mm:.2f} mm >= 2.0 mm')

    # Save visual proof image of stereo cameras + detected crosshairs
    vs.save_stereo_proof_image(
        cell_disp, d1, loc1, d1.body('cap_body').xpos.copy(),
        ROOT / 'renders' / 'stereo_visual_servoing_views.png',
    )

    # 4. Also prove full closed-loop stereo-guided manipulation on a 25 mm displaced DeWalt Drill!
    drill_delta_true = np.array([0.020, -0.015, 0.0], dtype=float)
    d_nom = mujoco.MjData(self.cell.model)
    rj45_workshop.reset_workpiece(self.cell.model, d_nom)
    self.cell.pose(d_nom, self.cell.home, {})
    mujoco.mj_forward(self.cell.model, d_nom)
    loc_drill_0 = vs.localize_target_3d(self.cell, d_nom, target='drill')

    cell_drill = StereoWorkbenchCell()
    for bname in ('dewalt_drill', 'dewalt_dock'):
      try:
        bid = cell_drill.model.body(bname).id
        cell_drill.model.body_pos[bid] += drill_delta_true
      except Exception:
        pass
    qadr = cell_drill.model.joint('dewalt_drill_free').qposadr[0]
    cell_drill.model.qpos0[qadr:qadr + 3] += drill_delta_true

    d_dr = mujoco.MjData(cell_drill.model)
    rj45_workshop.reset_workpiece(cell_drill.model, d_dr)
    cell_drill.pose(d_dr, cell_drill.home, {})
    mujoco.mj_forward(cell_drill.model, d_dr)

    loc_drill_1 = vs.localize_target_3d(cell_drill, d_dr, target='drill')
    drill_delta_est = loc_drill_1['xyz_m'] - loc_drill_0['xyz_m']
    drill_delta_est[2] = 0.0
    drill_err_mm = float(np.linalg.norm(drill_delta_est[:2] - drill_delta_true[:2])) * 1000.0
    print(f'[Stereo Drill Servoing] true_delta=({drill_delta_true[0]*1000:+.1f}, {drill_delta_true[1]*1000:+.1f}) mm | '
          f'stereo_est=({drill_delta_est[0]*1000:+.1f}, {drill_delta_est[1]*1000:+.1f}) mm | err={drill_err_mm:.2f} mm', flush=True)
    self.assertLess(drill_err_mm, 7.0)

    drill_wps = json.loads((ROOT / 'trajectories' / 'combined' / 'waypoints_drill.json').read_text(encoding='utf-8'))
    servoed_drill = vs.retarget_trajectory_xyz(cell_drill, drill_wps, drill_delta_est, start_name='Pre-Grasp', end_name='Retreat')
    last = None
    for frame in editor.simulate(cell_drill, [], 'drill', servoed_drill):
      last = frame
    self.assertIsNotNone(last)
    # Parse 'Peak lift XX mm · Trigger YY mm'
    parts = last['info'].split('·')
    lift_mm = float(parts[0].split('lift ')[1].split(' mm')[0])
    trig_mm = float(parts[1].split('Trigger ')[1].split(' mm')[0])
    print(f'[Stereo Drill Servoing] PASS! {last["info"]}', flush=True)
    self.assertGreaterEqual(lift_mm, 40.0, last['info'])
    self.assertGreaterEqual(trig_mm, 4.0, last['info'])


if __name__ == '__main__':
  unittest.main()
