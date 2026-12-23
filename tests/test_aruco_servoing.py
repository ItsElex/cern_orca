"""End-to-end ArUco tests: bench auto-calibration, matte-black bottle reset, drill & switch 6-DoF."""
from __future__ import annotations

import math
import unittest
from pathlib import Path

import mujoco
import numpy as np

from simulation import rj45_workshop
from vision import aruco_markers as am
from vision import fixture_reset as fr
from vision import stereo_servoing as vs
from vision.stereo_gantry import StereoWorkbenchCell

ROOT = Path(__file__).resolve().parents[1]


class ArucoServoingTest(unittest.TestCase):
  def test_bench_tags_self_calibrate_both_overhead_cameras(self):
    c = StereoWorkbenchCell(aruco=True)
    d = mujoco.MjData(c.model)
    rj45_workshop.reset_workpiece(c.model, d)
    c.pose(d, c.home, {})
    mujoco.mj_forward(c.model, d)

    r = mujoco.Renderer(c.model, height=720, width=1280)
    try:
      for cam_name in ('stereo_cam_left', 'stereo_cam_right'):
        r.update_scene(d, camera=cam_name)
        rgb = r.render()
        K, T_gt = vs.camera_intrinsics_and_pose(c.model, d, cam_name, 1280, 720)
        cal = am.calibrate_camera_from_bench_tags(rgb, K)
        T_est = cal['T_world_cam']
        pos_err_mm = float(np.linalg.norm(T_est[:3, 3] - T_gt[:3, 3])) * 1000.0
        R_err = T_est[:3, :3].T @ T_gt[:3, :3]
        rot_err_deg = math.degrees(math.acos(np.clip((np.trace(R_err) - 1.0) / 2.0, -1.0, 1.0)))
        print(
            f'\n[ArUco Calib {cam_name}] tags={cal["used_ids"]} '
            f'pos_err={pos_err_mm:.2f} mm rot_err={rot_err_deg:.3f} deg reproj={cal["reproj_px"]:.2f} px',
            flush=True,
        )
        self.assertGreaterEqual(len(cal['used_ids']), 3)
        self.assertLess(pos_err_mm, 5.0)
        self.assertLess(rot_err_deg, 0.5)
        self.assertLess(cal['reproj_px'], 1.0)
    finally:
      r.close()

  def test_drill_and_rj45_switch_aruco_6dof_localization(self):
    c = StereoWorkbenchCell(aruco=True)
    d = mujoco.MjData(c.model)
    rj45_workshop.reset_workpiece(c.model, d)
    c.pose(d, c.home, {})
    mujoco.mj_forward(c.model, d)

    for marker_id, label in ((11, 'drill'), (12, 'rj45_switch')):
      loc = am.localize_aruco_3d(c, d, marker_id=marker_id, use_bench_calibration=True)
      m = am.MARKER_BY_ID[marker_id]
      expected_mm = m.inner_size_m * 1000.0
      print(
          f'\n[ArUco 6-DoF {label} ID={marker_id}] xyz={np.round(loc["xyz_m"], 4)} '
          f'yaw={loc["yaw_deg"]:+.2f} deg side={loc["measured_side_mm"]:.2f}/{expected_mm:.1f} mm '
          f'reproj={loc["reproj_px"]:.2f} px',
          flush=True,
      )
      self.assertLess(abs(loc['measured_side_mm'] - expected_mm), 1.5)
      self.assertLess(loc['reproj_px'], 1.5)

    # Also verify 1:1 printable A4 sticker sheet generation
    sheet_path = am.generate_printable_a4_sheet(ROOT / 'renders' / 'aruco_workbench_stickers_A4.png')
    self.assertTrue(sheet_path.exists())

  def test_matte_black_displaced_bottle_aruco_reset_and_unscrew(self):
    # 1. Measure nominal ArUco ID 10 3D position + yaw (inside guide cup)
    c0 = StereoWorkbenchCell(aruco=True)
    d0 = mujoco.MjData(c0.model)
    rj45_workshop.reset_workpiece(c0.model, d0)
    c0.pose(d0, c0.home, {})
    mujoco.mj_forward(c0.model, d0)
    nom_loc = am.localize_aruco_3d(c0, d0, marker_id=10, use_bench_calibration=True)

    # 2. Paint the entire bottle & cap MATTE BLACK (simulating black 3D prints — HSV is blind!)
    #    and spawn displaced (+65 mm X, +45 mm Y, -12 mm Z) + rotated 40 deg yaw!
    c = StereoWorkbenchCell(aruco=True)
    for gid in range(c.model.ngeom):
      gname = mujoco.mj_id2name(c.model, mujoco.mjtObj.mjOBJ_GEOM, gid) or ''
      if any(k in gname for k in ('cap_', 'canister_')) and 'aruco' not in gname:
        c.model.geom_rgba[gid] = [0.05, 0.05, 0.05, 1.0]
        c.model.geom_matid[gid] = -1

    d = mujoco.MjData(c.model)
    rj45_workshop.reset_workpiece(c.model, d)
    shift_xyz = np.array([0.065, 0.045, -0.012], dtype=float)
    yaw_deg_true = 40.0
    yaw = math.radians(yaw_deg_true)
    q_yaw = np.array([math.cos(yaw / 2.0), 0.0, 0.0, math.sin(yaw / 2.0)], dtype=float)
    for jname in ('canister_free', 'cap_free'):
      qadr = c.model.joint(jname).qposadr[0]
      d.qpos[qadr:qadr + 3] += shift_xyz
      d.qpos[qadr + 3:qadr + 7] = q_yaw
    c.pose(d, c.home, {})
    mujoco.mj_forward(c.model, d)
    for _ in range(100):
      mujoco.mj_step(c.model, d)

    # Verify ArUco 6-DoF yaw recovery on the matte-black bottle
    disp_loc = am.localize_aruco_3d(c, d, marker_id=10, use_bench_calibration=True)
    yaw_delta = (disp_loc['yaw_deg'] - nom_loc['yaw_deg'] + 180.0) % 360.0 - 180.0
    print(
        f'\n[Matte-Black Bottle ArUco ID=10] yaw_est={yaw_delta:+.2f} deg (true={yaw_deg_true:+.1f} deg) '
        f'side={disp_loc["measured_side_mm"]:.2f}/26.0 mm reproj={disp_loc["reproj_px"]:.2f} px',
        flush=True,
    )
    self.assertLess(abs(yaw_delta - yaw_deg_true), 2.5)

    # 3. Run full 2-stage Fixture Reset -> 5-Turn Bottle Unscrew using ONLY ArUco + bench self-calib!
    res = fr.reset_bottle_and_run_task(c, d, nominal_cap_xyz=nom_loc['xyz_m'], detector='aruco')
    print(f'[Matte-Black ArUco Reset -> 5-Turn Bottle] {res}', flush=True)
    self.assertTrue(res['reset_performed'])
    self.assertGreater(res['err_before_mm'], 70.0)
    self.assertLess(res['err_after_reset_mm'], 5.0)
    self.assertIsNotNone(res['release_deg'])
    self.assertGreaterEqual(res['release_deg'], 360.0)
    self.assertGreaterEqual(res['sep_mm'], 20.0)
    self.assertEqual(res['thread'], 'Reseated')
    self.assertLessEqual(abs(res['final_deg']), 30.0)


if __name__ == '__main__':
  unittest.main()
