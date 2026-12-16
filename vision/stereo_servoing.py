"""RGB-only two-view stereo 3D localization and visual servoing on the overhead gantry."""
from __future__ import annotations

import copy
import json
import math
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
from PIL import Image, ImageDraw

from simulation import bottle_workshop, rj45_workshop
from vision.stereo_gantry import StereoWorkbenchCell
from workbench_dynamixel import dynamixel_model as dxl

ROOT = Path(__file__).resolve().parents[1]


def camera_intrinsics_and_pose(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    cam_name: str,
    width: int,
    height: int,
) -> tuple[np.ndarray, np.ndarray]:
  """Return OpenCV intrinsics K (3x3) and camera-to-world T_world_cam (4x4, +X right, +Y down, +Z forward)."""
  cid = model.camera(cam_name).id
  fovy_rad = math.radians(float(model.cam_fovy[cid]))
  fy = 0.5 * height / math.tan(0.5 * fovy_rad)
  fx = fy
  cx = (width - 1) * 0.5
  cy = (height - 1) * 0.5
  K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=float)

  # MuJoCo camera frame: +X right, +Y up, -Z forward -> flip Y and Z for OpenCV (+X right, +Y down, +Z forward)
  R_mj = data.cam_xmat[cid].reshape(3, 3)
  R_cv = R_mj @ np.diag([1.0, -1.0, -1.0])
  T_world_cam = np.eye(4, dtype=float)
  T_world_cam[:3, :3] = R_cv
  T_world_cam[:3, 3] = data.cam_xpos[cid]
  return K, T_world_cam


def _rgb_to_hsv_deg(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
  """Vectorized RGB (uint8 HxWx3) -> (H in [0,360), S in [0,1], V in [0,1])."""
  arr = rgb.astype(np.float32) / 255.0
  r, g, b = arr[..., 0], arr[..., 1], arr[..., 2]
  cmax = np.maximum(np.maximum(r, g), b)
  cmin = np.minimum(np.minimum(r, g), b)
  delta = cmax - cmin
  h = np.zeros_like(cmax)
  nz = delta > 1e-6
  rm = nz & (cmax == r)
  gm = nz & (cmax == g) & ~rm
  bm = nz & ~rm & ~gm
  h[rm] = (60.0 * ((g[rm] - b[rm]) / delta[rm])) % 360.0
  h[gm] = (60.0 * ((b[gm] - r[gm]) / delta[gm]) + 120.0) % 360.0
  h[bm] = (60.0 * ((r[bm] - g[bm]) / delta[bm]) + 240.0) % 360.0
  s = np.where(cmax > 1e-6, delta / np.maximum(cmax, 1e-6), 0.0)
  return h, s, cmax


# Coarse station search zones (meters, world frame) so HSV detectors ignore the orange UR5/KUKA bases
STATION_ZONES = {
    'bottle_cap': (np.array([0.005, -0.171, 1.20]), 0.12),
    'drill':      (np.array([0.220,  0.300, 1.05]), 0.16),
    'rj45_cable': (np.array([-0.040, 0.220, 0.99]), 0.14),
    'cutter':     (np.array([0.565,  0.070, 1.10]), 0.14),
}


def project_roi_mask(
    K: np.ndarray,
    T_world_cam: np.ndarray,
    center_xyz: np.ndarray,
    radius_m: float,
    width: int,
    height: int,
) -> np.ndarray:
  """Build a 2D boolean ROI mask by projecting a coarse 3D sphere around a station zone."""
  T_cam_w = np.linalg.inv(T_world_cam)
  P = K @ T_cam_w[:3, :]
  pts = []
  for sx in (-1.0, 1.0):
    for sy in (-1.0, 1.0):
      for sz in (-1.0, 1.0):
        X = np.array([center_xyz[0] + sx * radius_m, center_xyz[1] + sy * radius_m,
                      center_xyz[2] + sz * radius_m, 1.0])
        p = P @ X
        if p[2] > 1e-4:
          pts.append((p[0] / p[2], p[1] / p[2]))
  mask = np.zeros((height, width), dtype=bool)
  if not pts:
    mask[:, :] = True
    return mask
  us, vs = zip(*pts)
  u0 = max(0, int(math.floor(min(us))))
  u1 = min(width, int(math.ceil(max(us))))
  v0 = max(0, int(math.floor(min(vs))))
  v1 = min(height, int(math.ceil(max(vs))))
  mask[v0:v1, u0:u1] = True
  return mask


def detect_target_uv(
    rgb: np.ndarray,
    target: str = 'bottle_cap',
    roi_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
  """Detect 2D pixel centroid (u, v) and binary mask of a workbench target from RGB only."""
  h, s, v = _rgb_to_hsv_deg(rgb)
  if target == 'bottle_cap':
    # Bright CERN-orange bottle cap ring (H ~ 12..44 deg)
    mask = (h >= 12.0) & (h <= 44.0) & (s >= 0.45) & (v >= 0.35)
  elif target == 'drill':
    # DeWalt yellow body (H ~ 40..72 deg)
    mask = (h >= 40.0) & (h <= 72.0) & (s >= 0.45) & (v >= 0.45)
  elif target == 'rj45_cable':
    # Royal-blue RJ45 patch cable (H ~ 200..255 deg)
    mask = (h >= 200.0) & (h <= 255.0) & (s >= 0.45) & (v >= 0.25)
  elif target == 'cutter':
    # Red side-cutter grips (H <= 14 or H >= 342 deg)
    mask = ((h <= 14.0) | (h >= 342.0)) & (s >= 0.50) & (v >= 0.25)
  else:
    raise ValueError(f'Unknown target: {target!r}')

  if roi_mask is not None:
    mask = mask & roi_mask

  ys, xs = np.nonzero(mask)
  if len(xs) < 15:
    raise RuntimeError(f'Target {target!r} not found in camera view (pixels={len(xs)})')
  med_x, med_y = float(np.median(xs)), float(np.median(ys))
  inliers = (np.abs(xs - med_x) <= 35.0) & (np.abs(ys - med_y) <= 35.0)
  if int(inliers.sum()) >= 10:
    xs, ys = xs[inliers], ys[inliers]
  return np.array([float(xs.mean()), float(ys.mean())], dtype=float), mask.astype(np.uint8) * 255


def triangulate_dlt(
    K1: np.ndarray,
    T_w_c1: np.ndarray,
    uv1: np.ndarray,
    K2: np.ndarray,
    T_w_c2: np.ndarray,
    uv2: np.ndarray,
) -> tuple[np.ndarray, float]:
  """Linear DLT two-view stereo triangulation returning (xyz_world_m, mean_reproj_err_px)."""
  T_c1_w = np.linalg.inv(T_w_c1)
  T_c2_w = np.linalg.inv(T_w_c2)
  P1 = K1 @ T_c1_w[:3, :]
  P2 = K2 @ T_c2_w[:3, :]

  A = np.vstack([
      uv1[0] * P1[2] - P1[0],
      uv1[1] * P1[2] - P1[1],
      uv2[0] * P2[2] - P2[0],
      uv2[1] * P2[2] - P2[1],
  ])
  _, _, Vt = np.linalg.svd(A)
  X_h = Vt[-1]
  xyz = X_h[:3] / X_h[3]

  # Compute reprojection error across both views
  errs = []
  X4 = np.append(xyz, 1.0)
  for P, uv in ((P1, uv1), (P2, uv2)):
    proj = P @ X4
    uv_hat = proj[:2] / proj[2]
    errs.append(float(np.linalg.norm(uv_hat - uv)))
  return xyz, 0.5 * (errs[0] + errs[1])


def localize_target_3d(
    cell: StereoWorkbenchCell,
    data: mujoco.MjData,
    target: str = 'bottle_cap',
    width: int = 1280,
    height: int = 720,
) -> dict[str, Any]:
  """Capture left/right overhead stereo RGB images and triangulate target 3D world position."""
  mujoco.mj_forward(cell.model, data)
  renderer = mujoco.Renderer(cell.model, height=height, width=width)
  try:
    renderer.update_scene(data, camera='stereo_cam_left')
    rgb_l = renderer.render().copy()
    renderer.update_scene(data, camera='stereo_cam_right')
    rgb_r = renderer.render().copy()
  finally:
    renderer.close()

  K_l, T_l = camera_intrinsics_and_pose(cell.model, data, 'stereo_cam_left', width, height)
  K_r, T_r = camera_intrinsics_and_pose(cell.model, data, 'stereo_cam_right', width, height)
  roi_l = roi_r = None
  if target in STATION_ZONES:
    zc, rad = STATION_ZONES[target]
    roi_l = project_roi_mask(K_l, T_l, zc, rad, width, height)
    roi_r = project_roi_mask(K_r, T_r, zc, rad, width, height)
  uv_l, mask_l = detect_target_uv(rgb_l, target=target, roi_mask=roi_l)
  uv_r, mask_r = detect_target_uv(rgb_r, target=target, roi_mask=roi_r)
  xyz, reproj_px = triangulate_dlt(K_l, T_l, uv_l, K_r, T_r, uv_r)
  return {
      'xyz_m': xyz,
      'reproj_px': reproj_px,
      'uv_left': uv_l,
      'uv_right': uv_r,
      'rgb_left': rgb_l,
      'rgb_right': rgb_r,
      'mask_left': mask_l,
      'mask_right': mask_r,
  }


def retarget_trajectory_xyz(
    cell: StereoWorkbenchCell,
    points: list[dict[str, Any]],
    delta_xyz_m: np.ndarray,
    start_name: str = 'Ready',
    end_name: str = 'Open palm',
) -> list[dict[str, Any]]:
  """Retarget local task waypoints by delta_xyz_m using UR5 IK (same convention as calibrate_bench)."""
  names = [p['name'] for p in points]
  a, b = names.index(start_name), names.index(end_name)
  out = copy.deepcopy(points)
  d = mujoco.MjData(cell.model)
  prev = np.asarray(out[0]['q_arm'], dtype=float)
  for i in range(a, b + 1):
    q0 = np.asarray(out[i]['q_arm'], dtype=float)
    cell.pose(d, q0, {})
    mujoco.mj_kinematics(cell.model, d)
    pos, quat = cell.mount_pose(d)
    sol = cell.ik(d, pos + delta_xyz_m, quat, q0)
    if sol is None:
      sol = cell.ik(d, pos + delta_xyz_m, quat, prev)
    if sol is None:
      raise RuntimeError(f'IK failed at WP[{i}] {out[i]["name"]} for delta={delta_xyz_m}')
    out[i]['q_arm'] = [float(v) for v in sol]
    prev = np.asarray(sol, dtype=float)
  return out


def save_stereo_proof_image(
    cell: StereoWorkbenchCell,
    data: mujoco.MjData,
    loc: dict[str, Any],
    gt_xyz: np.ndarray,
    out_path: Path,
) -> None:
  """Save side-by-side stereo left/right views with detected crosshairs + 3D error HUD."""
  def draw_overlay(rgb: np.ndarray, uv: np.ndarray, label: str) -> Image.Image:
    im = Image.fromarray(rgb.copy())
    dr = ImageDraw.Draw(im)
    u, v = int(round(uv[0])), int(round(uv[1]))
    dr.ellipse((u - 14, v - 14, u + 14, v + 14), outline=(0, 255, 120), width=2)
    dr.line((u - 18, v, u + 18, v), fill=(0, 255, 120), width=2)
    dr.line((u, v - 18, u, v + 18), fill=(0, 255, 120), width=2)
    dr.rectangle((0, 0, im.width, 30), fill=(18, 22, 28))
    dr.text((10, 8), label, fill=(240, 245, 255))
    return im

  err_mm = float(np.linalg.norm(loc['xyz_m'] - gt_xyz)) * 1000.0
  left_im = draw_overlay(loc['rgb_left'], loc['uv_left'], f'stereo_cam_left   uv=({loc["uv_left"][0]:.1f}, {loc["uv_left"][1]:.1f})')
  right_im = draw_overlay(loc['rgb_right'], loc['uv_right'], f'stereo_cam_right  uv=({loc["uv_right"][0]:.1f}, {loc["uv_right"][1]:.1f})')
  W, H = left_im.width * 2, left_im.height + 36
  sheet = Image.new('RGB', (W, H), (18, 22, 28))
  sheet.paste(left_im, (0, 0))
  sheet.paste(right_im, (left_im.width, 0))
  dr = ImageDraw.Draw(sheet)
  est = loc['xyz_m'] * 1000.0
  gt = gt_xyz * 1000.0
  txt = (
      f'Stereo 3D: ({est[0]:.1f}, {est[1]:.1f}, {est[2]:.1f}) mm  |  '
      f'GT: ({gt[0]:.1f}, {gt[1]:.1f}, {gt[2]:.1f}) mm  |  '
      f'3D err={err_mm:.2f} mm  |  reproj={loc["reproj_px"]:.2f} px'
  )
  dr.text((14, left_im.height + 10), txt, fill=(110, 255, 170))
  out_path.parent.mkdir(parents=True, exist_ok=True)
  sheet.save(str(out_path))
