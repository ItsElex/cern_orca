"""DICT_4X4_50 ArUco markers for matte-black 3D-printed parts, auto-calibration, and stereo 6-DoF tracking."""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from simulation import bench
from vision import stereo_servoing as vs

ROOT = Path(__file__).resolve().parents[1]
ASSETS_DIR = ROOT / 'assets' / 'aruco'
DICT_TYPE = cv2.aruco.DICT_4X4_50
TABLE_Z = bench.T
QUIET_ZONE_FRAC = 0.14  # white border around black ArUco frame for contrast on black 3D prints


@dataclass(frozen=True)
class MarkerSpec:
  marker_id: int
  name: str
  body: str            # 'worldbody' or MuJoCo body name
  pos: tuple[float, float, float]
  inner_size_m: float  # exact black-border ArUco square side length (meters)
  label: str


# 4 bench reference markers on the breadboard for Day-1 camera extrinsics self-calibration
BENCH_MARKERS: tuple[MarkerSpec, ...] = (
    MarkerSpec(0, 'aruco_bench_fl', 'worldbody', (-0.28, -0.10, TABLE_Z + 0.0006), 0.050, 'Bench FL (0)'),
    MarkerSpec(1, 'aruco_bench_fr', 'worldbody', ( 0.28, -0.04, TABLE_Z + 0.0006), 0.050, 'Bench FR (1)'),
    MarkerSpec(2, 'aruco_bench_bl', 'worldbody', (-0.22,  0.14, TABLE_Z + 0.0006), 0.050, 'Bench BL (2)'),
    MarkerSpec(3, 'aruco_bench_br', 'worldbody', ( 0.42,  0.34, TABLE_Z + 0.0006), 0.050, 'Bench BR (3)'),
)

# Object markers stuck onto top surfaces of (black) 3D-printed parts / tools
OBJECT_MARKERS: tuple[MarkerSpec, ...] = (
    MarkerSpec(10, 'aruco_bottle_cap',  'cap_body',     ( 0.000, 0.000, 0.0128), 0.026, 'Bottle Cap (10)'),
    MarkerSpec(11, 'aruco_drill',       'dewalt_drill', ( 0.015, 0.000, 0.2280), 0.034, 'Drill Top (11)'),
    MarkerSpec(12, 'aruco_rj45_switch', 'rj45_switch',  (-0.072, 0.000, 0.1680), 0.038, 'RJ45 Switch (12)'),
)

ALL_MARKERS: tuple[MarkerSpec, ...] = BENCH_MARKERS + OBJECT_MARKERS
MARKER_BY_ID: dict[int, MarkerSpec] = {m.marker_id: m for m in ALL_MARKERS}
MARKER_BY_TARGET: dict[str, MarkerSpec] = {
    'bottle_cap': MARKER_BY_ID[10],
    'drill': MARKER_BY_ID[11],
    'rj45_switch': MARKER_BY_ID[12],
}


def _aruco_dict():
  return cv2.aruco.getPredefinedDictionary(DICT_TYPE)


def _aruco_detector() -> cv2.aruco.ArucoDetector:
  params = cv2.aruco.DetectorParameters()
  params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
  params.minMarkerPerimeterRate = 0.015
  params.adaptiveThreshWinSizeMin = 3
  params.adaptiveThreshWinSizeMax = 23
  params.adaptiveThreshWinSizeStep = 4
  return cv2.aruco.ArucoDetector(_aruco_dict(), params)


def ensure_marker_texture(marker_id: int, px: int = 256) -> Path:
  """Generate (if missing) a crisp PNG texture with a white quiet-zone border for black 3D prints."""
  ASSETS_DIR.mkdir(parents=True, exist_ok=True)
  path = ASSETS_DIR / f'aruco_4x4_id{marker_id:02d}.png'
  if path.exists():
    return path
  pad = round(px * QUIET_ZONE_FRAC)
  inner = px - 2 * pad
  tag = cv2.aruco.generateImageMarker(_aruco_dict(), marker_id, inner)
  canvas = np.full((px, px), 255, dtype=np.uint8)
  canvas[pad:pad + inner, pad:pad + inner] = tag
  Image.fromarray(canvas, mode='L').convert('RGB').save(path)
  return path


def add_aruco_markers(spec: mujoco.MjSpec, markers: tuple[MarkerSpec, ...] = ALL_MARKERS) -> None:
  """Attach thin non-colliding textured ArUco sticker geoms onto the bench and tool/object bodies."""
  for m in markers:
    tex_path = ensure_marker_texture(m.marker_id)
    tex_name = f'tex_aruco_{m.marker_id:02d}'
    mat_name = f'mat_aruco_{m.marker_id:02d}'
    if spec.texture(tex_name) is None:
      spec.add_texture(
          name=tex_name,
          type=mujoco.mjtTexture.mjTEXTURE_2D,
          file=str(tex_path),
      )
    if spec.material(mat_name) is None:
      mat = spec.add_material(name=mat_name, specular=0.05, shininess=0.05, reflectance=0.0)
      mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = tex_name

    # Total sticker width includes the white quiet zone so the black ArUco square is exact inner_size_m
    outer_size = m.inner_size_m / (1.0 - 2.0 * QUIET_ZONE_FRAC)
    half = outer_size / 2.0
    body = spec.worldbody if m.body == 'worldbody' else spec.body(m.body)
    if body is None:
      continue
    body.add_geom(
        name=m.name,
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=list(m.pos),
        size=[half, half, 0.0003],
        material=mat_name,
        contype=0,
        conaffinity=0,
        group=2,
    )


def detect_aruco_corners(rgb: np.ndarray) -> dict[int, np.ndarray]:
  """Detect all DICT_4X4_50 markers in an RGB image -> {id: (4, 2) float64 pixel corners}."""
  gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
  corners, ids, _ = _aruco_detector().detectMarkers(gray)
  out: dict[int, np.ndarray] = {}
  if ids is None:
    return out
  for c, mid in zip(corners, ids.flatten()):
    out[int(mid)] = np.asarray(c[0], dtype=np.float64)
  return out


def marker_world_corners(m: MarkerSpec) -> np.ndarray:
  """Return the 4 world-frame 3D corners of a flat +Z-facing bench marker in OpenCV ArUco order.

  In MuJoCo, mjGEOM_BOX top (+Z) texture maps image +u -> +X and image +v (down) -> -Y,
  so OpenCV ArUco corner order (TL, TR, BR, BL) maps to:
    TL: (-h, +h), TR: (+h, +h), BR: (+h, -h), BL: (-h, -h) at z = pos[2] + 0.0003.
  """
  h = m.inner_size_m / 2.0
  x, y, z = m.pos[0], m.pos[1], m.pos[2] + 0.0003
  return np.array([
      [x - h, y + h, z],
      [x + h, y + h, z],
      [x + h, y - h, z],
      [x - h, y - h, z],
  ], dtype=np.float64)


def calibrate_camera_from_bench_tags(
    rgb: np.ndarray,
    K: np.ndarray,
    dist_coeffs: np.ndarray | None = None,
    bench_markers: tuple[MarkerSpec, ...] = BENCH_MARKERS,
) -> dict[str, Any]:
  """Estimate camera-to-world T_world_cam (4x4 OpenCV frame) purely from visible bench ArUco tags."""
  detected = detect_aruco_corners(rgb)
  obj_pts = []
  img_pts = []
  used_ids = []
  for m in bench_markers:
    if m.marker_id in detected:
      obj_pts.append(marker_world_corners(m))
      img_pts.append(detected[m.marker_id])
      used_ids.append(m.marker_id)
  if len(used_ids) < 2:
    raise RuntimeError(f'Need >=2 bench ArUco markers for calibration, found {used_ids}')

  obj = np.vstack(obj_pts).astype(np.float64)
  img = np.vstack(img_pts).astype(np.float64)
  dist = np.zeros(5, dtype=np.float64) if dist_coeffs is None else np.asarray(dist_coeffs, dtype=np.float64)
  ok, rvec, tvec = cv2.solvePnP(obj, img, K, dist, flags=cv2.SOLVEPNP_ITERATIVE)
  if not ok:
    raise RuntimeError('cv2.solvePnP failed on bench ArUco markers')
  R_cw, _ = cv2.Rodrigues(rvec)
  T_cam_w = np.eye(4, dtype=np.float64)
  T_cam_w[:3, :3] = R_cw
  T_cam_w[:3, 3] = tvec.reshape(3)
  T_world_cam = np.linalg.inv(T_cam_w)

  proj, _ = cv2.projectPoints(obj, rvec, tvec, K, dist)
  reproj_px = float(np.mean(np.linalg.norm(proj.reshape(-1, 2) - img, axis=1)))
  return {
      'T_world_cam': T_world_cam,
      'used_ids': used_ids,
      'reproj_px': reproj_px,
  }


def calibrate_stereo_gantry(
    cell: Any,
    data: mujoco.MjData,
    width: int = 1280,
    height: int = 720,
) -> tuple[np.ndarray, np.ndarray]:
  """Self-calibrate both overhead stereo cameras ONCE from the 4 bench ArUco tags (at Home)."""
  renderer = mujoco.Renderer(cell.model, height=height, width=width)
  try:
    renderer.update_scene(data, camera='stereo_cam_left')
    rgb_l = renderer.render()
    renderer.update_scene(data, camera='stereo_cam_right')
    rgb_r = renderer.render()
  finally:
    renderer.close()
  K_l, _ = vs.camera_intrinsics_and_pose(cell.model, data, 'stereo_cam_left', width, height)
  K_r, _ = vs.camera_intrinsics_and_pose(cell.model, data, 'stereo_cam_right', width, height)
  T_l = calibrate_camera_from_bench_tags(rgb_l, K_l)['T_world_cam']
  T_r = calibrate_camera_from_bench_tags(rgb_r, K_r)['T_world_cam']
  return T_l, T_r


def localize_aruco_3d(
    cell: Any,
    data: mujoco.MjData,
    marker_id: int,
    width: int = 1280,
    height: int = 720,
    use_bench_calibration: bool = True,
    calib_extrinsics: tuple[np.ndarray, np.ndarray] | None = None,
) -> dict[str, Any]:
  """Triangulate an ArUco marker's 3D center (X, Y, Z) + yaw (deg) from stereo_cam_left & right."""
  renderer = mujoco.Renderer(cell.model, height=height, width=width)
  try:
    renderer.update_scene(data, camera='stereo_cam_left')
    rgb_l = renderer.render()
    renderer.update_scene(data, camera='stereo_cam_right')
    rgb_r = renderer.render()
  finally:
    renderer.close()

  K_l, T_l_gt = vs.camera_intrinsics_and_pose(cell.model, data, 'stereo_cam_left', width, height)
  K_r, T_r_gt = vs.camera_intrinsics_and_pose(cell.model, data, 'stereo_cam_right', width, height)

  if calib_extrinsics is not None:
    T_l, T_r = calib_extrinsics
  elif use_bench_calibration:
    T_l = calibrate_camera_from_bench_tags(rgb_l, K_l)['T_world_cam']
    T_r = calibrate_camera_from_bench_tags(rgb_r, K_r)['T_world_cam']
  else:
    T_l, T_r = T_l_gt, T_r_gt

  det_l = detect_aruco_corners(rgb_l)
  det_r = detect_aruco_corners(rgb_r)
  if marker_id not in det_l or marker_id not in det_r:
    raise RuntimeError(
        f'ArUco ID {marker_id} missing (left={sorted(det_l)}, right={sorted(det_r)})'
    )

  c_l = det_l[marker_id]
  c_r = det_r[marker_id]
  corners_3d = np.zeros((4, 3), dtype=np.float64)
  reprojs = []
  for i in range(4):
    X, err_px = vs.triangulate_dlt(K_l, T_l, c_l[i], K_r, T_r, c_r[i])
    corners_3d[i] = X
    reprojs.append(err_px)

  center_xyz = corners_3d.mean(axis=0)
  # Tag local +X axis runs from corner 0 (TL) -> corner 1 (TR)
  edge_x = corners_3d[1] - corners_3d[0]
  yaw_deg = math.degrees(math.atan2(float(edge_x[1]), float(edge_x[0])))
  side_mm = float(np.mean([
      np.linalg.norm(corners_3d[(i + 1) % 4] - corners_3d[i]) for i in range(4)
  ])) * 1000.0
  return {
      'marker_id': marker_id,
      'xyz_m': center_xyz,
      'corners_3d': corners_3d,
      'yaw_deg': yaw_deg,
      'measured_side_mm': side_mm,
      'reproj_px': float(np.mean(reprojs)),
      'rgb_left': rgb_l,
      'rgb_right': rgb_r,
  }


def generate_printable_a4_sheet(out_path: Path, dpi: int = 300) -> Path:
  """Generate a 1:1 true-scale 300 DPI A4 printable PNG sheet of all workbench ArUco stickers."""
  mm_to_px = dpi / 25.4
  w_px = round(210.0 * mm_to_px)
  h_px = round(297.0 * mm_to_px)
  sheet = Image.new('RGB', (w_px, h_px), (255, 255, 255))
  draw = ImageDraw.Draw(sheet)
  try:
    font_title = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf', 48)
    font_sub = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', 30)
    font_lbl = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf', 28)
  except OSError:
    font_title = font_sub = font_lbl = ImageFont.load_default()

  margin = round(15.0 * mm_to_px)
  draw.text((margin, margin), 'CERN ORCA Workbench — ArUco Stickers (DICT_4X4_50)', fill=(0, 0, 0), font=font_title)
  draw.text((margin, margin + 68), 'Print at 100% scale (NO fit-to-page) on A4. Cut along dashed grey box.', fill=(60, 60, 60), font=font_sub)

  # 100 mm calibration ruler bar so you can verify print scale with a caliper
  ry = margin + 125
  rlen = round(100.0 * mm_to_px)
  draw.rectangle([margin, ry, margin + rlen, ry + 14], fill=(0, 0, 0))
  draw.text((margin + rlen + 20, ry - 10), '100.0 mm scale check', fill=(0, 0, 0), font=font_sub)

  x = margin
  y = ry + 85
  row_h = 0
  gap = round(14.0 * mm_to_px)

  for m in ALL_MARKERS:
    outer_mm = m.inner_size_m * 1000.0 / (1.0 - 2.0 * QUIET_ZONE_FRAC)
    outer_px = round(outer_mm * mm_to_px)
    if x + outer_px > w_px - margin:
      x = margin
      y += row_h + gap + 65
      row_h = 0
    tex = Image.open(ensure_marker_texture(m.marker_id, px=512)).resize(
        (outer_px, outer_px), Image.Resampling.NEAREST
    )
    sheet.paste(tex, (x, y))
    draw.rectangle([x, y, x + outer_px, y + outer_px], outline=(160, 160, 160), width=2)
    draw.text(
        (x, y + outer_px + 10),
        f'{m.label} · {m.inner_size_m * 1000:.0f} mm tag',
        fill=(0, 0, 0),
        font=font_lbl,
    )
    x += outer_px + gap
    row_h = max(row_h, outer_px)

  out_path.parent.mkdir(parents=True, exist_ok=True)
  sheet.save(out_path, dpi=(dpi, dpi))
  return out_path
