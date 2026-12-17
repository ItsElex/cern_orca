"""Overhead aluminum-extrusion stereo camera gantry frame for the CERN ORCA workbench."""
from __future__ import annotations

import math
import mujoco
import numpy as np

from simulation import bench, rj45_workshop

G = mujoco.mjtGeom
TABLE_Z = bench.T

# Gantry geometry (meters, world frame) — clears UR5 at full reach
GANTRY_X_LEFT = -0.32
GANTRY_X_RIGHT = 0.86
GANTRY_Y_BACK = 0.48
GANTRY_Z_TOP = TABLE_Z + 1.12  # ~2.08 m world Z
BOOM_Y = 0.16
BOOM_Z = GANTRY_Z_TOP - 0.04

CAM_LEFT_POS = np.array([0.02, BOOM_Y, BOOM_Z - 0.03])
CAM_RIGHT_POS = np.array([0.50, BOOM_Y, BOOM_Z - 0.03])
CAM_TARGET = np.array([0.24, 0.04, TABLE_Z + 0.12])
CAM_FOVY_DEG = 54.0


def _camera_xyaxes(pos: np.ndarray, target: np.ndarray, up_hint: np.ndarray | None = None) -> list[float]:
  """Compute MuJoCo camera xyaxes (X right, Y up in image; camera looks along -Z)."""
  forward = target - pos
  forward = forward / np.linalg.norm(forward)
  up = np.array([0.0, 1.0, 0.0]) if up_hint is None else up_hint / np.linalg.norm(up_hint)
  right = np.cross(forward, up)
  if np.linalg.norm(right) < 1e-6:
    up = np.array([1.0, 0.0, 0.0])
    right = np.cross(forward, up)
  right = right / np.linalg.norm(right)
  cam_up = np.cross(right, forward)
  cam_up = cam_up / np.linalg.norm(cam_up)
  return [*right.tolist(), *cam_up.tolist()]


def add_stereo_gantry(spec: mujoco.MjSpec) -> None:
  """Mount a 40x40 mm extruded-aluminum overhead frame with 2 calibrated stereo cameras."""
  if spec.material('gantry_alu') is None:
    spec.add_material(name='gantry_alu', rgba=[0.74, 0.77, 0.81, 1.0], metallic=0.75, roughness=0.32)
  if spec.material('gantry_dark') is None:
    spec.add_material(name='gantry_dark', rgba=[0.12, 0.14, 0.17, 1.0], metallic=0.25, roughness=0.45)
  if spec.material('cam_lens') is None:
    spec.add_material(name='cam_lens', rgba=[0.06, 0.18, 0.34, 1.0], metallic=0.90, roughness=0.10)

  frame = spec.worldbody.add_body(name='stereo_gantry_frame', pos=[0.0, 0.0, 0.0])
  beam_r = 0.020  # 40x40 mm aluminum extrusion half-width
  post_h = (GANTRY_Z_TOP - TABLE_Z) / 2.0
  post_zc = TABLE_Z + post_h

  # Two rear vertical uprights + base mounting plates
  for side, x in (('left', GANTRY_X_LEFT), ('right', GANTRY_X_RIGHT)):
    frame.add_geom(
        name=f'gantry_post_{side}', type=G.mjGEOM_BOX,
        pos=[x, GANTRY_Y_BACK, post_zc], size=[beam_r, beam_r, post_h],
        material='gantry_alu', contype=0, conaffinity=0, group=2,
    )
    frame.add_geom(
        name=f'gantry_foot_{side}', type=G.mjGEOM_BOX,
        pos=[x, GANTRY_Y_BACK, TABLE_Z + 0.008], size=[0.055, 0.055, 0.008],
        material='gantry_dark', contype=0, conaffinity=0, group=2,
    )
    # Forward cantilever arms from rear upright to overhead stereo bar
    arm_yc = (GANTRY_Y_BACK + BOOM_Y) / 2.0
    arm_hy = abs(GANTRY_Y_BACK - BOOM_Y) / 2.0 + beam_r
    frame.add_geom(
        name=f'gantry_cantilever_{side}', type=G.mjGEOM_BOX,
        pos=[x, arm_yc, BOOM_Z], size=[beam_r, arm_hy, beam_r],
        material='gantry_alu', contype=0, conaffinity=0, group=2,
    )

  # Rear top crossbar + forward stereo crossbar
  bar_xc = (GANTRY_X_LEFT + GANTRY_X_RIGHT) / 2.0
  bar_hx = (GANTRY_X_RIGHT - GANTRY_X_LEFT) / 2.0 + beam_r
  frame.add_geom(
      name='gantry_top_bar', type=G.mjGEOM_BOX,
      pos=[bar_xc, GANTRY_Y_BACK, GANTRY_Z_TOP], size=[bar_hx, beam_r, beam_r],
      material='gantry_alu', contype=0, conaffinity=0, group=2,
  )
  frame.add_geom(
      name='gantry_stereo_bar', type=G.mjGEOM_BOX,
      pos=[bar_xc, BOOM_Y, BOOM_Z], size=[bar_hx, beam_r, beam_r],
      material='gantry_alu', contype=0, conaffinity=0, group=2,
  )

  # Two physical stereo camera housings + MuJoCo cameras
  for name, pos in (('stereo_cam_left', CAM_LEFT_POS), ('stereo_cam_right', CAM_RIGHT_POS)):
    xy = _camera_xyaxes(pos, CAM_TARGET)
    # Camera housing pod
    frame.add_geom(
        name=f'{name}_body', type=G.mjGEOM_BOX,
        pos=pos.tolist(), size=[0.028, 0.022, 0.018],
        material='gantry_dark', contype=0, conaffinity=0, group=2,
    )
    frame.add_geom(
        name=f'{name}_lens', type=G.mjGEOM_CYLINDER,
        pos=[float(pos[0]), float(pos[1]), float(pos[2] - 0.020)], size=[0.011, 0.006, 0.0],
        material='cam_lens', contype=0, conaffinity=0, group=2,
    )
    frame.add_camera(
        name=name,
        pos=[float(pos[0]), float(pos[1]), float(pos[2] - 0.026)],
        xyaxes=xy,
        fovy=CAM_FOVY_DEG,
    )

  # Ensure offscreen framebuffer supports 640x480 stereo renders cleanly
  spec.visual.global_.offwidth = max(int(spec.visual.global_.offwidth or 0), 1280)
  spec.visual.global_.offheight = max(int(spec.visual.global_.offheight or 0), 720)


class StereoWorkbenchCell(rj45_workshop.Cell):
  """Full 5-station workbench cell with the overhead stereo camera gantry mounted."""

  def __init__(self, aruco: bool = False) -> None:
    super().__init__()
    add_stereo_gantry(self.spec)
    if aruco:
      from vision import aruco_markers
      aruco_markers.add_aruco_markers(self.spec)
    self.model = self.spec.compile()
