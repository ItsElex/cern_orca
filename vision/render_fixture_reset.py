"""Render 2-stage Bottle Pick-and-Reset -> 5-Turn Unscrew demo video + keyframe sheet."""
from __future__ import annotations

import math
import subprocess
from pathlib import Path

import imageio_ffmpeg
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from simulation import rj45_workshop
from vision import fixture_reset as fr
from vision import stereo_servoing as vs
from vision.stereo_gantry import StereoWorkbenchCell

ROOT = Path(__file__).resolve().parents[1]
OUT_MP4 = ROOT / 'renders' / 'fixture_reset_bottle_demo.mp4'
OUT_SHEET = ROOT / 'renders' / 'fixture_reset_bottle_keyframes.png'


def _load_font(size: int):
  for path in (
      '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf',
      '/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf',
  ):
    if Path(path).exists():
      return ImageFont.truetype(path, size)
  return ImageFont.load_default()


def main() -> None:
  OUT_MP4.parent.mkdir(parents=True, exist_ok=True)

  # 1. Measure nominal bottle cap stereo 3D position (inside blue guide cup)
  c0 = StereoWorkbenchCell()
  d0 = mujoco.MjData(c0.model)
  rj45_workshop.reset_workpiece(c0.model, d0)
  c0.pose(d0, c0.home, {})
  mujoco.mj_forward(c0.model, d0)
  nom_xyz = vs.localize_target_3d(c0, d0, target='bottle_cap')['xyz_m']

  # 2. Spawn bottle outside the blue guide cup (+65 mm X, +45 mm Y, -12 mm Z, 40 deg yaw)
  cell = StereoWorkbenchCell()
  data = mujoco.MjData(cell.model)
  rj45_workshop.reset_workpiece(cell.model, data)
  shift_xyz = np.array([0.065, 0.045, -0.012], dtype=float)
  yaw = math.radians(40.0)
  q_yaw = np.array([math.cos(yaw / 2.0), 0.0, 0.0, math.sin(yaw / 2.0)], dtype=float)
  for jname in ('canister_free', 'cap_free'):
    qadr = cell.model.joint(jname).qposadr[0]
    data.qpos[qadr:qadr + 3] += shift_xyz
    data.qpos[qadr + 3:qadr + 7] = q_yaw
  cell.pose(data, cell.home, {})
  mujoco.mj_forward(cell.model, data)
  for _ in range(100):
    mujoco.mj_step(cell.model, data)

  # 3. Offscreen renderers (main 800x600 close-up + 480x300 overhead stereo L/R)
  r_main = mujoco.Renderer(cell.model, height=600, width=800)
  r_cam = mujoco.Renderer(cell.model, height=300, width=480)
  cam_main = mujoco.MjvCamera()
  cam_main.type = mujoco.mjtCamera.mjCAMERA_FREE
  cam_main.lookat[:] = [0.02, -0.16, 1.19]
  cam_main.distance = 0.62
  cam_main.azimuth = -115.0
  cam_main.elevation = -22.0

  font_hdr = _load_font(20)
  font_sub = _load_font(15)

  fps = 30
  dt = cell.model.opt.timestep
  step_stride = max(1, round((1.0 / fps) / dt))
  ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
  proc = subprocess.Popen(
      [
          ffmpeg_exe, '-y',
          '-f', 'rawvideo', '-vcodec', 'rawvideo',
          '-s', '1280x600', '-pix_fmt', 'rgb24', '-r', str(fps),
          '-i', '-',
          '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '20', '-preset', 'fast',
          '-movflags', '+faststart',
          str(OUT_MP4),
      ],
      stdin=subprocess.PIPE,
      stderr=subprocess.DEVNULL,
  )
  assert proc.stdin is not None

  step_idx = 0
  frame_count = 0
  keyframes: dict[str, Image.Image] = {}

  def render_frame(label: str, force: bool = False, key_tag: str | None = None) -> None:
    nonlocal frame_count
    if not force and (step_idx % step_stride != 0):
      return
    r_main.update_scene(data, camera=cam_main)
    img_main = r_main.render()
    r_cam.update_scene(data, camera='stereo_cam_left')
    img_l = r_cam.render()
    r_cam.update_scene(data, camera='stereo_cam_right')
    img_r = r_cam.render()

    canvas = np.zeros((600, 1280, 3), dtype=np.uint8)
    canvas[:, :800] = img_main
    canvas[:300, 800:] = img_l
    canvas[300:, 800:] = img_r

    im = Image.fromarray(canvas)
    draw = ImageDraw.Draw(im)
    # Top HUD bar over main view
    is_stage2 = label.startswith('STAGE 2')
    bar_col = (24, 96, 52) if is_stage2 else (30, 64, 128)
    draw.rectangle([0, 0, 800, 36], fill=bar_col)
    draw.text((12, 7), label, fill=(255, 255, 255), font=font_hdr)
    # Divider + stereo PiP labels
    draw.line([(800, 0), (800, 600)], fill=(220, 220, 220), width=2)
    draw.line([(800, 300), (1280, 300)], fill=(220, 220, 220), width=2)
    draw.rectangle([802, 0, 995, 24], fill=(18, 18, 22))
    draw.text((808, 4), 'stereo_cam_left', fill=(110, 235, 160), font=font_sub)
    draw.rectangle([802, 302, 1005, 326], fill=(18, 18, 22))
    draw.text((808, 306), 'stereo_cam_right', fill=(110, 235, 160), font=font_sub)

    proc.stdin.write(np.asarray(im, dtype=np.uint8).tobytes())
    frame_count += 1
    if key_tag and key_tag not in keyframes:
      keyframes[key_tag] = im.copy()

  # Hold 0.6s on initial displaced bottle
  for _ in range(18):
    render_frame('INITIAL: BOTTLE DISPLACED (+65, +45 mm, 40° yaw)', force=True, key_tag='1_displaced')

  def on_step(label: str) -> None:
    nonlocal step_idx
    step_idx += 1
    tag = None
    if 'CONTACT CONTACT_CONFIRMED' in label:
      tag = '2_contact'
    elif 'CARRY OVER BLUE GUIDE CUP' in label:
      tag = '3_carry'
    elif 'STAGE 1 DONE' in label:
      tag = '4_centered'
    elif 'Detached' in label:
      tag = '5_detached'
    elif 'Reseated' in label:
      tag = '6_reseated'
    force = tag is not None and tag not in keyframes
    render_frame(label, force=force, key_tag=tag)

  res = fr.reset_bottle_and_run_task(cell, data, nominal_cap_xyz=nom_xyz, on_step=on_step)

  # Hold 0.8s on final reseated state
  final_lbl = f"COMPLETE: {res['err_before_mm']} mm -> {res['err_after_reset_mm']} mm | {res['thread']} ({res['final_deg']:+.1f}°)"
  for _ in range(24):
    render_frame(final_lbl, force=True, key_tag='6_reseated')

  proc.stdin.close()
  proc.wait()
  r_main.close()
  r_cam.close()

  # Build 2x3 keyframe contact sheet
  order = ['1_displaced', '2_contact', '3_carry', '4_centered', '5_detached', '6_reseated']
  tiles = [keyframes[k].resize((640, 300), Image.Resampling.LANCZOS) for k in order if k in keyframes]
  if tiles:
    sheet = Image.new('RGB', (640 * 3, 300 * 2), (16, 16, 20))
    for i, tile in enumerate(tiles[:6]):
      sheet.paste(tile, ((i % 3) * 640, (i // 3) * 300))
    sheet.save(OUT_SHEET)

  print(f'Rendered {frame_count} frames ({frame_count / fps:.1f}s) -> {OUT_MP4}')
  print(f'Saved keyframe sheet -> {OUT_SHEET}')
  print(f'Metrics: {res}')


if __name__ == '__main__':
  main()
