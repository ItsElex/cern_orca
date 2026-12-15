"""Render 720p 1.5x standalone MP4 video + 4-panel keyframe sheet for Station 5 (RJ45 Unplug, Hold & Replug)."""
from __future__ import annotations

import sys
from pathlib import Path
import imageio.v2 as imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

WORKSHOP = Path(__file__).resolve().parents[1]
if str(WORKSHOP) not in sys.path:
  sys.path.insert(0, str(WORKSHOP))

from simulation import bench
from simulation import bottle_workshop as bw
from simulation import drill_workshop as dw
from simulation import look
from simulation import rj45_controller as rctl
from simulation import rj45_workshop as rw

OUT_DIR = WORKSHOP / 'renders'
OUT_DIR.mkdir(parents=True, exist_ok=True)
MP4_PATH = OUT_DIR / 'orca_workshop_rj45_demo.mp4'
SHEET_PATH = OUT_DIR / 'orca_workshop_rj45_keyframes.png'

W, H, FPS = 1280, 720, 30
SPEED = 1.5

RJ45_AT, _, _, _ = rw.closeup()
CAM_PRESETS = {
    'wide': (np.array([0.16, 0.14, bench.T + 0.15]), 0.95, 55.0, -20.0),
    'rj45_close': (np.array(RJ45_AT) + np.array([0.0, -0.02, 0.0]), 0.32, 48.0, -14.0),
}


def load_font(size: int):
  for p in (
      r'C:\Windows\Fonts\segoeui.ttf',
      r'C:\Windows\Fonts\arial.ttf',
      '/usr/share/fonts/TTF/DejaVuSans.ttf',
      '/usr/share/fonts/noto/NotoSans-Regular.ttf',
  ):
    if Path(p).exists():
      return ImageFont.truetype(p, size)
  return ImageFont.load_default()


FONT_TITLE = load_font(20)
FONT_SUB = load_font(16)
FONT_BADGE = load_font(16)


def draw_hud(rgb: np.ndarray, station: str, subphase: str, speed: float) -> np.ndarray:
  im = Image.fromarray(rgb)
  overlay = Image.new('RGBA', im.size, (0, 0, 0, 0))
  dr = ImageDraw.Draw(overlay)
  dr.rectangle([0, 0, W, 38], fill=(14, 17, 22, 195))
  dr.text((16, 8), station, fill=(240, 244, 248, 255), font=FONT_TITLE)
  if subphase:
    dr.text((340, 10), subphase, fill=(175, 198, 220, 255), font=FONT_SUB)
  dr.rounded_rectangle([W - 84, 6, W - 14, 32], radius=6, fill=(245, 194, 12, 230))
  dr.text((W - 67, 9), f'{speed:.1f}x', fill=(15, 18, 22, 255), font=FONT_BADGE)
  return np.asarray(Image.alpha_composite(im.convert('RGBA'), overlay).convert('RGB'))


def main():
  c = rw.Cell()
  look.studio(c.spec, [0.47, 0.04, bench.T + 0.1], 1.6)
  m = c.spec.compile()
  c.model = m
  d = mujoco.MjData(m)
  mujoco.mj_resetData(m, d)
  c.pose(d, c.home, {j: 0.0 for j in c.joints})
  bw.reset_workpiece(m, d)
  dw.reset_workpiece(m, d)
  rw.reset_workpiece(m, d)
  c.command(d, c.home, {j: 0.0 for j in c.joints})
  for _ in range(400):
    mujoco.mj_step(m, d)

  ren = mujoco.Renderer(m, H, W)
  cam = mujoco.MjvCamera()
  cam.type = mujoco.mjtCamera.mjCAMERA_FREE
  at, dist, az, el = CAM_PRESETS['wide']
  cam.lookat[:] = at
  cam.distance = dist
  cam.azimuth = az
  cam.elevation = el

  writer = imageio.get_writer(
      str(MP4_PATH), fps=FPS, codec='libx264', quality=7, macro_block_size=16,
      ffmpeg_params=['-pix_fmt', 'yuv420p'],
  )

  sim_acc = 0.0
  frames = 0
  dt = m.opt.timestep
  dt_frame = SPEED / FPS
  station = '5/5  RJ45 Switch'
  subphase = 'Waypoint 1/11: Transit'
  target_preset = 'wide'
  keyframes: dict[str, np.ndarray] = {}
  peak_pull = 0.0
  peak_latch = 0.0

  def step_and_record():
    nonlocal sim_acc, frames, peak_pull, peak_latch
    mujoco.mj_step(m, d)
    mt = rw.rj45_metrics(m, d)
    peak_pull = max(peak_pull, mt['pull_mm'])
    peak_latch = max(peak_latch, mt['latch_deg'])
    sim_acc += dt
    if sim_acc >= dt_frame:
      sim_acc -= dt_frame
      at_t, dist_t, az_t, el_t = CAM_PRESETS[target_preset]
      a = 0.08
      cam.lookat[:] += a * (at_t - cam.lookat)
      cam.distance += a * (dist_t - cam.distance)
      cam.azimuth += a * ((az_t - cam.azimuth + 180.0) % 360.0 - 180.0)
      cam.elevation += a * (el_t - cam.elevation)
      ren.update_scene(d, cam)
      writer.append_data(draw_hud(ren.render(), station, subphase, SPEED))
      frames += 1

  # Brief establishing shot
  for _ in range(round(0.4 / dt)):
    c.command(d, c.home, {j: 0.0 for j in c.joints})
    step_and_record()

  last_lbl = ''
  for lbl, q_arm, hand in rctl.job_commands(c, m, d):
    subphase = lbl
    target_preset = 'wide' if 'Home' in lbl else 'rj45_close'
    c.command(d, q_arm, hand)
    step_and_record()
    if lbl != last_lbl:
      if last_lbl and any(k in last_lbl for k in ('Press Latch', ': Hold', ': Replug', 'Click-Lock')):
        ren.update_scene(d, cam)
        keyframes[last_lbl] = draw_hud(ren.render(), station, last_lbl, SPEED)
      last_lbl = lbl

  # Brief final hold
  target_preset = 'rj45_close'
  for _ in range(round(0.6 / dt)):
    step_and_record()

  writer.close()
  ren.close()

  tw, th = 640, 360
  sheet = Image.new('RGB', (tw * 2, th * 2))
  for i, (_lbl, fr) in enumerate(list(keyframes.items())[:4]):
    tile = Image.fromarray(fr).resize((tw, th), Image.Resampling.LANCZOS)
    sheet.paste(tile, ((i % 2) * tw, (i // 2) * th))
  sheet.save(SHEET_PATH)

  mt = rw.rj45_metrics(m, d)
  dur = frames / FPS
  mb = MP4_PATH.stat().st_size / (1024 * 1024)
  print(f"SAVED VIDEO: {MP4_PATH} ({frames} frames, {dur:.1f}s, {mb:.2f} MB) | peak_pull={peak_pull:.1f}mm, peak_latch={peak_latch:.1f}deg, end_pull={mt['pull_mm']:+.1f}mm")
  print(f'SAVED SHEET: {SHEET_PATH}')


if __name__ == '__main__':
  main()
