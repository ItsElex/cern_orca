"""Render 720p variable-speed 4-station ORCA Workshop showcase MP4 + keyframe contact sheet.

Variable playback speeds per station:
  1. Cable Cutting          : 2.0x
  2. 6-Stroke Screwdriver   : 2.2x
  3. 3D-Printed Bottle Cap  : 3.0x
  4. DeWalt DCD791 Drill    : 2.0x
"""
from __future__ import annotations

import json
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
import config as cfg
from simulation import drill_workshop as dw
from simulation import look
from simulation import show

OUT_DIR = WORKSHOP / 'renders'
OUT_DIR.mkdir(parents=True, exist_ok=True)
MP4_PATH = OUT_DIR / 'orca_workshop_4stations_demo.mp4'
SHEET_PATH = OUT_DIR / 'orca_workshop_4stations_keyframes.png'

W, H, FPS = 1280, 720, 30

BOTTLE_CLOSE_AT, BOTTLE_CLOSE_DIST, BOTTLE_CLOSE_AZ, BOTTLE_CLOSE_EL = bw.closeup()
DRILL_CLOSE_AT, DRILL_CLOSE_DIST, DRILL_CLOSE_AZ, DRILL_CLOSE_EL = dw.closeup()
CAM_PRESETS = {
    'wide': (np.array([0.34, 0.08, bench.T + 0.16]), 1.15, 310.0, -24.0),
    'carry_cut': (np.array([0.51, 0.07, bench.T + 0.17]), 0.46, 255.0, -16.0),
    'cut_close': (np.array([*cfg.WIRE_XY, bench.T + cfg.PLATE[2] + cfg.RISER + 0.065]), 0.28, 244.0, -16.0),
    'carry_screw': (np.array([0.30, 0.085, bench.T + 0.16]), 0.50, 405.0, -18.0),
    'screw_close': (np.array(show.driver_closeup()[0]), show.driver_closeup()[1], show.driver_closeup()[2], show.driver_closeup()[3]),
    'bottle_close': (np.array(BOTTLE_CLOSE_AT), BOTTLE_CLOSE_DIST, BOTTLE_CLOSE_AZ, BOTTLE_CLOSE_EL),
    'bottle_wide': (np.array(bw.CENTER + np.array([0.0, 0.0, 0.14])), 0.85, 85.0, -22.0),
    'drill_close': (np.array(DRILL_CLOSE_AT), 0.52, DRILL_CLOSE_AZ, DRILL_CLOSE_EL),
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
  # Clean minimal top bar (38 px)
  dr.rectangle([0, 0, W, 38], fill=(14, 17, 22, 195))
  dr.text((16, 8), station, fill=(240, 244, 248, 255), font=FONT_TITLE)
  if subphase:
    dr.text((340, 10), subphase, fill=(175, 198, 220, 255), font=FONT_SUB)
  # Speed pill on right
  badge = f'{speed:.1f}x'
  dr.rounded_rectangle([W - 84, 6, W - 14, 32], radius=6, fill=(245, 194, 12, 230))
  dr.text((W - 67, 9), badge, fill=(15, 18, 22, 255), font=FONT_BADGE)
  return np.asarray(Image.alpha_composite(im.convert('RGBA'), overlay).convert('RGB'))


class Recorder:
  def __init__(self, m: mujoco.MjModel, d: mujoco.MjData):
    self.m = m
    self.d = d
    self.ren = mujoco.Renderer(m, H, W)
    self.cam = mujoco.MjvCamera()
    self.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    at, dist, az, el = CAM_PRESETS['wide']
    self.cam.lookat[:] = at
    self.cam.distance = dist
    self.cam.azimuth = az
    self.cam.elevation = el
    self.target_preset = 'wide'
    self.station = 'ORCA Workshop'
    self.subphase = ''
    self.speed = 2.0
    self.sim_acc = 0.0
    self.frames = 0
    self.keyframes: list[tuple[str, np.ndarray]] = []
    self.writer = imageio.get_writer(
        str(MP4_PATH), fps=FPS, codec='libx264', quality=7, macro_block_size=16,
        ffmpeg_params=['-pix_fmt', 'yuv420p'],
    )

  def step(self):
    mujoco.mj_step(self.m, self.d)
    bench.update(self.m, self.d)
    self.sim_acc += self.m.opt.timestep
    dt_frame = self.speed / FPS
    if self.sim_acc >= dt_frame:
      self.sim_acc -= dt_frame
      at, dist, az, el = CAM_PRESETS[self.target_preset]
      alpha = 0.09
      self.cam.lookat[:] += alpha * (at - self.cam.lookat)
      self.cam.distance += alpha * (dist - self.cam.distance)
      self.cam.azimuth += alpha * ((az - self.cam.azimuth + 180.0) % 360.0 - 180.0)
      self.cam.elevation += alpha * (el - self.cam.elevation)
      self.ren.update_scene(self.d, self.cam)
      frame = draw_hud(self.ren.render(), self.station, self.subphase, self.speed)
      self.writer.append_data(frame)
      self.frames += 1

  def snap_keyframe(self, label: str):
    at, dist, az, el = CAM_PRESETS[self.target_preset]
    self.cam.lookat[:] = at
    self.cam.distance = dist
    self.cam.azimuth = az
    self.cam.elevation = el
    self.ren.update_scene(self.d, self.cam)
    frame = draw_hud(self.ren.render(), self.station, label, self.speed)
    self.keyframes.append((label, frame.copy()))

  def close(self):
    self.writer.close()
    self.ren.close()


def blend_home_hand(c, d, rec: Recorder, goal_hand: dict, seconds: float = 0.45):
  start_h = {j: float(d.qpos[c.qhand[j]]) for j in c.joints}
  steps = max(1, round(seconds / c.model.opt.timestep))
  for k in range(1, steps + 1):
    s = bench.cell.smooth(k / steps)
    h = {j: start_h[j] + s * (goal_hand.get(j, 0.0) - start_h[j]) for j in c.joints}
    c.command(d, c.home, h)
    rec.step()


def main():
  c = dw.Cell()
  look.studio(c.spec, [0.47, 0.04, bench.T + 0.1], 1.6)
  m = c.spec.compile()
  c.model = m
  d = mujoco.MjData(m)
  mujoco.mj_resetData(m, d)
  d.userdata[:] = 0.0
  for n in ('wire_a', 'wire_b'):
    d.eq_active[m.equality(n).id] = 1
  bw.reset_workpiece(m, d)
  dw.reset_workpiece(m, d)
  init_hand = dict(show.TASKS['cut']['hand']['pregrasp'])
  c.pose(d, c.home, init_hand)
  c.command(d, c.home, init_hand)
  mujoco.mj_forward(m, d)

  rec = Recorder(m, d)

  # Brief establishing shot
  rec.station = 'ORCA Workshop — 4-Station Autonomous Demo'
  rec.subphase = 'UR5 + ORCA Hand v2'
  rec.speed = 2.0
  rec.target_preset = 'wide'
  for _ in range(round(0.6 / m.opt.timestep)):
    c.command(d, c.home, init_hand)
    rec.step()

  # =========================================================================
  # STATION 1: CABLE CUTTING (2.0x)
  # =========================================================================
  rec.station = '1/4  Cable Cutting'
  rec.speed = 2.0
  plan_cut = show.TASKS['cut']
  cut_wp_map = {
      'settle': (1, 'Reach'), 'reach': (1, 'Reach'),
      'approach': (2, 'Approach'), 'pause': (2, 'Approach'),
      'close': (3, 'Grasp'), 'settle_grip': (3, 'Grasp'),
      'lift': (4, 'Lift'), 'carry': (5, 'Carry'),
      'lower': (6, 'Lower'), 'there': (6, 'Lower'),
      'squeeze': (7, 'Squeeze'), 'cut': (8, 'Cut'),
      'loosen': (9, 'Release'), 'raise': (10, 'Raise'),
      'return_carry': (11, 'Return'), 'place': (12, 'Place'),
      'open': (13, 'Open'), 'clear': (14, 'Retreat'), 'retreat': (14, 'Retreat'),
      'return': (15, 'Home'), 'stop': (15, 'Home'),
  }
  rec.subphase = 'Waypoint 1/15: Reach'
  blend_home_hand(c, d, rec, plan_cut['hand']['pregrasp'], 0.40)
  snapped_cut = False
  for phase, _count, cmds in c.task_commands(plan_cut, m, d):
    wi, wname = cut_wp_map.get(phase, (1, phase.title()))
    rec.subphase = f'Waypoint {wi}/15: {wname}'
    if phase in ('lower', 'there', 'squeeze', 'cut', 'loosen', 'raise'):
      rec.target_preset = 'cut_close'
    elif phase in ('approach', 'pause', 'close', 'settle_grip', 'lift', 'carry', 'return_carry', 'place', 'open'):
      rec.target_preset = 'carry_cut'
    else:
      rec.target_preset = 'wide'
    for q_arm, hand in cmds:
      c.command(d, q_arm, hand)
      rec.step()
    if phase == 'raise' and not snapped_cut:
      rec.snap_keyframe('Waypoint 10/15: Raise')
      snapped_cut = True
      hold_q = d.ctrl[c.uarm].copy()
      hold_h = {j: float(d.ctrl[c.uhand[j]]) for j in c.joints}
      for _ in range(round(0.6 / m.opt.timestep)):
        c.command(d, hold_q, hold_h)
        rec.step()
  wire_cut = not bool(d.eq_active[m.equality('wire_a').id])
  print(f'[1/4 CUT] wire_cut={wire_cut}, frames={rec.frames}')

  # =========================================================================
  # STATION 2: 6-STROKE SCREWDRIVER REGRIP (2.2x)
  # =========================================================================
  rec.station = '2/4  Screwdriver Regrip'
  rec.speed = 2.2
  rec.target_preset = 'wide'
  poses = json.loads((WORKSHOP / 'trajectories' / 'plans' / 'regrip_poses.json').read_text(encoding='utf-8'))
  actuators = [c.uhand[name] for name in poses['joints']]
  positions = [c.qhand[name] for name in poses['joints']]
  full_plan = show.TASKS['screw']
  turning_idx = next(i for i, row in enumerate(full_plan['phases']) if row[0] == 'finger_turn_1')
  raise_idx = next(i for i, row in enumerate(full_plan['phases']) if row[0] == 'raise')
  pickup_plan = dict(full_plan, phases=full_plan['phases'][:turning_idx])
  return_plan = dict(full_plan, phases=full_plan['phases'][raise_idx:], finger_drive=True)

  screw_pick_map = {
      'settle': (1, 'Reach'), 'reach': (1, 'Reach'),
      'approach': (2, 'Approach'), 'pause': (2, 'Approach'),
      'close': (3, 'Grasp'), 'squeeze': (3, 'Grasp'), 'settle_grip': (3, 'Grasp'),
      'lift': (4, 'Lift'), 'carry': (5, 'Carry'),
      'lower': (6, 'Seat Bit'), 'there': (6, 'Seat Bit'), 'press': (6, 'Seat Bit'),
  }
  rec.subphase = 'Waypoint 1/18: Reach'
  blend_home_hand(c, d, rec, full_plan['hand']['pregrasp'], 0.40)
  for phase, _count, cmds in c.task_commands(pickup_plan, m, d):
    wi, wname = screw_pick_map.get(phase, (1, phase.title()))
    rec.subphase = f'Waypoint {wi}/18: {wname}'
    rec.target_preset = 'carry_screw' if phase not in ('settle', 'reach') else 'wide'
    for q_arm, hand in cmds:
      c.command(d, q_arm, hand)
      rec.step()

  d.qacc_warmstart[:] = 0
  d.qfrc_applied[:] = 0
  rec.target_preset = 'screw_close'

  def move_hand(target, seconds, label):
    rec.subphase = label
    start = d.ctrl[actuators].copy()
    target = np.asarray(target, dtype=float)
    steps = max(1, round(seconds / m.opt.timestep))
    for k in range(1, steps + 1):
      d.ctrl[actuators] = start + bench.cell.smooth(k / steps) * (target - start)
      rec.step()

  idx_mask = np.array([j.startswith('index_') for j in poses['joints']])
  for i, st in enumerate(poses['strokes'], 1):
    lbl = f'Waypoint {6 + i}/18: Turn {i}/6'
    move_hand(st['turn'], 0.42, lbl)
    move_hand(st['turn'], 0.10, lbl)
    if i == 4:
      rec.snap_keyframe(lbl)
    move_hand(d.qpos[positions].copy(), 0.06, lbl)
    move_hand(st['release'], 0.11, lbl)
    reset = np.asarray(st['reposition'])
    idx_only = np.where(idx_mask, reset, st['release'])
    lead = float(st['index_seconds']) * 0.80
    move_hand(idx_only, lead, lbl)
    move_hand(reset, 0.16 - lead, lbl)
    move_hand(st['grip'], 0.18, lbl)

  rec.subphase = 'Waypoint 13/18: Lock Grip'
  sq_goal = dict(full_plan['hand']['squeeze'])
  sq_start = {j: float(d.ctrl[c.uhand[j]]) for j in sq_goal}
  for k in range(1, 201):
    s = bench.cell.smooth(k / 200)
    for j in sq_goal:
      d.ctrl[c.uhand[j]] = sq_start[j] + s * (sq_goal[j] - sq_start[j])
    rec.step()

  # Smooth mid-air XY centering over rack (matches sim_plugin.py)
  d_ik = mujoco.MjData(m)
  q_last = d.ctrl[c.uarm].copy()
  o_adr = m.joint('object_free').qposadr[0]
  obj_xy0 = m.qpos0[o_adr:o_adr + 2].copy()
  shift_xy = np.zeros(2)
  screw_ret_map = {
      'raise': (14, 'Raise'), 'return_carry': (15, 'Return'),
      'place': (16, 'Place'), 'loosen': (17, 'Open'), 'open': (17, 'Open'),
      'clear': (18, 'Home'), 'retreat': (18, 'Home'), 'return': (18, 'Home'), 'stop': (18, 'Home'),
  }
  for phase, _count, cmds in c.task_commands(return_plan, m, d):
    wi, wname = screw_ret_map.get(phase, (14, phase.title()))
    rec.subphase = f'Waypoint {wi}/18: {wname}'
    rec.target_preset = 'wide' if phase in ('clear', 'retreat', 'home', 'return', 'stop') else 'carry_screw'
    if phase == 'place':
      d_ik.qpos[c.qarm] = q_last
      mujoco.mj_kinematics(m, d_ik)
      p_m, q_m = c.mount_pose(d_ik)
      shift_xy = obj_xy0 - d.body('object').xpos[:2]
      q_cen = c.ik(d_ik, p_m + np.array([shift_xy[0], shift_xy[1], 0.0]), q_m, q_last)
      if q_cen is not None:
        q_start = q_last.copy()
        for k in range(1, 301):
          c.command(d, q_start + bench.cell.smooth(k / 300) * (q_cen - q_start), sq_goal)
          rec.step()
        q_last = q_cen
    for q_arm, hand in cmds:
      if phase in ('place', 'loosen', 'open', 'clear') and np.linalg.norm(shift_xy) > 1e-4:
        d_ik.qpos[c.qarm] = q_arm
        mujoco.mj_kinematics(m, d_ik)
        p_m, q_m = c.mount_pose(d_ik)
        q_sol = c.ik(d_ik, p_m + np.array([shift_xy[0], shift_xy[1], 0.0]), q_m, q_last)
        if q_sol is not None:
          q_arm = q_sol
      q_last = q_arm
      c.command(d, q_arm, hand)
      rec.step()
  print(f'[2/4 SCREW] done, frames={rec.frames}')

  # =========================================================================
  # STATION 3: 3D-PRINTED BOTTLE CAP UNSCREW & REPLACE (3.0x)
  # =========================================================================
  rec.station = '3/4  Bottle Cap'
  rec.speed = 3.0
  rec.target_preset = 'bottle_wide'
  bw.control.TIME_SCALE = 1.15
  bw.control.SPIN_SCALE = 0.50
  bw.reset_workpiece(m, d)
  initial_hand = {j: float(d.qpos[c.qhand[j]]) for j in c.joints}
  snapped_bottle = False

  def bottle_wp_label(p: str) -> str:
    pl = p.lower()
    if 'opening' in pl or 'approaching' in pl or 'position' in pl or 'ready' in pl:
      return 'Waypoint 1/10: Approach'
    if 'wrap' in pl or 'grasp' in pl or 'grip' in pl or 'closing' in pl:
      return 'Waypoint 2/10: Grasp'
    if 'lifting bottle' in pl or 'lift bottle' in pl or 'raising bottle' in pl:
      return 'Waypoint 3/10: Lift'
    if 'unscrew' in pl or 'spin' in pl or 'ccw' in pl or 'loosen' in pl:
      return 'Waypoint 4/10: Unscrew'
    if 'detach' in pl or 'lifting cap' in pl or 'lift cap' in pl or 'show' in pl:
      return 'Waypoint 5/10: Lift Cap'
    if 'replace' in pl or 'align' in pl or 'lower cap' in pl or 'seat cap' in pl:
      return 'Waypoint 6/10: Replace Cap'
    if 'tighten' in pl or 're-screw' in pl or 'rescrew' in pl or 'cw' in pl or 'screw' in pl:
      return 'Waypoint 7/10: Tighten'
    if 'leveling' in pl or 'centering' in pl or 'setting' in pl or 'seating' in pl:
      return 'Waypoint 8/10: Lower'
    if 'un-curling' in pl or 'opening palm' in pl or 'retracting' in pl or 'settled' in pl:
      return 'Waypoint 9/10: Release'
    if 'returning' in pl:
      return 'Waypoint 10/10: Home'
    return 'Waypoint 4/10: Unscrew'

  for phase, _idx, q_arm, hand in bw.job_commands(c, d, initial_hand):
    rec.subphase = bottle_wp_label(phase)
    rec.target_preset = 'bottle_wide' if phase in ('Opening for the bottle', 'Approaching the rotary table', 'Returning to home') else 'bottle_close'
    c.command(d, q_arm, hand)
    rec.step()
    if not snapped_bottle:
      cap_sep = (d.xpos[m.body('cap_body').id][2] - d.xpos[m.body('canister_body').id][2]) * 1000.0
      if cap_sep > 98.0:
        rec.snap_keyframe('Waypoint 5/10: Lift Cap')
        snapped_bottle = True
  if not snapped_bottle:
    rec.snap_keyframe('Waypoint 4/10: Unscrew')
  print(f'[3/4 BOTTLE] done, frames={rec.frames}')

  # =========================================================================
  # STATION 4: HANDHELD DEWALT DCD791 DRILL + CHAMFERED DOCK (1.5x)
  # =========================================================================
  rec.station = '4/4  DeWalt Drill'
  rec.speed = 1.5
  rec.target_preset = 'drill_close'
  dw.reset_workpiece(m, d)
  seq = json.loads((WORKSHOP / 'trajectories' / 'combined' / 'waypoints_drill.json').read_text(encoding='utf-8'))
  q_cur = np.asarray(d.qpos[c.qarm], float).copy()
  h_cur = {j: float(d.qpos[c.qhand[j]]) for j in c.joints}
  bid = m.body('dewalt_drill').id
  tq = int(m.joint('dewalt_trigger_slide').qposadr[0])
  base_z = float(d.xpos[bid][2])
  peak_dz = 0.0
  peak_trig = 0.0

  for idx, wp in enumerate(seq):
    nm = wp['name']
    rec.subphase = f'Waypoint {idx + 1}/{len(seq)}: {nm}'
    rec.target_preset = 'wide' if nm in ('Home', 'Return') else 'drill_close'
    q_tgt = np.asarray(wp['q_arm'], float)
    h_tgt = wp['hand']
    steps = max(1, round(max(0.05, float(wp['duration'])) / m.opt.timestep))
    for k in range(1, steps + 1):
      s = bench.cell.smooth(k / steps)
      q = q_cur + s * (q_tgt - q_cur)
      h = {j: h_cur.get(j, 0.0) + s * (h_tgt.get(j, 0.0) - h_cur.get(j, 0.0)) for j in c.joints}
      c.command(d, q, h)
      rec.step()
      peak_dz = max(peak_dz, (float(d.xpos[bid][2]) - base_z) * 1000.0)
      peak_trig = max(peak_trig, float(d.qpos[tq]) * 1000.0)
    q_cur = q_tgt.copy()
    h_cur = dict(h_tgt)
    if nm == 'Hold Trigger':
      rec.snap_keyframe(f'Waypoint {idx + 1}/{len(seq)}: {nm}')

  # Brief final hold on wide view
  rec.target_preset = 'wide'
  rec.subphase = 'All 4 Stations Complete'
  for _ in range(round(0.8 / m.opt.timestep)):
    c.command(d, q_cur, h_cur)
    rec.step()

  dxy_end = (d.xpos[bid][:2] - dw.DRILL_XY) * 1000.0
  rzz_end = float(d.xmat[bid].reshape(3, 3)[2, 2])
  print(f'[4/4 DRILL] peak_dz={peak_dz:.1f}mm, peak_trig={peak_trig:.1f}mm, end_dXY=({dxy_end[0]:+.1f},{dxy_end[1]:+.1f})mm, end_Rzz={rzz_end:+.4f}')

  rec.close()
  dur_s = rec.frames / FPS
  size_mb = MP4_PATH.stat().st_size / (1024 * 1024)
  print(f'SAVED VIDEO: {MP4_PATH} ({rec.frames} frames, {dur_s:.1f}s, {size_mb:.2f} MB)')

  # Build 2x2 keyframe sheet
  tw, th = 640, 360
  sheet = Image.new('RGB', (tw * 2, th * 2))
  for i, (_lbl, fr) in enumerate(rec.keyframes[:4]):
    tile = Image.fromarray(fr).resize((tw, th), Image.Resampling.LANCZOS)
    sheet.paste(tile, ((i % 2) * tw, (i // 2) * th))
  sheet.save(SHEET_PATH)
  print(f'SAVED SHEET: {SHEET_PATH}')


if __name__ == '__main__':
  main()
