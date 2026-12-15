"""Render 720p 4-Station Workbench Dynamixel Presentation Video (NO Ethernet Switch)
with a dedicated side-by-side 17-Motor Live Dynamixel Current & Tactile-Less Contact Dashboard.

Stations (1 continuous physics take, zero resets, NO RJ45 switch):
  1/4 Cable Cut     (550 mA XC330, 2.0x)
  2/4 Screwdriver   (550 mA XC330, 2.2x)
  3/4 Bottle Cap    (820 mA XC330, 3.0x)
  4/4 DeWalt Drill  (550/350 mA XC330, 1.5x)
  Finale: Thumbs Up (350 mA XC330, 1.0x)
"""
from __future__ import annotations

from collections import deque
import json
import sys
from pathlib import Path
import imageio.v2 as imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

DXL_DIR = Path(__file__).resolve().parent
WORKSHOP = DXL_DIR.parent
for p in (str(DXL_DIR), str(WORKSHOP)):
  if p not in sys.path:
    sys.path.insert(0, p)

from simulation import bench
from simulation import bottle_workshop as bw
import config as cfg
from simulation import drill_workshop as dw
from simulation import look
from simulation import regrip
from simulation import show
from dynamixel_model import FINGER_GROUPS, OrcaDynamixelController

OUT_DIR = WORKSHOP / 'renders'
OUT_DIR.mkdir(parents=True, exist_ok=True)
MP4_PATH = OUT_DIR / 'workbench_dynamixel_4stations_telemetry.mp4'
SHEET_PATH = OUT_DIR / 'workbench_dynamixel_4stations_telemetry_keyframes.png'

# 1280x720 total: Top bar 44px | Left 3D view 900x676 | Right Dynamixel Dashboard 380x676
W, H, FPS = 1280, 720, 30
TOP_H = 44
DASH_W = 380
VIEW_W, VIEW_H = W - DASH_W, H - TOP_H

BOTTLE_AT, BOTTLE_DIST, BOTTLE_AZ, BOTTLE_EL = bw.closeup()
DRILL_AT, DRILL_DIST, DRILL_AZ, DRILL_EL = dw.closeup()
SCREW_AT, SCREW_DIST, SCREW_AZ, SCREW_EL = show.driver_closeup()

CAM_PRESETS = {
    'wide': (np.array([0.34, 0.09, bench.T + 0.16]), 1.12, 310.0, -24.0),
    'carry_cut': (np.array([0.51, 0.07, bench.T + 0.17]), 0.46, 255.0, -16.0),
    'cut_close': (np.array([*cfg.WIRE_XY, bench.T + cfg.PLATE[2] + cfg.RISER + 0.065]), 0.28, 244.0, -16.0),
    'carry_screw': (np.array([0.30, 0.085, bench.T + 0.16]), 0.50, 405.0, -18.0),
    'screw_close': (np.array(SCREW_AT), SCREW_DIST, SCREW_AZ, SCREW_EL),
    'bottle_close': (np.array(BOTTLE_AT), BOTTLE_DIST, BOTTLE_AZ, BOTTLE_EL),
    'drill_close': (np.array(DRILL_AT), 0.54, DRILL_AZ, DRILL_EL),
}


def load_font(size: int, bold: bool = False):
  cands = (
      (
          r'C:\Windows\Fonts\segoeuib.ttf',
          r'C:\Windows\Fonts\arialbd.ttf',
          '/usr/share/fonts/TTF/DejaVuSans-Bold.ttf',
          '/usr/share/fonts/noto/NotoSans-Bold.ttf',
      )
      if bold
      else (
          r'C:\Windows\Fonts\segoeui.ttf',
          r'C:\Windows\Fonts\arial.ttf',
          '/usr/share/fonts/TTF/DejaVuSans.ttf',
          '/usr/share/fonts/noto/NotoSans-Regular.ttf',
      )
  )
  for p in cands:
    if Path(p).exists():
      return ImageFont.truetype(p, size)
  return ImageFont.load_default()


FONT_TITLE = load_font(20, bold=True)
FONT_SUB = load_font(15)
FONT_BADGE = load_font(14, bold=True)
FONT_HDR = load_font(13, bold=True)
FONT_ROW = load_font(12)
FONT_TINY = load_font(11)

SHORT_NAMES = {
    'wrist': 'wrist (XC430)',
    'thumb_cmc': 'thumb_cmc',
    'thumb_abd': 'thumb_abd',
    'thumb_mcp': 'thumb_mcp',
    'thumb_dip': 'thumb_dip',
    'index_abd': 'index_abd',
    'index_mcp': 'index_mcp',
    'index_pip': 'index_pip',
    'middle_abd': 'middle_abd',
    'middle_mcp': 'middle_mcp',
    'middle_pip': 'middle_pip',
    'ring_abd': 'ring_abd',
    'ring_mcp': 'ring_mcp',
    'ring_pip': 'ring_pip',
    'pinky_abd': 'pinky_abd',
    'pinky_mcp': 'pinky_mcp',
    'pinky_pip': 'pinky_pip',
}


def compose_frame(
    rgb_view: np.ndarray,
    station: str,
    subphase: str,
    speed: float,
    limit_label: str,
    tel: list,
    hist_peak: deque,
    hist_total: deque,
) -> np.ndarray:
  canvas = Image.new('RGB', (W, H), (14, 18, 24))
  canvas.paste(Image.fromarray(rgb_view), (0, TOP_H))
  dr = ImageDraw.Draw(canvas)

  # --- Top Header Bar ---
  dr.rectangle([0, 0, W, TOP_H], fill=(16, 21, 29))
  dr.line([0, TOP_H - 1, W, TOP_H - 1], fill=(45, 58, 76), width=1)
  dr.text((16, 10), station, fill=(242, 246, 250), font=FONT_TITLE)
  if subphase:
    dr.text((240, 13), subphase, fill=(175, 205, 232), font=FONT_SUB)

  # Mode 5 CBP badge
  dr.rounded_rectangle([W - 350, 8, W - 92, 36], radius=6, fill=(28, 86, 152))
  dr.text((W - 338, 13), f'XC330 Mode 5 CBP: {limit_label}', fill=(238, 246, 255), font=FONT_BADGE)
  # Speed badge
  dr.rounded_rectangle([W - 82, 8, W - 12, 36], radius=6, fill=(245, 194, 18))
  dr.text((W - 64, 13), f'{speed:.1f}x', fill=(15, 18, 22), font=FONT_BADGE)

  # --- Right-hand 17-Motor Dynamixel Telemetry Dashboard ---
  dx = VIEW_W
  dr.rectangle([dx, TOP_H, W, H], fill=(16, 20, 27))
  dr.line([dx, TOP_H, dx, H], fill=(48, 62, 82), width=2)

  # Dashboard title + live totals
  total_ma = sum(abs(t.present_current_ma) for t in tel)
  peak_xc = max((abs(t.present_current_ma) for t in tel if t.model == 'XC330'), default=0.0)
  n_con = sum(1 for t in tel if t.contact)
  n_sat = sum(1 for t in tel if t.saturated)

  y = TOP_H + 8
  dr.text((dx + 12, y), 'DYNAMIXEL LIVE TELEMETRY (17 MOTORS)', fill=(250, 208, 76), font=FONT_HDR)
  y += 20
  dr.text((dx + 12, y), f'Bus: {total_ma:4.0f} mA   Peak XC330: {peak_xc:3.0f} mA', fill=(175, 220, 255), font=FONT_ROW)
  y += 17
  con_col = (75, 235, 135) if n_con > 0 else (150, 165, 180)
  sat_col = (255, 125, 70) if n_sat > 0 else (150, 165, 180)
  dr.text((dx + 12, y), f'Tactile-less Contact: {n_con:2d}', fill=con_col, font=FONT_ROW)
  dr.text((dx + 195, y), f'At Current Limit: {n_sat:2d}', fill=sat_col, font=FONT_ROW)
  y += 20

  # Table column headers
  dr.rectangle([dx + 8, y, W - 8, y + 18], fill=(26, 33, 44))
  dr.text((dx + 12, y + 2), 'ID', fill=(160, 178, 198), font=FONT_TINY)
  dr.text((dx + 34, y + 2), 'Joint', fill=(160, 178, 198), font=FONT_TINY)
  dr.text((dx + 124, y + 2), 'Present Current (ADDR 126)', fill=(160, 178, 198), font=FONT_TINY)
  dr.text((dx + 336, y + 2), 'State', fill=(160, 178, 198), font=FONT_TINY)
  y += 21

  # All 17 motors (24px per row -> 17 * 24 = 408px)
  row_h = 24
  bar_x0, bar_x1 = dx + 122, dx + 266
  for idx_m, t in enumerate(tel):
    if idx_m % 2 == 1:
      dr.rectangle([dx + 8, y, W - 8, y + row_h - 1], fill=(20, 25, 34))
    lim = max(1.0, float(t.goal_current_ma))
    cur = abs(float(t.present_current_ma))
    frac = float(np.clip(cur / lim, 0.0, 1.0))

    dr.text((dx + 12, y + 4), f'{t.motor_id:02d}', fill=(140, 155, 172), font=FONT_ROW)
    j_lbl = SHORT_NAMES.get(t.joint, t.joint)
    dr.text((dx + 34, y + 4), j_lbl, fill=(224, 232, 240), font=FONT_ROW)

    # Progress bar
    dr.rectangle([bar_x0, y + 5, bar_x1, y + 18], fill=(34, 42, 54))
    if t.saturated:
      bcol = (240, 82, 68)
    elif t.contact:
      bcol = (68, 215, 130)
    elif frac > 0.65:
      bcol = (245, 185, 48)
    else:
      bcol = (72, 168, 240)
    bw_px = int((bar_x1 - bar_x0) * frac)
    if bw_px > 0:
      dr.rectangle([bar_x0, y + 5, bar_x0 + bw_px, y + 18], fill=bcol)

    dr.text((bar_x1 + 5, y + 4), f'{cur:3.0f}/{lim:.0f}', fill=(205, 216, 228), font=FONT_TINY)

    if t.contact:
      dr.text((dx + 334, y + 4), 'CON', fill=(75, 240, 135), font=FONT_HDR)
    elif t.saturated:
      dr.text((dx + 334, y + 4), 'LIM', fill=(255, 130, 75), font=FONT_HDR)
    else:
      dr.text((dx + 338, y + 4), 'OK', fill=(110, 122, 138), font=FONT_TINY)

    y += row_h

  # --- Bottom Live Scrolling Current Trace ---
  py0 = y + 8
  py1 = H - 12
  px0, px1 = dx + 12, W - 12
  dr.rounded_rectangle([px0, py0, px1, py1], radius=6, fill=(12, 16, 22), outline=(45, 58, 76))
  dr.text((px0 + 8, py0 + 5), 'XC330 (16 motors):', fill=(195, 210, 225), font=FONT_TINY)
  dr.text((px0 + 114, py0 + 5), 'Max', fill=(85, 225, 175), font=FONT_TINY)
  dr.text((px0 + 148, py0 + 5), 'Avg', fill=(95, 175, 255), font=FONT_TINY)
  dr.text((px0 + 180, py0 + 5), '--- Limit (mA)', fill=(245, 120, 80), font=FONT_TINY)

  gy0, gy1 = py0 + 24, py1 - 14
  gx0, gx1 = px0 + 34, px1 - 8
  max_scale = 950.0
  # Horizontal gridlines (0, 350, 550, 820 mA)
  for ref_ma, col_g in ((0, (40, 50, 65)), (350, (48, 65, 85)), (550, (55, 72, 92)), (820, (70, 60, 55))):
    gy = int(gy1 - (ref_ma / max_scale) * (gy1 - gy0))
    dr.line([gx0, gy, gx1, gy], fill=col_g, width=1)
    dr.text((px0 + 4, gy - 6), f'{ref_ma}', fill=(120, 135, 152), font=FONT_TINY)

  # Active Goal Current Limit dashed line
  goal_ma = max((t.goal_current_ma for t in tel if t.model == 'XC330'), default=550.0)
  gy_lim = int(gy1 - (min(goal_ma, max_scale) / max_scale) * (gy1 - gy0))
  for sx in range(gx0, gx1, 10):
    dr.line([sx, gy_lim, min(sx + 5, gx1), gy_lim], fill=(245, 120, 80), width=1)

  # Plot Avg XC330 (mean across all 16 motors)
  if len(hist_total) >= 2:
    pts_avg = []
    for i_h, val in enumerate(hist_total):
      xx = int(gx0 + (i_h / max(1, hist_total.maxlen - 1)) * (gx1 - gx0))
      yy = int(gy1 - (min(val, max_scale) / max_scale) * (gy1 - gy0))
      pts_avg.append((xx, yy))
    dr.line(pts_avg, fill=(95, 175, 255), width=2)

  # Plot Peak XC330 (max of all 16 motors)
  if len(hist_peak) >= 2:
    pts = []
    for i_h, val in enumerate(hist_peak):
      xx = int(gx0 + (i_h / max(1, hist_peak.maxlen - 1)) * (gx1 - gx0))
      yy = int(gy1 - (min(val, max_scale) / max_scale) * (gy1 - gy0))
      pts.append((xx, yy))
    dr.line(pts, fill=(85, 225, 175), width=2)

  return np.asarray(canvas)


def main():
  # Use dw.Cell() — 4-station workbench WITHOUT Ethernet switch!
  c = dw.Cell()
  look.studio(c.spec, [0.45, 0.04, bench.T + 0.1], 1.6)
  m = c.spec.compile()
  c.model = m
  d = mujoco.MjData(m)
  dxl = OrcaDynamixelController(c, default_finger_current_ma=550.0, wrist_pwm_frac=1.0, model=m)

  ren = mujoco.Renderer(m, VIEW_H, VIEW_W)
  cam = mujoco.MjvCamera()
  cam.type = mujoco.mjtCamera.mjCAMERA_FREE
  at0, dist0, az0, el0 = CAM_PRESETS['wide']
  cam.lookat[:] = at0
  cam.distance = dist0
  cam.azimuth = az0
  cam.elevation = el0

  writer = imageio.get_writer(
      str(MP4_PATH), fps=FPS, codec='libx264', quality=7, macro_block_size=16,
      ffmpeg_params=['-pix_fmt', 'yuv420p'],
  )

  dt = m.opt.timestep
  sim_acc = 0.0
  frames = 0
  hist_peak: deque[float] = deque(maxlen=150)
  hist_total: deque[float] = deque(maxlen=150)
  state = {
      'station': 'Workbench Dynamixel',
      'subphase': '',
      'speed': 2.0,
      'limit_label': '550 mA',
      'cam': 'wide',
  }
  keyframes: dict[str, np.ndarray] = {}

  def step_and_record():
    nonlocal sim_acc, frames
    mujoco.mj_step(m, d)
    bench.update(m, d)
    sim_acc += dt
    dt_frame = state['speed'] / FPS
    if sim_acc >= dt_frame:
      sim_acc -= dt_frame
      at_t, dist_t, az_t, el_t = CAM_PRESETS[state['cam']]
      a = 0.08
      cam.lookat[:] += a * (at_t - cam.lookat)
      cam.distance += a * (dist_t - cam.distance)
      cam.azimuth += a * ((az_t - cam.azimuth + 180.0) % 360.0 - 180.0)
      cam.elevation += a * (el_t - cam.elevation)
      ren.update_scene(d, cam)
      tel = dxl.get_telemetry(d)
      xc_vals = [abs(t.present_current_ma) for t in tel if t.model == 'XC330']
      hist_peak.append(max(xc_vals, default=0.0))
      hist_total.append(float(np.mean(xc_vals)) if xc_vals else 0.0)
      frame = compose_frame(
          ren.render(), state['station'], state['subphase'], state['speed'],
          state['limit_label'], tel, hist_peak, hist_total,
      )
      writer.append_data(frame)
      frames += 1

  def snap_keyframe(key: str):
    ren.update_scene(d, cam)
    tel = dxl.get_telemetry(d)
    keyframes[key] = compose_frame(
        ren.render(), state['station'], state['subphase'], state['speed'],
        state['limit_label'], tel, hist_peak, hist_total,
    )

  def reset_scene():
    mujoco.mj_resetData(m, d)
    d.userdata[:] = 0.0
    for n in ('wire_a', 'wire_b'):
      d.eq_active[m.equality(n).id] = 1
    bw.reset_workpiece(m, d)
    dw.reset_workpiece(m, d)
    c.pose(d, c.home, {j: 0.0 for j in c.joints})
    c.command(d, c.home, {j: 0.0 for j in c.joints})
    mujoco.mj_forward(m, d)

  def blend_home_hand(goal_hand: dict, seconds: float = 0.35):
    start_h = {j: float(d.qpos[c.qhand[j]]) for j in goal_hand}
    steps = max(1, round(seconds / dt))
    for i in range(1, steps + 1):
      s = bench.cell.smooth(i / steps)
      c.command(d, c.home, {j: start_h[j] + s * (goal_hand[j] - start_h[j]) for j in goal_hand})
      step_and_record()

  def glide_to(q_tgt: np.ndarray, h_tgt: dict[str, float], seconds: float, sub: str):
    q0 = np.asarray(d.ctrl[c.uarm], float).copy()
    h0 = {j: float(d.ctrl[c.uhand[j]]) for j in c.joints}
    state['subphase'] = sub
    steps = max(1, round(seconds / dt))
    for k in range(1, steps + 1):
      s = bench.cell.smooth(k / steps)
      c.command(d, q0 + s * (q_tgt - q0), {j: h0[j] + s * (float(h_tgt.get(j, 0.0)) - h0[j]) for j in c.joints})
      step_and_record()

  # ==================== CONTINUOUS 1-TAKE 4-STATION RUN ====================
  reset_scene()

  # 1/4 CABLE CUT (550 mA, 1.0x real-time)
  dxl.set_group_currents({'thumb': 550.0, 'index': 350.0, 'middle': 550.0, 'ring': 550.0, 'pinky': 550.0})
  state.update({'station': '1/4  Cable Cut', 'subphase': 'Approach cutters', 'speed': 1.0, 'limit_label': '550 mA', 'cam': 'wide'})
  plan_cut = show.TASKS['cut']
  plan_cut_direct = dict(plan_cut, phases=[r for r in plan_cut['phases'] if r[0] not in ('return', 'stop', 'home')])
  blend_home_hand(plan_cut['hand']['pregrasp'], 0.35)
  for phase, _cnt, cmds in c.task_commands(plan_cut_direct, m, d):
    state['subphase'] = f'Cut: {phase}'
    if phase in ('lower', 'there', 'squeeze', 'cut', 'loosen', 'raise'):
      state['cam'] = 'cut_close'
    elif phase in ('approach', 'pause', 'close', 'settle_grip', 'lift', 'carry', 'return_carry', 'place', 'open'):
      state['cam'] = 'carry_cut'
    else:
      state['cam'] = 'wide'
    for q_arm, hand in cmds:
      c.command(d, q_arm, hand)
      step_and_record()
    if phase == 'cut':
      snap_keyframe('cut')
  print(f'[1/4 Cut] wire_cut={not bool(d.eq_active[m.equality("wire_a").id])} frames={frames}', flush=True)

  # 2/4 SCREWDRIVER (550 mA, 1.0x real-time)
  dxl.set_group_currents({'thumb': 550.0, 'index': 550.0, 'middle': 550.0, 'ring': 550.0, 'pinky': 550.0})
  state.update({'station': '2/4  Screwdriver', 'subphase': 'Direct transition to driver', 'speed': 1.0, 'limit_label': '550 mA', 'cam': 'wide'})
  poses = json.loads((WORKSHOP / 'trajectories' / 'plans' / 'regrip_poses.json').read_text(encoding='utf-8'))
  actuators = [c.uhand[name] for name in poses['joints']]
  positions = [c.qhand[name] for name in poses['joints']]
  full_plan = show.TASKS['screw']
  turning_idx = next(i for i, row in enumerate(full_plan['phases']) if row[0] == 'finger_turn_1')
  raise_idx = next(i for i, row in enumerate(full_plan['phases']) if row[0] == 'raise')
  pickup_plan = dict(full_plan, phases=full_plan['phases'][:turning_idx])
  return_plan = dict(full_plan, phases=[r for r in full_plan['phases'][raise_idx:] if r[0] not in ('return', 'stop', 'home')], finger_drive=True)
  obj0 = d.body('object').xpos.copy()
  q_mid_cs = c.home.copy(); q_mid_cs[1] = -1.65
  glide_to(q_mid_cs, full_plan['hand']['pregrasp'], 0.45, 'Direct transition to driver')
  for phase, _cnt, cmds in c.task_commands(pickup_plan, m, d):
    state['subphase'] = f'Screw pickup: {phase}'
    state['cam'] = 'carry_screw' if phase not in ('settle', 'reach') else 'wide'
    for q_arm, hand in cmds:
      c.command(d, q_arm, hand)
      step_and_record()
  d.qacc_warmstart[:] = 0
  d.qfrc_applied[:] = 0
  state['cam'] = 'screw_close'
  idx_mask = np.array([j.startswith('index_') for j in poses['joints']])

  def move_h(target, seconds, lbl):
    state['subphase'] = lbl
    start = d.ctrl[actuators].copy()
    target = np.asarray(target, dtype=float)
    steps = round(seconds / dt)
    for k in range(1, steps + 1):
      d.ctrl[actuators] = start + bench.cell.smooth(k / steps) * (target - start)
      step_and_record()

  for i, st in enumerate(poses['strokes'], 1):
    move_h(st['turn'], 0.42, f'Stroke {i}/6: Turn CW')
    if i == 3:
      snap_keyframe('screw')
    move_h(st['turn'], 0.10, f'Stroke {i}/6: Settle')
    move_h(d.qpos[positions].copy(), 0.06, f'Stroke {i}/6: Ease')
    move_h(st['release'], 0.11, f'Stroke {i}/6: Release')
    reset_p = np.asarray(st['reposition'])
    idx_only = np.where(idx_mask, reset_p, st['release'])
    lead = float(st['index_seconds']) * 0.80
    move_h(idx_only, lead, f'Stroke {i}/6: Reposition')
    move_h(reset_p, 0.16 - lead, f'Stroke {i}/6: Reposition')
    move_h(st['grip'], 0.18, f'Stroke {i}/6: Regrip')
  sq_goal = full_plan['hand']['squeeze']
  sq_start = {j: float(d.ctrl[c.uhand[j]]) for j in sq_goal}
  for k in range(1, 181):
    s = bench.cell.smooth(k / 180)
    for j in sq_goal:
      d.ctrl[c.uhand[j]] = sq_start[j] + s * (sq_goal[j] - sq_start[j])
    step_and_record()
  d_ik = mujoco.MjData(m)
  shift_xy = np.zeros(2)
  q_last = d.ctrl[c.uarm].copy()
  for phase, _cnt, cmds in c.task_commands(return_plan, m, d):
    state['subphase'] = f'Screw return: {phase}'
    state['cam'] = 'carry_screw' if phase in ('raise', 'return_carry', 'place', 'open') else 'wide'
    if phase == 'place':
      shift_xy = np.clip(obj0[:2] - d.body('object').xpos[:2], -0.055, 0.055)
      d_ik.qpos[c.qarm] = q_last
      mujoco.mj_kinematics(m, d_ik)
      pm0, qm0 = c.mount_pose(d_ik)
      q_cen = c.ik(d_ik, pm0 + np.array([shift_xy[0], shift_xy[1], 0.0]), qm0, q_last)
      if q_cen is not None:
        state['subphase'] = 'Centering screwdriver over rack'
        q_start = q_last.copy()
        for k in range(1, 351):
          q_mid = q_start + bench.cell.smooth(k / 350) * (q_cen - q_start)
          c.command(d, q_mid, sq_goal)
          step_and_record()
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
      step_and_record()
  print(f'[2/4 Screw] bolt={regrip.bolt_angle(d):.1f}deg obj_dxy={((d.body("object").xpos[:2]-obj0[:2])*1000).round(1)}mm frames={frames}', flush=True)

  # 3/4 BOTTLE CAP (820 mA, 1.5x)
  dxl.set_group_currents({'thumb': 820.0, 'index': 820.0, 'middle': 820.0, 'ring': 820.0, 'pinky': 820.0})
  state.update({'station': '3/4  Bottle Cap', 'subphase': 'Direct transition to bottle', 'speed': 1.5, 'limit_label': '820 mA', 'cam': 'bottle_close'})
  bw.control.TIME_SCALE = 1.15
  bw.control.SPIN_SCALE = 0.50
  init_h = {j: float(d.qpos[c.qhand[j]]) for j in c.joints}
  snapped_b = False
  for phase, _idx, q_arm, hand in bw.job_commands(c, d, init_h):
    state['subphase'] = f'Bottle: {phase}'
    c.command(d, q_arm, hand)
    step_and_record()
    if not snapped_b and (not bool(d.eq_active[m.equality('cap_thread_weld').id])):
      snap_keyframe('bottle')
      snapped_b = True
  if not snapped_b:
    snap_keyframe('bottle')
  print(f'[3/4 Bottle] reattach={bool(d.eq_active[m.equality("cap_thread_weld").id])} final={float(np.degrees(d.joint("cap_hinge").qpos[0])):.1f}deg frames={frames}', flush=True)

  # 4/4 DEWALT DRILL (550/350 mA, 1.0x real-time)
  dxl.set_group_currents({'thumb': 550.0, 'index': 350.0, 'middle': 550.0, 'ring': 550.0, 'pinky': 550.0})
  state.update({'station': '4/4  DeWalt Drill', 'subphase': 'Direct transition to drill', 'speed': 1.0, 'limit_label': '550/350 mA', 'cam': 'drill_close'})
  drill_seq = json.loads((WORKSHOP / 'trajectories' / 'combined' / 'waypoints_drill.json').read_text(encoding='utf-8'))
  drill_core = [w for i, w in enumerate(drill_seq) if not ((i == 0 or i == len(drill_seq) - 1) and 'Home' in w['name'])]
  q_cur = np.asarray(d.ctrl[c.uarm], float).copy()
  h_cur = {j: float(d.ctrl[c.uhand[j]]) for j in c.joints}
  for idx, wp in enumerate(drill_core, 1):
    state['subphase'] = f'Waypoint {idx}/{len(drill_core)}: {wp["name"]}'
    q_t = np.asarray(wp['q_arm'], float)
    h_t = {j: float(wp['hand'].get(j, 0.0)) for j in c.joints}
    n = max(1, round(float(wp['duration']) / dt))
    for k in range(1, n + 1):
      s = bench.cell.smooth(k / n)
      c.command(d, q_cur + s * (q_t - q_cur), {j: h_cur[j] + s * (h_t[j] - h_cur[j]) for j in c.joints})
      step_and_record()
    if 'Trigger' in wp['name'] and 'drill' not in keyframes:
      snap_keyframe('drill')
    q_cur, h_cur = q_t, h_t
  print(f'[4/4 Drill] frames={frames}', flush=True)

  # FINALE: THUMBS UP (350 mA, 1.0x)
  tu_path = WORKSHOP / 'trajectories' / 'combined' / 'waypoints_thumbs_up.json'
  if tu_path.exists():
    tu_seq = json.loads(tu_path.read_text(encoding='utf-8'))
    tu_direct = [w for i, w in enumerate(tu_seq) if not (i == 0 and w['name'] == 'Home')]
    dxl.set_group_currents({g: 350.0 for g in FINGER_GROUPS})
    d_tmp = mujoco.MjData(m)
    c.pose(d_tmp, np.asarray(tu_seq[-1]['q_arm'], float), tu_seq[-1]['hand'])
    mujoco.mj_kinematics(m, d_tmp)
    p_tip = d_tmp.site_xpos[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, 'orca_right_thumb_tip')]
    p_palm = d_tmp.xpos[m.body('orca_right_base').id]
    CAM_PRESETS['thumbs_up'] = (0.5 * (p_tip + p_palm) + np.array([0.0, 0.0, 0.02]), 0.44, 315.0, -8.0)
    state.update({'station': 'ORCA Hand v2', 'subphase': 'Thumbs Up — Ready for Hardware!', 'speed': 1.0, 'limit_label': '350 mA', 'cam': 'thumbs_up'})
    q_cur = np.asarray(d.ctrl[c.uarm], float).copy()
    h_cur = {j: float(d.ctrl[c.uhand[j]]) for j in c.joints}
    for idx, wp in enumerate(tu_direct, 1):
      state['subphase'] = 'Thumbs Up — Ready for Hardware!' if idx == len(tu_direct) else f'Thumbs Up ({idx}/{len(tu_direct)})'
      q_t = np.asarray(wp['q_arm'], float)
      h_t = {j: float(wp['hand'].get(j, 0.0)) for j in c.joints}
      n = max(1, round(max(0.05, float(wp['duration'])) / dt))
      for k in range(1, n + 1):
        s = bench.cell.smooth(k / n)
        c.command(d, q_cur + s * (q_t - q_cur), {j: h_cur[j] + s * (h_t[j] - h_cur[j]) for j in c.joints})
        step_and_record()
      q_cur, h_cur = q_t, h_t
    snap_keyframe('thumbs_up')
    print(f'[Finale Thumbs Up] frames={frames}', flush=True)

  writer.close()
  ren.close()

  # Save 2x2 keyframe sheet (4 stations) + single high-res Drill telemetry frame
  tw, th = 640, 360
  sheet = Image.new('RGB', (tw * 2, th * 2), (14, 17, 22))
  for i, key in enumerate(('cut', 'screw', 'bottle', 'drill')):
    if key in keyframes:
      tile = Image.fromarray(keyframes[key]).resize((tw, th), Image.Resampling.LANCZOS)
      sheet.paste(tile, ((i % 2) * tw, (i // 2) * th))
  sheet.save(SHEET_PATH)

  dur = frames / FPS
  mb = MP4_PATH.stat().st_size / (1024 * 1024)
  print(f'SAVED VIDEO: {MP4_PATH} ({frames} frames, {dur:.1f}s, {mb:.2f} MB)', flush=True)
  print(f'SAVED SHEET: {SHEET_PATH}', flush=True)


if __name__ == '__main__':
  main()
