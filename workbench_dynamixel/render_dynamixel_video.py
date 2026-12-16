"""Render 720p variable-speed 5-station Workbench Dynamixel MP4 video with live XC330/XC430 mA HUD.

Runs all 5 stations under real Dynamixel XC330-T288-T (Mode 5 current_based_position) +
XC430-T240BB-T (Mode 4 wrist PWM) limits using per-task goal_current_ma presets:
  1/5 Cable Cut     (550 mA, 2.0x)
  2/5 Screwdriver   (550 mA, 2.2x)
  3/5 Bottle Cap    (820 mA, 3.0x)
  4/5 DeWalt Drill  (550/350 mA, 1.5x)
  5/5 RJ45 Switch   (350 mA, 1.5x)
"""
from __future__ import annotations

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
from simulation import rj45_controller as rctl
from simulation import rj45_workshop as rw
from simulation import show
from dynamixel_model import FINGER_GROUPS, OrcaDynamixelController

OUT_DIR = WORKSHOP / 'renders'
OUT_DIR.mkdir(parents=True, exist_ok=True)
MP4_PATH = OUT_DIR / 'workbench_dynamixel_5stations_demo.mp4'
SHEET_PATH = OUT_DIR / 'workbench_dynamixel_5stations_keyframes.png'

W, H, FPS = 1280, 720, 30

BOTTLE_AT, BOTTLE_DIST, BOTTLE_AZ, BOTTLE_EL = bw.closeup()
DRILL_AT, DRILL_DIST, DRILL_AZ, DRILL_EL = dw.closeup()
RJ45_AT, _, _, _ = rw.closeup()
SCREW_AT, SCREW_DIST, SCREW_AZ, SCREW_EL = show.driver_closeup()

CAM_PRESETS = {
    'wide': (np.array([0.30, 0.10, bench.T + 0.16]), 1.15, 310.0, -24.0),
    'carry_cut': (np.array([0.51, 0.07, bench.T + 0.17]), 0.46, 255.0, -16.0),
    'cut_close': (np.array([*cfg.WIRE_XY, bench.T + cfg.PLATE[2] + cfg.RISER + 0.065]), 0.28, 244.0, -16.0),
    'carry_screw': (np.array([0.30, 0.085, bench.T + 0.16]), 0.50, 405.0, -18.0),
    'screw_close': (np.array(SCREW_AT), SCREW_DIST, SCREW_AZ, SCREW_EL),
    'bottle_close': (np.array(BOTTLE_AT), BOTTLE_DIST, BOTTLE_AZ, BOTTLE_EL),
    'drill_close': (np.array(DRILL_AT), 0.54, DRILL_AZ, DRILL_EL),
    'rj45_close': (np.array([RJ45_AT[0], RJ45_AT[1] - 0.02, RJ45_AT[2]]), 0.34, 48.0, -14.0),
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
FONT_SUB = load_font(15)
FONT_BADGE = load_font(15)
FONT_TINY = load_font(13)


def draw_hud(
    rgb: np.ndarray,
    station: str,
    subphase: str,
    speed: float,
    limit_label: str,
    group_ma_live: dict[str, tuple[float, float, bool]],
    total_ma: float,
) -> np.ndarray:
  im = Image.fromarray(rgb)
  ov = Image.new('RGBA', im.size, (0, 0, 0, 0))
  dr = ImageDraw.Draw(ov)

  # Top bar
  dr.rectangle([0, 0, W, 40], fill=(12, 16, 22, 205))
  dr.text((16, 8), station, fill=(240, 244, 248, 255), font=FONT_TITLE)
  if subphase:
    dr.text((290, 11), subphase, fill=(175, 200, 225, 255), font=FONT_SUB)

  # Dynamixel limit badge
  dr.rounded_rectangle([W - 260, 6, W - 92, 34], radius=6, fill=(32, 95, 165, 230))
  dr.text((W - 250, 10), f'XC330 {limit_label}', fill=(235, 245, 255, 255), font=FONT_BADGE)

  # Speed badge
  dr.rounded_rectangle([W - 84, 6, W - 14, 34], radius=6, fill=(245, 194, 12, 235))
  dr.text((W - 67, 10), f'{speed:.1f}x', fill=(15, 18, 22, 255), font=FONT_BADGE)

  # Bottom-right live Dynamixel motor current bar panel
  px, py, pw, ph = W - 266, H - 156, 252, 142
  dr.rounded_rectangle([px, py, px + pw, py + ph], radius=8, fill=(12, 16, 22, 195), outline=(65, 85, 110, 180))
  dr.text((px + 10, py + 7), f'Dynamixel Live  ({total_ma:4.0f} mA)', fill=(160, 210, 255, 255), font=FONT_TINY)
  row_y = py + 28
  for grp_name in ('thumb', 'index', 'middle', 'ring', 'pinky', 'wrist'):
    cur_ma, lim_ma, sat = group_ma_live.get(grp_name, (0.0, 550.0, False))
    frac = float(np.clip(cur_ma / max(lim_ma, 1.0), 0.0, 1.0))
    dr.text((px + 10, row_y), grp_name.capitalize(), fill=(215, 222, 230, 255), font=FONT_TINY)
    bx0, bx1 = px + 68, px + 188
    dr.rectangle([bx0, row_y + 3, bx1, row_y + 13], fill=(38, 46, 58, 220))
    bar_col = (235, 75, 65, 240) if sat else ((245, 185, 45, 240) if frac > 0.65 else (65, 200, 130, 240))
    bw_px = int((bx1 - bx0) * frac)
    if bw_px > 0:
      dr.rectangle([bx0, row_y + 3, bx0 + bw_px, row_y + 13], fill=bar_col)
    dr.text((bx1 + 6, row_y), f'{cur_ma:3.0f}mA', fill=(210, 220, 230, 255), font=FONT_TINY)
    row_y += 18

  return np.asarray(Image.alpha_composite(im.convert('RGBA'), ov).convert('RGB'))


def main():
  c = rw.Cell()
  look.studio(c.spec, [0.47, 0.04, bench.T + 0.1], 1.6)
  m = c.spec.compile()
  c.model = m
  d = mujoco.MjData(m)
  dxl = OrcaDynamixelController(c, default_finger_current_ma=550.0, wrist_pwm_frac=1.0, model=m)

  ren = mujoco.Renderer(m, H, W)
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
  state = {
      'station': 'Workbench Dynamixel',
      'subphase': '',
      'speed': 2.0,
      'limit_label': '550 mA',
      'cam': 'wide',
  }
  keyframes: dict[str, np.ndarray] = {}

  def _live_group_ma():
    tel = dxl.get_telemetry(d)
    by_j = {t.joint: t for t in tel}
    out = {}
    total = 0.0
    for t in tel:
      total += abs(t.present_current_ma)
    for g, jlist in FINGER_GROUPS.items():
      cur = max(abs(by_j[j].present_current_ma) for j in jlist if j in by_j)
      lim = max(by_j[j].goal_current_ma for j in jlist if j in by_j)
      sat = any(by_j[j].saturated for j in jlist if j in by_j)
      out[g] = (cur, lim, sat)
    if 'wrist' in by_j:
      tw = by_j['wrist']
      out['wrist'] = (abs(tw.present_current_ma), 1400.0, tw.saturated)
    return out, total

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
      grp_live, tot_ma = _live_group_ma()
      writer.append_data(
          draw_hud(ren.render(), state['station'], state['subphase'], state['speed'], state['limit_label'], grp_live, tot_ma)
      )
      frames += 1

  def snap_keyframe(key: str):
    ren.update_scene(d, cam)
    grp_live, tot_ma = _live_group_ma()
    keyframes[key] = draw_hud(ren.render(), state['station'], state['subphase'], state['speed'], state['limit_label'], grp_live, tot_ma)

  def reset_scene():
    mujoco.mj_resetData(m, d)
    d.userdata[:] = 0.0
    for n in ('wire_a', 'wire_b'):
      d.eq_active[m.equality(n).id] = 1
    bw.reset_workpiece(m, d)
    dw.reset_workpiece(m, d)
    rw.reset_workpiece(m, d)
    c.pose(d, c.home, {j: 0.0 for j in c.joints})
    c.command(d, c.home, {j: 0.0 for j in c.joints})
    mujoco.mj_forward(m, d)

  def blend_home_hand(goal_hand: dict, seconds: float = 0.45):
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

  # ==================== SINGLE CONTINUOUS 1-TAKE BENCH RUN ====================
  reset_scene()
  h_open_zero = {j: 0.0 for j in c.joints}

  # ==================== 1/5 CABLE CUT (550 mA, 2.0x) ====================
  dxl.set_group_currents({'thumb': 550.0, 'index': 350.0, 'middle': 550.0, 'ring': 550.0, 'pinky': 550.0})
  state.update({'station': '1/5  Cable Cut', 'subphase': 'Approach cutters', 'speed': 2.0, 'limit_label': '550 mA', 'cam': 'wide'})
  plan_cut = show.TASKS['cut']
  # Trim trailing return/stop/home so we transition directly to Station 2 (Screwdriver)!
  cut_phases = [r for r in plan_cut['phases'] if r[0] not in ('return', 'stop', 'home')]
  plan_cut_direct = dict(plan_cut, phases=cut_phases)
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
  print(f'[1/5 Cut] wire_cut={not bool(d.eq_active[m.equality("wire_a").id])} frames={frames}', flush=True)

  # ==================== 2/5 SCREWDRIVER (550 mA, 2.2x) ====================
  dxl.set_group_currents({'thumb': 550.0, 'index': 550.0, 'middle': 550.0, 'ring': 550.0, 'pinky': 550.0})
  state.update({'station': '2/5  Screwdriver', 'subphase': 'Direct transition to driver', 'speed': 2.2, 'limit_label': '550 mA', 'cam': 'wide'})
  poses = json.loads((WORKSHOP / 'trajectories' / 'plans' / 'regrip_poses.json').read_text(encoding='utf-8'))
  actuators = [c.uhand[name] for name in poses['joints']]
  positions = [c.qhand[name] for name in poses['joints']]
  full_plan = show.TASKS['screw']
  turning_idx = next(i for i, row in enumerate(full_plan['phases']) if row[0] == 'finger_turn_1')
  raise_idx = next(i for i, row in enumerate(full_plan['phases']) if row[0] == 'raise')
  pickup_plan = dict(full_plan, phases=full_plan['phases'][:turning_idx])
  # Trim trailing return/stop/home after 'retreat' so Screwdriver glides DIRECTLY to Bottle!
  ret_phases = [r for r in full_plan['phases'][raise_idx:] if r[0] not in ('return', 'stop', 'home')]
  return_plan = dict(full_plan, phases=ret_phases, finger_drive=True)
  obj0 = d.body('object').xpos.copy()
  # Quick direct glide to Screw pregrasp (clear of cutters!)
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
  print(f'[2/5 Screw] bolt={regrip.bolt_angle(d):.1f}deg obj_dxy={((d.body("object").xpos[:2]-obj0[:2])*1000).round(1)}mm frames={frames}', flush=True)

  # ==================== 3/5 BOTTLE CAP (750 mA, 3.0x) ====================
  # Direct transition from Screwdriver clear pose straight into Bottle — NO Home detour!
  dxl.set_group_currents({'thumb': 750.0, 'index': 750.0, 'middle': 750.0, 'ring': 750.0, 'pinky': 750.0})
  state.update({'station': '3/5  Bottle Cap', 'subphase': 'Direct transition to bottle', 'speed': 3.0, 'limit_label': '750 mA', 'cam': 'bottle_close'})
  bw.reset_workpiece(m, d)
  bottle_seq = json.loads((WORKSHOP / 'trajectories/simulation/waypoints_bottle.json').read_text())
  thread = 'Thread engaged'
  for idx, point in enumerate(bottle_seq):
    if point['name'] == 'Home':
      continue
    if point.get('cap_event'):
      thread = bw.cap_transition(m, d, point['cap_event']) or thread
      if thread not in ('Detached', 'Reseated'):
        print(f'[3/5 Bottle] {thread}', flush=True)
    # Glide smoothly to the overhead Open hand pose first so the arm never sweeps through the bottle.
    dur = max(1.2, float(point['duration'])) if idx == 0 else float(point['duration'])
    glide_to(np.asarray(point['q_arm']), point['hand'], dur, f"Bottle: {point['name']} · {thread}")
    if idx == 0:
      glide_to(np.asarray(point['q_arm']), point['hand'], 0.30, f"Bottle: Settle · {thread}")
    if point['name'] == 'Hold cap':
      snap_keyframe('bottle')
  print(f'[3/5 Bottle] reattach={bool(d.eq_active[m.equality("cap_thread_weld").id])} final={float(np.degrees(d.joint("cap_hinge").qpos[0])):.1f}deg frames={frames}', flush=True)

  # ==================== 4/5 DEWALT DRILL (550/350 mA, 1.5x) ====================
  # Skip redundant leading/trailing Home waypoints for crisp station-to-station flow!
  dxl.set_group_currents({'thumb': 550.0, 'index': 350.0, 'middle': 550.0, 'ring': 550.0, 'pinky': 550.0})
  state.update({'station': '4/5  DeWalt Drill', 'subphase': 'Direct transition to drill', 'speed': 1.5, 'limit_label': '550/350 mA', 'cam': 'drill_close'})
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
  print(f'[4/5 Drill] frames={frames}', flush=True)

  # ==================== 5/5 RJ45 SWITCH (350 mA, 1.5x) ====================
  # Play the pure frontal RJ45 unplug + replug sequence with cable clearance.
  dxl.set_group_currents({'thumb': 350.0, 'index': 350.0, 'middle': 350.0, 'ring': 350.0, 'pinky': 350.0})
  rj_path = WORKSHOP / 'trajectories' / 'simulation' / 'waypoints_rj45_frontal.json'
  rj_seq = json.loads(rj_path.read_text(encoding='utf-8'))
  state.update({'station': '5/5  RJ45 Switch', 'subphase': 'Approach (High Arc)', 'speed': 1.5, 'limit_label': '350 mA', 'cam': 'rj45_close'})
  q_cur = np.asarray(d.ctrl[c.uarm], float).copy()
  h_cur = {j: float(d.ctrl[c.uhand[j]]) for j in c.joints}
  # High-arc transition from Drill Home to Frontal RJ45 Approach 80 so the wrist clears the switch & plug.
  q_wp0 = np.asarray(rj_seq[0]['q_arm'], float)
  h_wp0 = {j: float(rj_seq[0]['hand'][j]) for j in c.joints}
  q_high = q_wp0.copy()
  q_high[1], q_high[2] = -1.75, 1.45
  for q_t, dur in ((q_high, 1.0), (q_wp0, 0.8)):
    n = max(1, round(dur / dt))
    for k in range(1, n + 1):
      s = bench.cell.smooth(k / n)
      c.command(d, q_cur + s * (q_t - q_cur), {j: h_cur[j] + s * (h_wp0[j] - h_cur[j]) for j in c.joints})
      step_and_record()
    q_cur, h_cur = q_t, h_wp0
  for _ in range(round(0.25 / dt)):
    step_and_record()
  for idx, wp in enumerate(rj_seq):
    q_t = np.asarray(wp['q_arm'], float)
    h_t = {j: float(wp['hand'][j]) for j in c.joints}
    state['subphase'] = f'{idx + 1}/{len(rj_seq)}: {wp["name"]}'
    state['cam'] = 'rj45_close'
    dur = float(wp['duration'])
    n = max(1, round(dur / dt))
    for k in range(1, n + 1):
      s = bench.cell.smooth(k / n)
      c.command(d, q_cur + s * (q_t - q_cur), {j: h_cur[j] + s * (h_t[j] - h_cur[j]) for j in c.joints})
      step_and_record()
    if ('Pull 52' in wp['name'] or 'Hold' in wp['name']) and 'rj45' not in keyframes:
      snap_keyframe('rj45')
    q_cur, h_cur = q_t, h_t
  for _ in range(round(0.4 / dt)):
    step_and_record()
  mt = rw.rj45_metrics(m, d)
  print(f'[5/5 RJ45] end_pull={mt["pull_mm"]:+.2f}mm seated={mt["seated_c0"]} frames={frames}', flush=True)

  # ==================== FINALE: THUMBS UP (350 mA, 1.0x) ====================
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
    state.update({'station': 'ORCA Hand v2', 'subphase': 'Thumbs Up!', 'speed': 1.0, 'limit_label': '350 mA', 'cam': 'thumbs_up'})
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

  # Save 6-panel keyframe sheet (3x2 grid)
  tw, th = 640, 360
  sheet = Image.new('RGB', (tw * 3, th * 2), (14, 17, 22))
  for i, key in enumerate(('cut', 'screw', 'bottle', 'drill', 'rj45', 'thumbs_up')):
    if key in keyframes:
      tile = Image.fromarray(keyframes[key]).resize((tw, th), Image.Resampling.LANCZOS)
      sheet.paste(tile, ((i % 3) * tw, (i // 3) * th))
  sheet.save(SHEET_PATH)

  dur = frames / FPS
  mb = MP4_PATH.stat().st_size / (1024 * 1024)
  print(f'SAVED VIDEO: {MP4_PATH} ({frames} frames, {dur:.1f}s, {mb:.2f} MB)')
  print(f'SAVED SHEET: {SHEET_PATH}')


if __name__ == '__main__':
  main()
