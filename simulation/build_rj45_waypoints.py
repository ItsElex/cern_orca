"""Solve and verify the UR5 + ORCA Hand RJ45 Unplug & Replug sequence (Station 5)
using the exact proven 3-finger pinch + index latch-press geometry from orca-hand-rj45-swap.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
import mujoco
import numpy as np
from PIL import Image, ImageDraw

WORKSHOP = Path(__file__).resolve().parents[1]
if str(WORKSHOP) not in sys.path:
  sys.path.insert(0, str(WORKSHOP))

from simulation import bench
from simulation import bottle_workshop as bw
from simulation import drill_workshop as dw
from simulation import rj45_workshop as rw


def _quat_to_mat(q: np.ndarray) -> np.ndarray:
  R = np.zeros(9)
  mujoco.mju_quat2Mat(R, np.asarray(q, float))
  return R.reshape(3, 3)


def _mat_to_quat(R: np.ndarray) -> np.ndarray:
  q = np.zeros(4)
  mujoco.mju_mat2Quat(q, R.ravel())
  return q


def main():
  c = rw.Cell()
  m = c.model
  d = mujoco.MjData(m)
  mujoco.mj_resetData(m, d)
  c.pose(d, c.home, {j: 0.0 for j in c.joints})
  rw.reset_workpiece(m, d)
  mujoco.mj_kinematics(m, d)

  # 1) Measure fixed rigid offset between orca_right_mount and orca_right_base
  p_mnt0, q_mnt0 = c.mount_pose(d)
  R_mnt0 = _quat_to_mat(q_mnt0)
  bid_base = m.body('orca_right_base').id
  p_bas0 = d.xpos[bid_base].copy()
  R_bas0 = _quat_to_mat(d.xquat[bid_base])
  # T_base_to_mount: mount expressed in base frame
  R_b2m = R_bas0.T @ R_mnt0
  p_b2m = R_bas0.T @ (p_mnt0 - p_bas0)

  # 2) Exact proven orca_right_base pose in switch port frame (from orca-hand-rj45-swap, ZERO shift!)
  p_base_in_port = np.array([0.23811, -0.06225, 0.07965])
  R_base_in_port = _quat_to_mat(np.array([0.8660, -0.1541, 0.0571, 0.4723]))

  def mount_target_from_port_offset(dp_port: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    p_base_w = rw.RJ45_PORT_WORLD + rw.RJ45_ROT @ (p_base_in_port + dp_port)
    R_base_w = rw.RJ45_ROT @ R_base_in_port
    p_mnt_w = p_base_w + R_base_w @ p_b2m
    R_mnt_w = R_base_w @ R_b2m
    return p_mnt_w, _mat_to_quat(R_mnt_w)

  # Load exact proven hand postures from recorded_waypoints.json
  raw_wps = json.load(open(r'C:\Users\aendrese\.gemini\antigravity\scratch\orca-hand-rj45-swap\recorded_waypoints.json'))['waypoints']

  def extract_hand(idx: int) -> dict[str, float]:
    out = {j: 0.0 for j in c.joints}
    for k, v in raw_wps[idx]['joints'].items():
      k2 = k.removeprefix('orca_right_')
      if k2 in out:
        out[k2] = float(v)
    return out

  h_open = extract_hand(4)    # Move In To Cable (open thumb/middle, index raised clearly above switch)
  h_pinch = extract_hand(5)   # Re-Grasp Pinch (firm thumb + middle pinch on grippable Cat6 strain-relief!)
  h_pinch['thumb_cmc'] += 0.12
  h_pinch['middle_mcp'] += 0.12
  h_latch = extract_hand(6)   # Press Latch (index depresses latch paddle to 16 deg!)
  h_latch['thumb_cmc'] += 0.12
  h_latch['middle_mcp'] += 0.12
  h_hold = extract_hand(7)    # Slow Pull & Hold (index lifted cleanly, thumb+middle hold cable!)
  h_hold['thumb_cmc'] += 0.12
  h_hold['middle_mcp'] += 0.12

  def solve(dp_port, q_seed):
    p_w, q_w = mount_target_from_port_offset(np.asarray(dp_port, float))
    q_sol = c.ik(d, p_w, q_w, q_seed)
    assert q_sol is not None, f'IK failed for dp_port={dp_port} (world={np.round(p_w*1000, 1)} mm)'
    return q_sol

  # Solve smooth collision-free UR5 IK chain for RJ45 Unlatch & Unplug
  q_reach = solve([0.110, 0.000, 0.120], c.home)
  q_pre = solve([0.065, 0.000, 0.008], q_reach)
  q_grasp = solve([0.000, 0.000, 0.000], q_pre)
  q_unlatch = solve([0.014, 0.000, 0.000], q_grasp)
  q_pull = solve([0.062, 0.000, 0.012], q_unlatch)
  q_ret = solve([0.095, 0.000, 0.055], q_pull)

  def wp(name, q_arm, hand, dur):
    return {'name': name, 'q_arm': [float(x) for x in q_arm], 'hand': {k: float(v) for k, v in hand.items()}, 'duration': float(dur)}

  seq = [
      wp('Home', c.home, h_open, 0.5),
      wp('Reach', q_reach, h_open, 1.0),
      wp('Pre-Grasp', q_pre, h_open, 0.8),
      wp('Approach', q_grasp, h_open, 0.8),
      wp('Pinch', q_grasp, h_pinch, 0.7),
      wp('Press Latch', q_grasp, h_latch, 0.6),
      wp('Unlatch Pull', q_unlatch, h_latch, 0.5),
      wp('Pull Out', q_pull, h_hold, 0.9),
      wp('Hold Unplugged', q_pull, h_hold, 0.7),
      wp('Release', q_pull, h_open, 0.5),
      wp('Retreat', q_ret, h_open, 0.7),
      wp('Home', c.home, h_open, 1.0),
  ]

  # Run full physics verification + render 4 keyframe views
  mujoco.mj_resetData(m, d)
  q_cur = np.asarray(seq[0]['q_arm'], float)
  h_cur = dict(seq[0]['hand'])
  c.pose(d, q_cur, h_cur)
  bw.reset_workpiece(m, d)
  dw.reset_workpiece(m, d)
  rw.reset_workpiece(m, d)
  c.command(d, q_cur, h_cur)
  for _ in range(150):
    mujoco.mj_step(m, d)

  ren = mujoco.Renderer(m, 480, 640)
  cam = mujoco.MjvCamera()
  at, dist, az, el = rw.closeup()
  cam.lookat[:] = at
  cam.distance = 0.28
  cam.azimuth = 128.0
  cam.elevation = -16.0
  snaps = {}

  dt = m.opt.timestep
  peak_pull = 0.0
  peak_latch = 0.0
  for item in seq[1:]:
    q_to = np.asarray(item['q_arm'], float)
    h_to = dict(item['hand'])
    n_steps = max(2, int(round(float(item['duration']) / dt)))
    q_from = q_cur.copy()
    h_from = dict(h_cur)
    for k in range(1, n_steps + 1):
      u = k / n_steps
      s = u * u * (3.0 - 2.0 * u)
      c.command(d, q_from + s * (q_to - q_from), {j: h_from[j] + s * (h_to[j] - h_from[j]) for j in c.joints})
      mujoco.mj_step(m, d)
      mt = rw.rj45_metrics(m, d)
      peak_pull = max(peak_pull, mt['pull_mm'])
      peak_latch = max(peak_latch, mt['latch_deg'])
    q_cur = q_to.copy()
    h_cur = dict(h_to)
    mt = rw.rj45_metrics(m, d)
    p_sw = rw.world_to_sw(d.xpos[m.body('rj45_plug').id])
    dz_mm = (float(p_sw[2]) - rw.RJ45_PORT_Z_LOCAL) * 1000.0
    gap_mm = float(np.linalg.norm(d.site('orca_right_thumb_pad').xpos - d.site('orca_right_middle_pad').xpos) * 1000.0)
    print(f"{item['name']:15s} | pull={mt['pull_mm']:+6.1f}mm dy={mt['dy_mm']:+5.1f}mm dz={dz_mm:+5.1f}mm latch={mt['latch_deg']:4.1f}deg gap={gap_mm:4.1f}mm | unpl={mt['unplugged']} seated={mt['seated_c0']}")
    if item['name'] in ('Pinch', 'Press Latch', 'Hold Unplugged', 'Retreat'):
      ren.update_scene(d, cam)
      snaps[item['name']] = ren.render().copy()

  print(f'SUMMARY: peak_pull={peak_pull:.1f}mm, peak_latch={peak_latch:.1f}deg')
  out_json = WORKSHOP / 'trajectories' / 'combined' / 'waypoints_rj45.json'
  out_json.write_text(json.dumps(seq, indent=2), encoding='utf-8')
  print('Saved:', out_json)

  keys = list(snaps.keys())
  sheet = Image.new('RGB', (1280, 960))
  for i, k in enumerate(keys[:4]):
    im = Image.fromarray(snaps[k])
    dr = ImageDraw.Draw(im)
    dr.rectangle([8, 8, 280, 34], fill=(18, 22, 28))
    dr.text((14, 14), f'{i + 1}. {k}', fill=(255, 220, 40))
    sheet.paste(im, ((i % 2) * 640, (i // 2) * 480))
  out_png = r'C:\Users\aendrese\.gemini\antigravity\brain\e06874ab-4ccc-47a5-bc20-55b757e76f6b\rj45_task_verified.png'
  sheet.save(out_png)
  print('Saved:', out_png)


if __name__ == '__main__':
  main()
