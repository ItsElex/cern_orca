"""Headless sweep of real XC330 Goal Current (mA) limits on the DeWalt DCD791 Drill task."""
from __future__ import annotations

import json
import sys
from pathlib import Path
import mujoco
import numpy as np

DXL_DIR = Path(__file__).resolve().parent
WORKSHOP = DXL_DIR.parent
sys.path.insert(0, str(DXL_DIR))
sys.path.insert(1, str(WORKSHOP))

from simulation import bottle_workshop as bw
from simulation import drill_workshop as dw
from dynamixel_model import OrcaDynamixelController


def run_drill_at_current(finger_ma: float, wrist_pwm: float = 1.0) -> dict:
  c = dw.Cell()
  dxl = OrcaDynamixelController(c, default_finger_current_ma=finger_ma, wrist_pwm_frac=wrist_pwm)
  d = mujoco.MjData(c.model)
  mujoco.mj_resetData(c.model, d)
  seq = json.loads((WORKSHOP / 'trajectories' / 'combined' / 'waypoints_drill.json').read_text(encoding='utf-8'))
  q_arm = np.asarray(seq[0]['q_arm'], float)
  h_cur = dict(seq[0]['hand'])
  c.pose(d, q_arm, h_cur)
  bw.reset_workpiece(c.model, d)
  dw.reset_workpiece(c.model, d)
  c.command(d, q_arm, h_cur)
  for _ in range(150):
    mujoco.mj_step(c.model, d)

  dt = c.model.opt.timestep
  bid = c.model.body('dewalt_drill').id
  tq = int(c.model.joint('dewalt_trigger_slide').qposadr[0])
  base_z = float(d.xpos[bid][2])
  lift_dz = 0.0
  lift_rzz = 0.0
  peak_trig = 0.0
  peak_cur_ma = 0.0
  peak_total_ma = 0.0
  sat_fingers_at_lift = 0
  contact_fingers_at_lift = 0
  top_motors_at_lift = []

  for wp in seq[1:]:
    q_to = np.asarray(wp['q_arm'], float)
    h_to = dict(wp['hand'])
    n_steps = max(2, int(round(float(wp['duration']) / dt)))
    q_from = q_arm.copy()
    h_from = dict(h_cur)
    for k in range(1, n_steps + 1):
      u = k / n_steps
      s = u * u * (3.0 - 2.0 * u)
      c.command(
          d,
          q_from + s * (q_to - q_from),
          {j: h_from.get(j, 0.0) + s * (h_to.get(j, 0.0) - h_from.get(j, 0.0)) for j in c.joints},
      )
      mujoco.mj_step(c.model, d)

      if k % 20 == 0:
        tel = dxl.get_telemetry(d)
        f_curs = [abs(t.present_current_ma) for t in tel if t.model == 'XC330']
        peak_cur_ma = max(peak_cur_ma, max(f_curs))
        peak_total_ma = max(peak_total_ma, sum(abs(t.present_current_ma) for t in tel))
        peak_trig = max(peak_trig, float(d.qpos[tq]) * 1000.0)

    q_arm = q_to.copy()
    h_cur = dict(h_to)
    if wp['name'] == 'Hold Trigger':
      lift_dz = (float(d.xpos[bid][2]) - base_z) * 1000.0
      lift_rzz = float(d.xmat[bid].reshape(3, 3)[2, 2])
      tel = dxl.get_telemetry(d)
      sat_fingers_at_lift = sum(1 for t in tel if t.model == 'XC330' and t.saturated)
      contact_fingers_at_lift = sum(1 for t in tel if t.model == 'XC330' and t.contact)
      top_motors_at_lift = sorted(
          [(t.joint, round(t.present_current_ma, 1), round(t.err_deg, 1), t.contact) for t in tel],
          key=lambda x: abs(x[1]),
          reverse=True,
      )[:5]

  end_rzz = float(d.xmat[bid].reshape(3, 3)[2, 2])
  return {
      'goal_ma': finger_ma,
      'lift_dz_mm': round(lift_dz, 1),
      'lift_rzz': round(lift_rzz, 3),
      'peak_trig_mm': round(peak_trig, 1),
      'end_rzz': round(end_rzz, 3),
      'peak_finger_ma': round(peak_cur_ma, 1),
      'peak_total_ma': round(peak_total_ma, 0),
      'sat_at_lift': sat_fingers_at_lift,
      'contacts_at_lift': contact_fingers_at_lift,
      'top5_lift': top_motors_at_lift,
  }


if __name__ == '__main__':
  print('=== XC330 Goal Current Sweep on DeWalt DCD791 (1.25 kg) ===')
  for ma in [150, 300, 450, 600, 800]:
    r = run_drill_at_current(ma)
    print(
        f"Goal={r['goal_ma']:3d}mA | lift={r['lift_dz_mm']:5.1f}mm Rzz={r['lift_rzz']:+.3f} "
        f"| trig={r['peak_trig_mm']:4.1f}mm | endRzz={r['end_rzz']:+.3f} "
        f"| peak1={r['peak_finger_ma']:5.1f}mA sum={r['peak_total_ma']:4.0f}mA "
        f"| sat={r['sat_at_lift']} con={r['contacts_at_lift']}"
    )
    if ma in (300, 600):
      print('   Top 5 loaded joints at Hold Trigger:', r['top5_lift'])
