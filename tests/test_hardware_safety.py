"""Hardware safety & speed audit across all 6 production UR5 + ORCA Hand v2 trajectories."""
from __future__ import annotations

import json
import math
import unittest

from hardware import crf_orca_coordinator as coord

PRODUCTION_TASKS = (
    'waypoints_cut.json',
    'waypoints_screw.json',
    'waypoints_bottle.json',
    'waypoints_drill.json',
    'waypoints_rj45_frontal.json',
    'waypoints_thumbs_up.json',
)

MAX_IMPLIED_JOINT_VEL_RAD_S = 2.0
MAX_SAFE_CURRENT_MA = 880.0


class HardwareSafetyAuditTest(unittest.TestCase):
  def test_all_production_trajectories_pass_safety_and_rom_audit(self):
    for task_name in PRODUCTION_TASKS:
      with self.subTest(task=task_name):
        path = coord.resolve_task_path(task_name)
        wps = json.loads(path.read_text(encoding='utf-8'))

        # 1. Structure, finite UR5 joints within +/-2*pi, positive durations, zero ORCA ROM violations
        errors = coord.validate_waypoints(wps, rom_tol_deg=0.01)
        self.assertEqual(errors, [], f'{task_name} failed validation: {errors}')

        # 2. Implied UR5 joint velocity cap between consecutive waypoints
        max_vel = 0.0
        worst_seg = ''
        for i in range(1, len(wps)):
          prev_q = wps[i - 1]['q_arm']
          curr_q = wps[i]['q_arm']
          dur = float(wps[i].get('duration', 0.5))
          dq = max(abs(a - b) for a, b in zip(curr_q, prev_q))
          vel = dq / dur
          if vel > max_vel:
            max_vel = vel
            worst_seg = f'WP[{i}]->{wps[i]["name"]} (dq={math.degrees(dq):.1f}deg in {dur:.2f}s)'
        self.assertLessEqual(
            max_vel,
            MAX_IMPLIED_JOINT_VEL_RAD_S,
            f'{task_name} exceeds {MAX_IMPLIED_JOINT_VEL_RAD_S} rad/s at {worst_seg}: {max_vel:.2f} rad/s',
        )

        # 3. Current preset is strictly below orca_core hardware max
        preset = coord._infer_preset(path, None)
        if isinstance(preset, dict):
          self.assertTrue(preset)
          self.assertLessEqual(max(preset.values()), MAX_SAFE_CURRENT_MA)
        else:
          self.assertLessEqual(preset, MAX_SAFE_CURRENT_MA)


if __name__ == '__main__':
  unittest.main()
