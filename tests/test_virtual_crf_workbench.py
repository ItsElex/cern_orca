"""Physics-in-the-loop end-to-end CRF TCP tests on a shared MuJoCo 5-station workbench."""
from __future__ import annotations

from contextlib import redirect_stdout
import io
import json
import unittest
from unittest.mock import patch

from hardware import crf_orca_coordinator as coord
from hardware.virtual_crf_workbench import VirtualCrfWorkbench


class VirtualCrfWorkbenchPhysicsTest(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    cls.cell = VirtualCrfWorkbench(host='127.0.0.1', arm_port=0, hand_port=0)
    cls.cell.start()

  @classmethod
  def tearDownClass(cls):
    cls.cell.close()

  def _run_task_over_crf(self, task_name: str, speed_scale: float = 0.8) -> dict:
    path = coord.resolve_task_path(task_name)
    wps = json.loads(path.read_text(encoding='utf-8'))
    self.cell.wb.reset(initial_q_arm=wps[0]['q_arm'], initial_hand=wps[0]['hand'])
    buf = io.StringIO()
    with patch.object(coord.time, 'sleep', return_value=None), redirect_stdout(buf):
      rc = coord.main([
          '--task', task_name,
          '--backend', 'crf',
          '--port', str(self.cell.arm_port),
          '--hand-backend', 'crf',
          '--hand-port', str(self.cell.hand_port),
          '--speed-scale', str(speed_scale),
          '--run',
      ])
    self.assertEqual(rc, 0, buf.getvalue())
    return self.cell.wb.get_metrics()

  def test_cut_wire_over_crf_tcp(self):
    metrics = self._run_task_over_crf('waypoints_cut.json')
    self.assertTrue(metrics['wire_cut'], f'Expected wire_cut=True over CRF TCP, got {metrics}')

  def test_drill_lift_and_trigger_over_crf_tcp(self):
    metrics = self._run_task_over_crf('waypoints_drill.json')
    self.assertGreaterEqual(metrics['peak_drill_lift_mm'], 40.0, metrics)
    self.assertGreaterEqual(metrics['peak_drill_trigger_mm'], 4.0, metrics)

  def test_rj45_frontal_unplug_over_crf_tcp(self):
    metrics = self._run_task_over_crf('waypoints_rj45_frontal.json')
    self.assertGreaterEqual(metrics['rj45_peak_pull_mm'], 25.0, metrics)


if __name__ == '__main__':
  unittest.main()
