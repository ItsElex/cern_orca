"""Offline unit tests for hardware/crf_orca_coordinator.py (no hardware required)."""
import io
from contextlib import redirect_stdout
from pathlib import Path
import unittest
from unittest.mock import MagicMock, patch

from hardware import crf_orca_coordinator as coord


class HardwareCoordinatorTest(unittest.TestCase):
  def test_sim_hand_rad_to_real_deg_flips_abduction_and_clamps_rom(self):
    out = coord.sim_hand_rad_to_real_deg({
        'wrist': 0.1,
        'index_abd': 0.2,
        'middle_abd': -0.1,
        'ring_abd': 0.15,
        'pinky_abd': -0.2,
        'thumb_mcp': 5.0,    # above ROM_DEG upper bound (103.93)
        'index_pip': -5.0,   # below ROM_DEG lower bound (-9.01)
    })
    self.assertGreater(out['wrist'], 0.0)
    self.assertLess(out['index_abd'], 0.0)
    self.assertGreater(out['middle_abd'], 0.0)
    self.assertLess(out['ring_abd'], 0.0)
    self.assertGreater(out['pinky_abd'], 0.0)
    self.assertAlmostEqual(out['thumb_mcp'], 103.93, places=2)
    self.assertAlmostEqual(out['index_pip'], -9.01, places=2)

  def test_infer_preset_and_override(self):
    self.assertEqual(coord._infer_preset(Path('waypoints_rj45.json'), None), 350.0)
    self.assertEqual(coord._infer_preset(Path('waypoints_bottle.json'), None), 750.0)
    self.assertIsInstance(coord._infer_preset(Path('waypoints_drill.json'), None), dict)
    self.assertEqual(coord._infer_preset(Path('waypoints_unknown.json'), None), 350.0)
    self.assertEqual(coord._infer_preset(Path('waypoints_bottle.json'), 400.0), 400.0)

  def test_orca_bridge_current_cap_and_dry_run_lock(self):
    bridge = object.__new__(coord.OrcaHandBridge)
    bridge.hand = MagicMock()

    # dry_run=True must never send current limits or joint positions
    bridge.dry_run = True
    bridge.set_current_limit(1200.0)
    bridge.command_hand_rad({'index_abd': 0.2})
    bridge.hand.set_max_current.assert_not_called()
    bridge.hand.set_joint_pos.assert_not_called()

    # Live mode must cap currents at 880 mA and apply abduction sign flip
    bridge.dry_run = False
    bridge.set_current_limit(1200.0)
    bridge.hand.set_max_current.assert_called_with(880.0)

    bridge.set_current_limit({'thumb_mcp': 950.0, 'index_mcp': 350.0})
    bridge.hand.set_max_current.assert_called_with({'thumb_mcp': 880.0, 'index_mcp': 350.0})

    bridge.command_hand_rad({'index_abd': 0.2, 'thumb_mcp': 5.0})
    sent = bridge.hand.set_joint_pos.call_args[0][0]
    self.assertLess(sent['index_abd'], 0.0)
    self.assertAlmostEqual(sent['thumb_mcp'], 103.93, places=2)

  def test_resolve_task_path_combined_and_simulation(self):
    self.assertEqual(coord.resolve_task_path('waypoints_drill.json').parent.name, 'combined')
    self.assertEqual(coord.resolve_task_path('waypoints_thumbs_up.json').parent.name, 'combined')
    self.assertEqual(coord.resolve_task_path('waypoints_bottle.json').parent.name, 'simulation')
    self.assertEqual(coord.resolve_task_path('waypoints_rj45_frontal.json').parent.name, 'simulation')
    with self.assertRaises(FileNotFoundError):
      coord.resolve_task_path('waypoints_does_not_exist.json')

  def test_validate_waypoints_catches_bad_arm_and_rom(self):
    self.assertTrue(coord.validate_waypoints([]))
    bad = [{
        'name': 'Bad',
        'q_arm': [0.0, float('nan'), 0.0, 0.0, 0.0, 7.0],
        'duration': -0.1,
        'hand': {'thumb_abd': 1.5},  # 85.9 deg > 53.97 deg ROM
    }]
    errs = coord.validate_waypoints(bad)
    self.assertTrue(any('non-finite' in e for e in errs))
    self.assertTrue(any('2*pi' in e for e in errs))
    self.assertTrue(any('duration' in e for e in errs))
    self.assertTrue(any('thumb_abd' in e for e in errs))

  def test_main_offline_dry_run_all_production_tasks(self):
    tasks = (
        'waypoints_cut.json',
        'waypoints_screw.json',
        'waypoints_bottle.json',
        'waypoints_drill.json',
        'waypoints_rj45_frontal.json',
        'waypoints_thumbs_up.json',
    )
    for task in tasks:
      with self.subTest(task=task):
        buf = io.StringIO()
        with redirect_stdout(buf):
          rc = coord.main(['--task', task, '--dry-run', '--offline'])
        self.assertEqual(rc, 0, buf.getvalue())
        self.assertIn('[OFFLINE DRY-RUN COMPLETE]', buf.getvalue())

  def test_main_mocked_run_sequence(self):
    fake_ur5 = MagicMock()
    fake_ur5.get_joint_positions.return_value = [0.0] * 6
    fake_orca = MagicMock()
    fake_orca.get_summary.return_value = 'ORCA Hand: peak=120mA total=400mA'

    buf = io.StringIO()
    with (
        patch.object(coord, 'CrfUr5Client', return_value=fake_ur5) as mock_ur5_cls,
        patch.object(coord, 'OrcaHandBridge', return_value=fake_orca) as mock_orca_cls,
        patch.object(coord.time, 'sleep', return_value=None),
        redirect_stdout(buf),
    ):
      rc = coord.main(['--task', 'waypoints_thumbs_up.json', '--run', '--speed-scale', '0.15'])

    self.assertEqual(rc, 0, buf.getvalue())
    mock_ur5_cls.assert_called_once_with(host='127.0.0.1', port=9001)
    mock_orca_cls.assert_called_once_with(model_path=None, dry_run=False)
    fake_ur5.lock_control.assert_called_once()
    fake_ur5.set_profile_limits.assert_called_once_with(0.15)
    fake_orca.set_current_limit.assert_called_once_with(300.0)
    self.assertEqual(fake_ur5.move_joints.call_count, 5)
    self.assertEqual(fake_orca.command_hand_rad.call_count, 5)
    fake_ur5.close.assert_called_once()
    fake_orca.close.assert_called_once()


if __name__ == '__main__':
  unittest.main()
