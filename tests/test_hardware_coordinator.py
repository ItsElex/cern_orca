"""Offline unit tests for hardware/crf_orca_coordinator.py (no hardware required)."""
from pathlib import Path
import unittest
from unittest.mock import MagicMock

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


if __name__ == '__main__':
  unittest.main()
