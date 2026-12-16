"""Offline end-to-end TCP tests for hardware/crf_orca_hand_point.py (CRF Packet 801)."""
from __future__ import annotations

from contextlib import redirect_stdout
import io
import threading
import unittest
from unittest.mock import patch

from hardware import crf_orca_coordinator as coord
from hardware import crf_orca_hand_point as hand_pt


class CrfOrcaHandPointTest(unittest.TestCase):
  def _start_server(self, backend):
    srv = hand_pt.OrcaHandPointServer(('127.0.0.1', 0), backend)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    return srv, port

  def test_mock_tcp_priority_lock_rom_clamp_and_igripper(self):
    backend = hand_pt.MockOrcaBackend()
    srv, port = self._start_server(backend)
    try:
      # Dry-run client can read status without locking
      ro = hand_pt.CrfOrcaHandClient(host='127.0.0.1', port=port, dry_run=True)
      st = ro.get_status()
      self.assertEqual(st['backend'], 'mock')
      self.assertIsNone(st['lockedPriority'])
      # Unlocked write must be rejected
      err = ro.send({'command': 'setCurrentLimits', 'priority': 1, 'limits_ma': 400.0})
      self.assertEqual(err['command'], 'error')
      ro.close()

      # Live client locks priority=1, caps current at 880 mA, flips abduction & clamps ROM
      cli = hand_pt.CrfOrcaHandClient(host='127.0.0.1', port=port, priority=1, dry_run=False)
      cli.set_current_limit(1200.0)
      cli.command_hand_rad({'index_abd': 0.2, 'thumb_mcp': 5.0, 'wrist': 0.1})
      st = cli.get_status()
      self.assertEqual(st['lockedPriority'], 1)
      self.assertEqual(st['currentLimitsMa']['thumb_mcp'], 880.0)
      self.assertLess(st['jointPositionsDeg']['index_abd'], 0.0)
      self.assertAlmostEqual(st['jointPositionsDeg']['thumb_mcp'], 103.93, places=2)
      self.assertGreater(st['jointPositionsDeg']['wrist'], 0.0)

      # IGripper-compatible 0..100% open/close
      cli.set_percentage_pos(50.0)
      st2 = cli.get_status()
      self.assertAlmostEqual(st2['percentagePosition'], 50.0)
      self.assertGreater(st2['jointPositionsDeg']['index_mcp'], 20.0)
      cli.close()
    finally:
      srv.shutdown()
      srv.server_close()

  def test_coordinator_hand_only_over_crf_tcp(self):
    backend = hand_pt.MockOrcaBackend()
    srv, port = self._start_server(backend)
    try:
      buf = io.StringIO()
      with patch.object(coord.time, 'sleep', return_value=None), redirect_stdout(buf):
        rc = coord.main([
            '--task', 'waypoints_thumbs_up.json',
            '--hand-only',
            '--hand-backend', 'crf',
            '--hand-port', str(port),
            '--run',
        ])
      self.assertEqual(rc, 0, buf.getvalue())
      self.assertIn('Connected to CRF OrcaHandPoint', buf.getvalue())
      # Last thumbs-up pose curls middle/ring/pinky MCP > 90 deg
      self.assertGreater(backend.positions_deg['middle_mcp'], 90.0)
      self.assertEqual(backend.current_limits_ma['thumb_mcp'], 300.0)
    finally:
      srv.shutdown()
      srv.server_close()

  def test_sim_mujoco_backend_over_crf_tcp(self):
    backend = hand_pt.SimOrcaBackend()
    srv, port = self._start_server(backend)
    try:
      cli = hand_pt.CrfOrcaHandClient(host='127.0.0.1', port=port, priority=1, dry_run=False)
      cli.set_current_limit(400.0)
      cli.command_hand_rad({'index_mcp': 0.8, 'index_pip': 0.8, 'index_abd': 0.15})
      st = cli.get_status()
      self.assertEqual(st['backend'], 'sim')
      self.assertGreater(st['jointPositionsDeg']['index_mcp'], 20.0)
      self.assertLess(st['jointPositionsDeg']['index_abd'], 0.0)
      self.assertEqual(len(st['motorCurrentsMa']), 17)
      cli.close()
    finally:
      srv.shutdown()
      srv.server_close()


if __name__ == '__main__':
  unittest.main()
