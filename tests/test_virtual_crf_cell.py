"""Loopback integration tests for the two offline CRF points."""

import json
import math
import threading
import time
import unittest
from unittest.mock import patch

from hardware import crf_orca_coordinator as coord
from hardware.crf_orca_hand_point import MockOrcaBackend, OrcaHandPointServer
from hardware.crf_ur5_sim_point import Ur5SimPointServer


TASK = 'waypoints_thumbs_up.json'


class VirtualCrfCellTest(unittest.TestCase):
  def setUp(self):
    addr = ('127.0.0.1', 0)
    self.backend = MockOrcaBackend()
    self.arm = Ur5SimPointServer(addr)
    self.addCleanup(self.arm.server_close)
    self.hand = OrcaHandPointServer(addr, self.backend)
    self.addCleanup(self.hand.server_close)
    for server in (self.arm, self.hand):
      thread = threading.Thread(target=server.serve_forever, args=(0.01,))
      thread.start()
      self.addCleanup(thread.join)
      self.addCleanup(server.shutdown)

    self.args = [
        '--task', TASK, '--backend', 'crf', '--port', str(self.arm.server_address[1]),
        '--hand-backend', 'crf', '--hand-port', str(self.hand.server_address[1])]

  def status(self, server):
    return server.manager.handle({"command": "getStatus"})["message"]

  def coordinate(self, mode):
    self.assertEqual(coord.main(self.args + [mode]), 0)
    for server in (self.arm, self.hand):
      self.assertIsNone(self.status(server)['lockedPriority'])
    self.assertFalse(self.status(self.arm)['isTrajectoryRunning'])

  def test_run(self):
    self.coordinate('--run')
    final = json.loads(coord.resolve_task_path(TASK).read_text())[-1]
    arm = self.status(self.arm)
    self.assertEqual(arm['jointPositions'], final['q_arm'])
    for key in ('profileVelocity', 'profileAcceleration'):
      self.assertGreater(min(arm[key]), 0)
    real = coord._load_orca_real()
    for joint, degrees in real.to_real(final['hand']).items():
      lo, hi = real.ROM_DEG[joint]
      self.assertAlmostEqual(self.backend.positions_deg[joint], max(lo, min(hi, degrees)))
    self.assertEqual(set(self.backend.current_limits_ma.values()), {300.0})

  def test_dry_run(self):
    with patch.object(self.arm.manager, 'handle', wraps=self.arm.manager.handle) as arm, \
         patch.object(self.hand.manager, 'handle', wraps=self.hand.manager.handle) as hand:
      self.assertEqual(coord.main(self.args + ["--dry-run"]), 0)
      for handler in (arm, hand):
        requests = [call.args[0]['command'] for call in handler.call_args_list]
        self.assertIn('getStatus', requests)
        self.assertLessEqual(set(requests), {'getStatus', 'softStop'} if handler is arm else {'getStatus'})
    self.assertEqual(self.status(self.arm)['jointPositions'], [0.0]*6)
    self.assertEqual(set(self.backend.positions_deg.values()), {0.0})
    self.assertEqual(set(self.backend.current_limits_ma.values()), {350.0})

  def test_priority_validation_and_disconnect(self):
    client = coord.CrfUr5Client(*self.arm.server_address)
    self.addCleanup(client.sock.close)
    client.lock_control()
    observer = coord.CrfUr5Client(*self.arm.server_address, priority=2)
    self.addCleanup(observer.sock.close)
    self.assertEqual(observer.lock_control()['command'], 'error')
    for bad in ([], [0]*5, [math.nan]*6, [math.inf]*6, [-math.tau-0.01]*6):
      reply = client.send(dict(command='appendPath', priority=1, type='joints',
                               data=[[1]*6, bad]))
      self.assertEqual(reply['command'], 'error')
      self.assertEqual(client.get_joint_positions(), [0.0]*6)
    client.sock.close()
    deadline = time.monotonic() + 1
    while observer.get_status()['lockedPriority'] is not None:
      self.assertLess(time.monotonic(), deadline)
      time.sleep(0.01)
