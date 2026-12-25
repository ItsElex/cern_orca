"""Verification suite for 3-Agent Meeting Board Packages A, B, and C (Hardware Safety, Telemetry, Stress)."""
from __future__ import annotations

import math
import unittest

import mujoco
import numpy as np

from hardware import crf_orca_coordinator as coord
from hardware import crf_orca_hand_point as hp
from simulation import rj45_workshop
from workbench_dynamixel import dynamixel_model as dxl


class _FakeOrcaCore4d7cd9a:
  """Mock matching upstream orcahand/orca_core 4d7cd9a API semantics."""

  def __init__(self, fail_current_read: bool = False) -> None:
    self.calls: list[tuple[str, object]] = []
    self.fail_current_read = fail_current_read
    self.measured_deg: dict[str, float] = {j: 12.5 for j in coord.MOTOR_ORDERED_JOINTS}
    self.currents_arr: list[float] = [float(100 + i * 5) for i in range(17)]

  def set_control_mode(self, mode: str) -> None:
    self.calls.append(('set_control_mode', mode))

  def set_max_current(self, val) -> None:
    # Upstream 4d7cd9a accepts scalar float or 17-element motor-ordered sequence
    if isinstance(val, dict):
      raise TypeError('upstream 4d7cd9a does not accept dict')
    self.calls.append(('set_max_current', val))

  def enable_torque(self) -> None:
    self.calls.append(('enable_torque', None))

  def disable_torque(self) -> None:
    self.calls.append(('disable_torque', None))

  def set_joint_pos(self, pos_deg: dict[str, float], num_steps: int = 1, step_size: float = 0.0) -> None:
    self.calls.append(('set_joint_pos', dict(pos_deg)))

  def get_joint_pos(self, as_list: bool = False):
    self.calls.append(('get_joint_pos', as_list))
    if as_list:
      return [self.measured_deg[j] for j in coord.MOTOR_ORDERED_JOINTS]
    return dict(self.measured_deg)

  def get_motor_current(self):
    self.calls.append(('get_motor_current', None))
    if self.fail_current_read:
      raise RuntimeError('USB bus timeout')
    return list(self.currents_arr)

  def disconnect(self) -> None:
    self.calls.append(('disconnect', None))


class BoardHardeningTest(unittest.TestCase):
  def test_package_a_disarmed_startup_and_arming_order(self):
    fake = _FakeOrcaCore4d7cd9a()
    bridge = coord.OrcaHandBridge(dry_run=False, auto_arm=False, hand_instance=fake)
    backend = hp.HardwareOrcaBackend(bridge=bridge)

    # Must start DISARMED with zero torque-enable calls
    self.assertFalse(backend.armed)
    self.assertEqual([c[0] for c in fake.calls], [])
    with self.assertRaises(RuntimeError):
      backend.set_joint_positions_deg({'index_mcp': 30.0})

    # Arming must set Mode 5 and current limits BEFORE enable_torque
    backend.arm({'index_mcp': 420.0, 'middle_mcp': 500.0})
    self.assertTrue(backend.armed)
    names = [c[0] for c in fake.calls]
    self.assertEqual(names[:3], ['set_control_mode', 'set_max_current', 'enable_torque'])
    # Verify upstream 4d7cd9a 17-element motor-ordered sequence was passed
    sent_limits = fake.calls[1][1]
    self.assertIsInstance(sent_limits, list)
    self.assertEqual(len(sent_limits), 17)
    self.assertEqual(sent_limits[coord.JOINT_TO_MOTOR_ID['index_mcp'] - 1], 420.0)

  def test_package_a_drop_proof_safe_stop_and_isolation(self):
    fake = _FakeOrcaCore4d7cd9a()
    bridge = coord.OrcaHandBridge(dry_run=False, auto_arm=False, hand_instance=fake)
    bridge.arm(550.0)
    bridge.command_hand_deg({'index_mcp': 60.0})

    # 1. Holding stop: freezes last commanded target (60.0) at <= 350 mA, does NOT jump to measured (12.5)
    fake.calls.clear()
    bridge.stop(holding=True, hold_current_ma=220.0)
    pos_calls = [c[1] for c in fake.calls if c[0] == 'set_joint_pos']
    self.assertTrue(pos_calls)
    self.assertEqual(pos_calls[-1]['index_mcp'], 60.0)

    # 2. Empty/jammed stop: reads measured pose (12.5) and commands it at 150 mA
    fake.calls.clear()
    bridge.stop(holding=False)
    pos_calls = [c[1] for c in fake.calls if c[0] == 'set_joint_pos']
    self.assertEqual(pos_calls[-1]['index_mcp'], 12.5)
    lim_calls = [c[1] for c in fake.calls if c[0] == 'set_max_current']
    self.assertEqual(lim_calls[-1], 150.0)

    # 3. safe_stop isolates UR5 failure so ORCA stop still executes
    class _FailingUr5:
      def soft_stop(self):
        raise ConnectionError('UR5 socket dropped')

    fake.calls.clear()
    coord.safe_stop(_FailingUr5(), bridge, holding=True)
    self.assertTrue(any(c[0] == 'set_joint_pos' for c in fake.calls))

  def test_package_a_honest_hardware_telemetry_and_fault_flag(self):
    fake = _FakeOrcaCore4d7cd9a(fail_current_read=False)
    bridge = coord.OrcaHandBridge(dry_run=False, auto_arm=False, hand_instance=fake)
    backend = hp.HardwareOrcaBackend(bridge=bridge)
    backend.arm(400.0)
    backend.set_joint_positions_deg({'index_mcp': 55.0})

    st = backend.get_status()
    self.assertTrue(st['telemetryValid'])
    self.assertEqual(st['telemetryError'], '')
    self.assertEqual(st['commandedPositionsDeg']['index_mcp'], 55.0)
    # Must report real measured position (12.5), NOT last command (55.0)!
    self.assertEqual(st['jointPositionsDeg']['index_mcp'], 12.5)
    self.assertEqual(st['motorCurrentsMa']['index_mcp'], 110.0)

    # Current-read error must NOT fabricate 0 mA
    fake.fail_current_read = True
    st_err = backend.get_status()
    self.assertFalse(st_err['telemetryValid'])
    self.assertIn('USB bus timeout', st_err['telemetryError'])
    self.assertEqual(st_err['motorCurrentsMa'], {})

  def test_package_a_observer_disconnect_does_not_clear_owner_lock(self):
    backend = hp.MockOrcaBackend()
    mgr = hp.OrcaHandManager(backend)
    self.assertEqual(mgr.handle({'command': 'lockControl', 'priority': 1}, conn_id=101)['command'], 'reply')
    # Observer (conn_id=202) reads status and disconnects -> owner lock & hand state must stay intact!
    mgr.handle({'command': 'getStatus'}, conn_id=202)
    mgr.on_socket_closed(conn_id=202)
    self.assertEqual(mgr._owner_priority, 1)
    self.assertFalse(backend.stopped)
    # Owner (conn_id=101) disconnects -> stops & unlocks
    mgr.on_socket_closed(conn_id=101)
    self.assertIsNone(mgr._owner_priority)
    self.assertTrue(backend.stopped)

  def test_package_a_continuous_blocked_on_direct_real_hardware(self):
    with self.assertRaises(SystemExit):
      coord.main(['--task', 'waypoints_cut.json', '--backend', 'direct', '--run', '--continuous'])

  def test_package_b_17_joint_abduction_round_trip_and_wrist_contact_exclusion(self):
    orca_real = coord._load_orca_real()
    sim_in = {j: 0.25 if j in orca_real.FLIPPED else 0.40 for j in coord.MOTOR_ORDERED_JOINTS}
    real_deg = orca_real.to_real(sim_in)
    # Digital twin from_real conversion
    sim_out = {
        k: math.radians((-float(v)) if k in orca_real.FLIPPED else float(v))
        for k, v in real_deg.items()
    }
    for j in coord.MOTOR_ORDERED_JOINTS:
      self.assertAlmostEqual(sim_out[j], sim_in[j], places=6, msg=f'Sign-flip round-trip failed for {j}')

    # Mode 4 XC430 wrist must never trigger current-based contact=True
    c = rj45_workshop.Cell()
    d = mujoco.MjData(c.model)
    motors = dxl.OrcaDynamixelController(c, model=c.model)
    c.pose(d, c.home, {'wrist': 0.0})
    d.ctrl[c.uhand['wrist']] = 0.6  # large wrist error
    for _ in range(10):
      mujoco.mj_step(c.model, d)
    wrist_row = next(r for r in motors.get_telemetry(d) if r.joint == 'wrist')
    self.assertFalse(wrist_row.contact)
    self.assertEqual(wrist_row.mode, 'Mode 4 (MTP)')

  def test_package_c_opt_in_finger_ramp_streams_smoothstep(self):
    fake = _FakeOrcaCore4d7cd9a()
    bridge = coord.OrcaHandBridge(dry_run=False, auto_arm=False, hand_instance=fake)
    bridge.arm(400.0)
    fake.calls.clear()
    bridge.command_hand_deg({'index_mcp': 50.0}, ramp_s=0.12, hz=25.0)
    pos_cmds = [c[1]['index_mcp'] for c in fake.calls if c[0] == 'set_joint_pos']
    self.assertGreaterEqual(len(pos_cmds), 3)
    self.assertAlmostEqual(pos_cmds[-1], 50.0, places=3)
    # Monotonically non-decreasing ramp from 0 -> 50 deg
    self.assertTrue(all(a <= b + 1e-6 for a, b in zip(pos_cmds, pos_cmds[1:])))

  def test_installed_orca_core_014_contract(self):
    import orca_core
    from orca_core import OrcaHand
    from orca_core.joint_position import OrcaJointPositions

    for method in (
        'connect', 'disconnect', 'enable_torque', 'disable_torque',
        'set_control_mode', 'set_max_current', 'set_joint_positions',
        'get_joint_position', 'get_motor_current',
    ):
      self.assertTrue(hasattr(OrcaHand, method), f'Missing {method} on installed orca_core.OrcaHand')

    pos = OrcaJointPositions({'wrist': 4.0, 'index_mcp': 32.5})
    norm = coord._normalize_joint_positions(pos)
    self.assertEqual(norm['wrist'], 4.0)
    self.assertEqual(norm['index_mcp'], 32.5)


if __name__ == '__main__':
  unittest.main()
