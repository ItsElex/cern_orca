"""Simulated 16x Dynamixel XC330-T288-T + 1x XC430-T240BB-T actuator model matching orcahand/orca_core.

Strictly read-only with respect to orca-workshop: configures the in-memory MjModel
with real XC330 (Operating Mode 5: current_based_position) current-to-torque limits
and XC430 (Operating Mode 4: multi_turn_position) PWM limits, plus real-time
simulated motor current telemetry (mA) and tactile-less contact detection.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import mujoco

# ---------------------------------------------------------------------------
# Exact constants from https://github.com/orcahand/orca_core (v2 right hand)
# ---------------------------------------------------------------------------
# Motor IDs from orca_core/models/v2/orcahand-right/config.yaml
JOINT_TO_MOTOR_ID: dict[str, int] = {
    'wrist': 1,
    'index_pip': 2,
    'index_mcp': 3,
    'index_abd': 4,
    'middle_abd': 5,
    'ring_abd': 6,
    'ring_mcp': 7,
    'ring_pip': 8,
    'middle_pip': 9,
    'middle_mcp': 10,
    'pinky_pip': 11,
    'pinky_mcp': 12,
    'pinky_abd': 13,
    'thumb_abd': 14,
    'thumb_mcp': 15,
    'thumb_dip': 16,
    'thumb_cmc': 17,
}

# Exact joint ROM (deg) and motor-shaft travel (deg) from orca_core/models/v2/shared.yaml
# Spool-to-joint transmission ratio N_i = motor_travel_deg / (rom_max - rom_min)
JOINT_ROMS_DEG: dict[str, tuple[float, float]] = {
    'wrist': (-64.46, 38.51),
    'thumb_cmc': (-40.86, 29.43),
    'thumb_abd': (-14.72, 53.97),
    'thumb_mcp': (-21.26, 103.93),
    'thumb_dip': (-12.57, 106.29),
    'index_abd': (-22.07, 28.64),
    'index_mcp': (-22.75, 103.69),
    'index_pip': (-9.01, 106.43),
    'middle_abd': (-28.60, 24.72),
    'middle_mcp': (-24.91, 100.00),
    'middle_pip': (-12.50, 106.93),
    'ring_abd': (-27.31, 21.48),
    'ring_mcp': (-23.74, 101.55),
    'ring_pip': (-12.80, 104.21),
    'pinky_abd': (-30.86, 27.76),
    'pinky_mcp': (-21.40, 100.76),
    'pinky_pip': (-12.62, 108.40),
}

JOINT_MOTOR_TRAVEL_DEG: dict[str, float] = {
    'wrist': 156.18,
    'thumb_cmc': 59.0,
    'thumb_abd': 56.0,
    'thumb_mcp': 115.0,
    'thumb_dip': 99.0,
    'index_abd': 43.0,
    'index_mcp': 122.0,
    'index_pip': 100.0,
    'middle_abd': 45.0,
    'middle_mcp': 129.0,
    'middle_pip': 101.0,
    'ring_abd': 44.0,
    'ring_mcp': 128.0,
    'ring_pip': 101.0,
    'pinky_abd': 50.0,
    'pinky_mcp': 110.0,
    'pinky_pip': 97.0,
}

# Transmission ratio N_i = d(theta_motor) / d(theta_joint)
JOINT_GEAR_RATIO: dict[str, float] = {
    j: JOINT_MOTOR_TRAVEL_DEG[j] / (JOINT_ROMS_DEG[j][1] - JOINT_ROMS_DEG[j][0])
    for j in JOINT_MOTOR_TRAVEL_DEG
}

# Dynamixel XC330-T288-T (Model 1220) — 16 finger servos (Mode 5: current_based_position, 1.0 mA/LSB)
# ROBOTIS spec: 0.92 N·m @ 11.1V (800 mA stall); 1.00 N·m @ 12.0V (880 mA stall).
XC330_STALL_TORQUE_NM = 0.92        # @ 11.1V, 0.80 A
XC330_STALL_CURRENT_MA = 800.0      # mA at 11.1V stall torque rating
XC330_KT_NM_PER_A = XC330_STALL_TORQUE_NM / (XC330_STALL_CURRENT_MA / 1000.0)  # 1.15 N·m/A
XC330_NO_LOAD_CURRENT_MA = 40.0     # mA internal gearbox friction
XC330_DEFAULT_MAX_CURRENT_MA = 300.0  # orca_core DynamixelClient.default_max_current_ma
XC330_HW_MAX_CURRENT_MA = 910.0       # orca_core DynamixelClient.max_current_ma
XC330_MIN_CURRENT_MA = 50.0           # safe minimum in UI

# Dynamixel XC430-T240BB-T (12V, Model 1080) — 1 wrist servo
# Mode 4: multi_turn_position (NO Goal Current register; uses PWM Limit 0..885)
XC430_STALL_TORQUE_NM = 1.90        # @ 12V, 1.4 A
XC430_STALL_CURRENT_MA = 1400.0
XC430_KT_NM_PER_A = XC430_STALL_TORQUE_NM / (XC430_STALL_CURRENT_MA / 1000.0)  # 1.357 N·m/A
XC430_NO_LOAD_CURRENT_MA = 60.0
XC430_PWM_MAX = 885

# Tendon + pulley mechanical efficiency
TENDON_EFFICIENCY = 0.85

FINGER_GROUPS: dict[str, list[str]] = {
    'thumb': ['thumb_cmc', 'thumb_abd', 'thumb_mcp', 'thumb_dip'],
    'index': ['index_abd', 'index_mcp', 'index_pip'],
    'middle': ['middle_abd', 'middle_mcp', 'middle_pip'],
    'ring': ['ring_abd', 'ring_mcp', 'ring_pip'],
    'pinky': ['pinky_abd', 'pinky_mcp', 'pinky_pip'],
}

ALL_JOINTS_ORDERED: list[str] = [
    'wrist',
    'thumb_cmc', 'thumb_abd', 'thumb_mcp', 'thumb_dip',
    'index_abd', 'index_mcp', 'index_pip',
    'middle_abd', 'middle_mcp', 'middle_pip',
    'ring_abd', 'ring_mcp', 'ring_pip',
    'pinky_abd', 'pinky_mcp', 'pinky_pip',
]


def task_group_currents(task: str) -> dict[str, float]:
  """Shared simulation presets in mA per XC330 finger group."""
  if task in ('rj45', 'seat_push', 'thumbs_up'):
    return dict.fromkeys(FINGER_GROUPS, 350.0)
  if task == 'bottle':
    return dict.fromkeys(FINGER_GROUPS, 820.0)
  limits = dict.fromkeys(FINGER_GROUPS, 550.0)
  if task == 'drill':
    limits['index'] = 350.0
  return limits


def joint_torque_limit_from_current_ma(joint: str, current_ma: float) -> float:
  """Compute max joint torque (N·m) for an XC330 finger servo at goal_current (mA)."""
  ratio = JOINT_GEAR_RATIO.get(joint, 0.90)
  i_eff_a = max(0.0, float(current_ma) - XC330_NO_LOAD_CURRENT_MA) / 1000.0
  return TENDON_EFFICIENCY * ratio * XC330_KT_NM_PER_A * i_eff_a


def wrist_torque_limit_from_pwm(pwm_frac: float) -> float:
  """Compute max wrist torque (N·m) for the XC430 wrist servo at PWM cap fraction (0..1)."""
  ratio = JOINT_GEAR_RATIO['wrist']
  frac = float(np.clip(pwm_frac, 0.05, 1.0))
  return TENDON_EFFICIENCY * ratio * XC430_STALL_TORQUE_NM * frac


def current_ma_from_joint_torque(joint: str, torque_nm: float, goal_current_ma: float | None = None) -> float:
  """Invert joint actuator torque (N·m) back to motor current (mA) as read from ADDR_PRESENT_CURRENT."""
  ratio = JOINT_GEAR_RATIO.get(joint, 0.90)
  if joint == 'wrist':
    kt = XC430_KT_NM_PER_A
    i0 = XC430_NO_LOAD_CURRENT_MA
    cap = XC430_STALL_CURRENT_MA
  else:
    kt = XC330_KT_NM_PER_A
    i0 = XC330_NO_LOAD_CURRENT_MA
    cap = float(goal_current_ma) if goal_current_ma is not None else XC330_HW_MAX_CURRENT_MA

  if abs(torque_nm) < 1e-5:
    return 0.0
  i_mag = i0 + (abs(torque_nm) / (TENDON_EFFICIENCY * ratio * kt)) * 1000.0
  i_mag = min(i_mag, cap)
  return float(np.sign(torque_nm) * i_mag)


@dataclass
class JointDynamixelState:
  joint: str
  motor_id: int
  model: str              # 'XC330' | 'XC430'
  mode: str               # 'Mode 5 (CBP)' | 'Mode 4 (MTP)'
  goal_current_ma: float  # mA limit for XC330; equivalent stall mA for XC430
  present_current_ma: float
  torque_nm: float
  torque_limit_nm: float
  q_cmd_deg: float
  q_meas_deg: float
  err_deg: float
  saturated: bool
  contact: bool


class OrcaDynamixelController:
  """Mirrors orca_core's Dynamixel XC330/XC430 current-based position control in MuJoCo."""

  def __init__(
      self,
      cell,
      default_finger_current_ma: float = XC330_DEFAULT_MAX_CURRENT_MA,
      wrist_pwm_frac: float = 1.0,
      model: mujoco.MjModel | None = None,
  ) -> None:
    self.cell = cell
    self.model: mujoco.MjModel = model if model is not None else cell.model
    self.joints: list[str] = [j for j in ALL_JOINTS_ORDERED if j in cell.uhand]
    self.goal_current_ma: dict[str, float] = {}
    self.wrist_pwm_frac: float = float(np.clip(wrist_pwm_frac, 0.1, 1.0))

    # Map each joint to its actuator id, qpos addr, and dof addr
    self.act_id: dict[str, int] = {}
    self.qpos_adr: dict[str, int] = {}
    self.dof_adr: dict[str, int] = {}
    for j in self.joints:
      aid = int(cell.uhand[j])
      jid = int(self.model.actuator_trnid[aid, 0])
      self.act_id[j] = aid
      self.qpos_adr[j] = int(self.model.jnt_qposadr[jid])
      self.dof_adr[j] = int(self.model.jnt_dofadr[jid])
      # Ensure forcelimited is enabled so actuator_forcerange actively bounds torque
      self.model.actuator_forcelimited[aid] = 1
      # Light realistic reflected rotor inertia + tendon friction
      ratio = JOINT_GEAR_RATIO.get(j, 0.90)
      if j == 'wrist':
        self.model.dof_armature[self.dof_adr[j]] = max(
            float(self.model.dof_armature[self.dof_adr[j]]), 0.002 * ratio * ratio
        )
      else:
        self.model.dof_armature[self.dof_adr[j]] = max(
            float(self.model.dof_armature[self.dof_adr[j]]), 0.0005 * ratio * ratio
        )

    self.set_max_current(default_finger_current_ma)
    self.set_wrist_pwm_limit(self.wrist_pwm_frac)

  def set_max_current(self, current: float | dict[str, float]) -> None:
    """Matches orca_core.OrcaHand.set_max_current(): sets XC330 Goal Current (mA).

    Like real orca_core, the XC430 wrist has no Goal Current register and is left
    on its Mode 4 PWM limit.
    """
    if isinstance(current, (int, float)):
      val = float(np.clip(current, XC330_MIN_CURRENT_MA, XC330_HW_MAX_CURRENT_MA))
      for j in self.joints:
        if j == 'wrist':
          continue
        self.goal_current_ma[j] = val
        tau = joint_torque_limit_from_current_ma(j, val)
        self.model.actuator_forcerange[self.act_id[j]] = [-tau, tau]
    elif isinstance(current, dict):
      for j, v in current.items():
        if j == 'wrist' or j not in self.act_id:
          continue
        val = float(np.clip(v, XC330_MIN_CURRENT_MA, XC330_HW_MAX_CURRENT_MA))
        self.goal_current_ma[j] = val
        tau = joint_torque_limit_from_current_ma(j, val)
        self.model.actuator_forcerange[self.act_id[j]] = [-tau, tau]

  def set_group_currents(self, group_ma: dict[str, float]) -> None:
    """Set Goal Current (mA) by finger group ('thumb', 'index', 'middle', 'ring', 'pinky')."""
    per_joint: dict[str, float] = {}
    for grp, ma in group_ma.items():
      for j in FINGER_GROUPS.get(grp, ()):
        per_joint[j] = float(ma)
    self.set_max_current(per_joint)

  def set_wrist_pwm_limit(self, pwm_frac: float) -> None:
    """Set XC430 wrist PWM cap fraction (0.10 .. 1.00) in Operating Mode 4."""
    self.wrist_pwm_frac = float(np.clip(pwm_frac, 0.10, 1.00))
    if 'wrist' in self.act_id:
      tau = wrist_torque_limit_from_pwm(self.wrist_pwm_frac)
      self.model.actuator_forcerange[self.act_id['wrist']] = [-tau, tau]
      self.goal_current_ma['wrist'] = XC430_STALL_CURRENT_MA * self.wrist_pwm_frac

  def get_motor_current(self, data: mujoco.MjData) -> dict[str, float]:
    """Matches orca_core.OrcaHand.get_motor_current(): present current (mA) for all 17 servos."""
    out: dict[str, float] = {}
    for j in self.joints:
      aid = self.act_id[j]
      tau = float(data.actuator_force[aid])
      out[j] = current_ma_from_joint_torque(j, tau, self.goal_current_ma.get(j))
    return out

  def get_telemetry(self, data: mujoco.MjData) -> list[JointDynamixelState]:
    """Full per-motor telemetry for HUD & tactile-less contact detection."""
    rows: list[JointDynamixelState] = []
    for j in self.joints:
      aid = self.act_id[j]
      q_cmd = float(np.degrees(data.ctrl[aid]))
      q_meas = float(np.degrees(data.qpos[self.qpos_adr[j]]))
      err = q_cmd - q_meas
      tau = float(data.actuator_force[aid])
      tau_lim = float(self.model.actuator_forcerange[aid, 1])
      lim_ma = float(self.goal_current_ma.get(j, XC330_DEFAULT_MAX_CURRENT_MA))
      cur_ma = current_ma_from_joint_torque(j, tau, lim_ma)
      sat = (tau_lim > 1e-6) and (abs(tau) >= 0.92 * tau_lim)
      # Tactile-less contact detection applies only to Mode 5 XC330 fingers (exclude Mode 4 XC430 wrist)
      contact = (j != 'wrist') and (abs(err) >= 3.0) and (abs(cur_ma) >= 0.65 * lim_ma)
      rows.append(
          JointDynamixelState(
              joint=j,
              motor_id=JOINT_TO_MOTOR_ID.get(j, 0),
              model='XC430' if j == 'wrist' else 'XC330',
              mode='Mode 4 (MTP)' if j == 'wrist' else 'Mode 5 (CBP)',
              goal_current_ma=lim_ma,
              present_current_ma=cur_ma,
              torque_nm=tau,
              torque_limit_nm=tau_lim,
              q_cmd_deg=q_cmd,
              q_meas_deg=q_meas,
              err_deg=err,
              saturated=sat,
              contact=contact,
          )
      )
    return rows
