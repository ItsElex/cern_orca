"""Shared messages for the separate workbench_dynamixel MuJoCo Studio simulation."""
import dataclasses
from mujoco.studio import messages


@dataclasses.dataclass(frozen=True)
class ShowcaseCommandEvent(messages.Event):
  action: str  # 'cut' | 'screw' | 'bottle' | 'drill' | 'all' | 'reset' | 'set_loop'
  flag: bool = False


@dataclasses.dataclass(frozen=True)
class DynamixelConfigEvent(messages.Event):
  """Live Dynamixel XC330 Goal Current (mA) & XC430 Wrist PWM Limit controls."""
  preset: str = ''         # '' | 'orca_default_300' | 'drill_550' | 'heavy_800' | 'gentle_150'
  global_ma: float = -1.0  # >= 0 sets all 16 XC330 fingers to this mA
  thumb_ma: float = -1.0
  index_ma: float = -1.0
  middle_ma: float = -1.0
  ring_ma: float = -1.0
  pinky_ma: float = -1.0
  wrist_pwm_pct: float = -1.0  # 10..100 %


@dataclasses.dataclass(frozen=True)
class WaypointEditEvent(messages.Event):
  """Live joint-slider & waypoint editor for RJ45 Seat Push & Thumbs Up."""
  action: str  # 'toggle' | 'set_target' | 'select_wp' | 'set_arm' | 'set_hand' | 'set_dur' | 'add_wp' | 'del_wp' | 'save' | 'play' | 'play_full'
  target: str = ''  # 'seat_push' | 'thumbs_up'
  wp_idx: int = 0
  joint_idx: int = 0
  joint_name: str = ''
  value: float = 0.0
  flag: bool = False


@dataclasses.dataclass(frozen=True)
class DynamixelStatusSnapshot(messages.Snapshot):
  headline: str = 'Ready — Workbench Dynamixel (16x XC330 + 1x XC430)'
  subphase: str = ''
  active_job: str = ''
  cam_mode: str = 'wide'
  booth_loop: bool = False
  # Station telemetry
  drill_lift_mm: float = 0.0
  drill_trig_mm: float = 0.0
  drill_trig_pressed: bool = False
  bottle_cap_deg: float = 0.0
  bottle_cap_detached: bool = False
  wire_cut: bool = False
  blade_force_n: float = 0.0
  bolt_deg: float = 0.0
  rj45_pull_mm: float = 0.0
  rj45_latch_deg: float = 0.0
  rj45_seated: bool = True
  # Dynamixel XC330/XC430 live telemetry
  thumb_limit_ma: float = 550.0
  index_limit_ma: float = 350.0
  middle_limit_ma: float = 550.0
  ring_limit_ma: float = 550.0
  pinky_limit_ma: float = 550.0
  wrist_pwm_pct: float = 100.0
  total_current_ma: float = 0.0
  peak_finger_ma: float = 0.0
  contact_count: int = 0
  saturated_count: int = 0
  # JSON list of 17 dicts: {id, j, m, lim, cur, err, sat, con}
  motors_json: str = '[]'
  # Interactive waypoint editor state (RJ45 Seat Push & Thumbs Up)
  tuner_target: str = 'seat_push'
  tuner_active: bool = False
  tuner_wp_idx: int = 0
  tuner_msg: str = ''
  tuner_wps_json: str = '[]'
