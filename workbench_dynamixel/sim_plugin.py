"""Separate Workbench Dynamixel SimPlugin: 16x XC330 (Mode 5 CBP) + 1x XC430 (Mode 4 MTP).

Reads the 4-station workbench from orca-workshop strictly read-only and replaces the
in-memory hand actuators with real Dynamixel XC330 current limits (mA) and XC430 PWM
limits, streaming live per-motor mA telemetry and tactile-less contact flags.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
import mujoco
import numpy as np
from mujoco.studio import messages, plugin

DXL_DIR = Path(__file__).resolve().parent
WORKSHOP = DXL_DIR.parent
if str(DXL_DIR) not in sys.path:
  sys.path.insert(0, str(DXL_DIR))

# Import local messages & dynamixel_model BEFORE adding orca-workshop to sys.path
from messages import DynamixelConfigEvent, DynamixelStatusSnapshot, ShowcaseCommandEvent, WaypointEditEvent
from dynamixel_model import (
    FINGER_GROUPS,
    OrcaDynamixelController,
    task_group_currents,
    XC330_DEFAULT_MAX_CURRENT_MA,
)

if str(WORKSHOP) not in sys.path:
  sys.path.append(str(WORKSHOP))

from simulation import bench
from simulation import bottle_workshop as bw
import config as cfg
from simulation import drill_workshop as dw
from simulation import look
from simulation import regrip
from simulation import rj45_controller as rctl
from simulation import rj45_workshop as rw
from simulation import show

ALL_JOBS = ['rj45', 'drill', 'cut', 'screw', 'bottle', 'thumbs_up']

TASK_META = {
    'cut': ('1. Cable Cut', 'waypoints_cut.json', 'cut_close'),
    'screw': ('2. Screwdriver', 'waypoints_screw.json', 'screw_close'),
    'bottle': ('3. Bottle Cap', 'waypoints_bottle.json', 'bottle_close'),
    'drill': ('4. DeWalt Drill', 'waypoints_drill.json', 'drill_close'),
    'rj45': ('5. RJ45 Switch', 'waypoints_rj45.json', 'rj45_close'),
    'thumbs_up': ('Thumbs Up', 'waypoints_thumbs_up.json', 'thumbs_up'),
}


class DynamixelWorkbenchSimPlugin(plugin.SimPlugin):
  def __init__(self) -> None:
    super().__init__()
    self.c: dw.Cell | None = None
    self.dxl: OrcaDynamixelController | None = None
    self.gen = None
    self.queue: list[str] = []
    self.booth_loop = False
    self.active_job = ''
    self.headline = 'Ready — Workbench Dynamixel (16x XC330 + 1x XC430)'
    self.subphase = ''
    self.cam_mode = 'drill_close'
    self.ticks = 0
    self.hand: dict[str, float] = {}
    self.drill_seq: list[dict] = []
    self.thumbs_up_seq: list[dict] = []
    self.seat_push_seq: list[dict] = []
    self.task_seqs: dict[str, list[dict]] = {}
    self.edited_tasks: set[str] = set()
    self.tuner_target: str = 'rj45'
    self.tuner_active: bool = False
    self.tuner_wp_idx: int = 16
    self.tuner_msg: str = ''

    # Per-finger-group current limits (mA) — initialized to Drill Grip preset (550 / 350 mA)
    self.group_ma: dict[str, float] = {
        'thumb': 550.0,
        'index': 350.0,
        'middle': 550.0,
        'ring': 550.0,
        'pinky': 550.0,
    }
    self.wrist_pwm_pct: float = 100.0

  def _load_drill_waypoints(self) -> None:
    saved = WORKSHOP / 'trajectories' / 'combined' / 'waypoints_drill.json'
    if saved.exists():
      self.drill_seq = json.loads(saved.read_text(encoding='utf-8'))
    else:
      dwp = json.loads((WORKSHOP / 'trajectories' / 'plans' / 'drill_task.json').read_text(encoding='utf-8'))
      self.drill_seq = [
          {'name': 'Home', 'q_arm': self.c.home.tolist(), 'hand': dwp['hand_open'], 'duration': 0.5},
          {'name': 'Approach', 'q_arm': dwp['approach'][-1], 'hand': dwp['hand_open'], 'duration': 1.0},
          {'name': 'Grasp', 'q_arm': dwp['approach'][-1], 'hand': dwp['hand_hold'], 'duration': 0.7},
          {'name': 'Lift', 'q_arm': dwp['lift'][-1], 'hand': dwp['hand_hold'], 'duration': 0.9},
          {'name': 'Trigger', 'q_arm': dwp['lift'][-1], 'hand': dwp['hand_press'], 'duration': 0.6},
          {'name': 'Return', 'q_arm': self.c.home.tolist(), 'hand': dwp['hand_open'], 'duration': 1.0},
      ]

  def _apply_dxl_limits(self) -> None:
    if self.dxl is None:
      return
    self.dxl.set_group_currents(self.group_ma)
    self.dxl.set_wrist_pwm_limit(self.wrist_pwm_pct / 100.0)

  @messages.handler
  def on_load(self, event: messages.LoadModelEvent) -> bool:
    if event.path:
      return False
    self.c = rw.Cell()
    look.studio(self.c.spec, [0.47, 0.04, bench.T + 0.1], 1.6)
    self.handle.set_model(self.c.spec)
    return True

  @messages.handler
  def on_hot_reload(self, event: messages.HotReloadEvent) -> None:
    self.handle.reload()

  @messages.handler
  def on_post_model(self, event: messages.PostModelEvent) -> None:
    assert self.c is not None and self.handle.model is not None
    # Bind Dynamixel XC330/XC430 limits directly onto the live Studio MjModel!
    self.dxl = OrcaDynamixelController(
        self.c,
        default_finger_current_ma=XC330_DEFAULT_MAX_CURRENT_MA,
        wrist_pwm_frac=self.wrist_pwm_pct / 100.0,
        model=self.handle.model,
    )
    self._apply_dxl_limits()
    self._load_drill_waypoints()
    self._load_thumbs_up_waypoints()
    self._load_all_task_waypoints()
    # Open ready on 5. RJ45 Switch Waypoint Editor (holding [17] Side Pinch) for immediate tuning!
    self._reset_all(start_jobs=None)
    self.tuner_target = 'rj45'
    rj_seq = self.task_seqs.get('rj45', [])
    self.tuner_wp_idx = min(16, max(0, len(rj_seq) - 1))
    self.tuner_active = True
    self.cam_mode = 'rj45_close'
    self._set_task_preset('rj45')
    if rj_seq and self.handle.data is not None:
      wp = rj_seq[self.tuner_wp_idx]
      self.c.pose(self.handle.data, np.asarray(wp['q_arm'], float), wp['hand'])
      self.c.command(self.handle.data, np.asarray(wp['q_arm'], float), wp['hand'])
      mujoco.mj_forward(self.handle.model, self.handle.data)
    self.headline = 'Editing 5. RJ45 Switch Waypoints (Live Sliders)'
    self.tuner_msg = f'Holding [{self.tuner_wp_idx + 1}/{len(rj_seq)}] {rj_seq[self.tuner_wp_idx]["name"]}' if rj_seq else ''
    self._send_status(self.handle.model, self.handle.data)

  def _load_all_task_waypoints(self) -> None:
    self.task_seqs = {
        'drill': self.drill_seq,
        'thumbs_up': self.thumbs_up_seq,
    }
    for key, (_lbl, fname, _cam) in TASK_META.items():
      if key in self.task_seqs and self.task_seqs[key]:
        continue
      p = WORKSHOP / 'trajectories' / cfg.waypoint_folder(key) / fname
      if p.exists():
        try:
          loaded = json.loads(p.read_text(encoding='utf-8'))
          if isinstance(loaded, list) and len(loaded) >= 2:
            self.task_seqs[key] = loaded
            continue
        except Exception:
          pass
      self.task_seqs[key] = []

  def _active_tuner_seq(self) -> list[dict]:
    return self.task_seqs.get(self.tuner_target, [])

  def _load_thumbs_up_waypoints(self) -> None:
    saved = WORKSHOP / 'trajectories' / 'combined' / 'waypoints_thumbs_up.json'
    if saved.exists():
      try:
        loaded = json.loads(saved.read_text(encoding='utf-8'))
        if isinstance(loaded, list) and len(loaded) >= 2:
          self.thumbs_up_seq = loaded
          return
      except Exception:
        pass
    assert self.c is not None and self.handle.model is not None
    m = self.handle.model
    d_ik = mujoco.MjData(m)
    y_m = np.array([-0.75, 0.50, 0.35]); y_m /= np.linalg.norm(y_m)
    x_m = np.array([0.25, -0.16, -0.95]); x_m = x_m - np.dot(x_m, y_m) * y_m; x_m /= np.linalg.norm(x_m)
    z_m = np.cross(x_m, y_m)
    q_tu = np.zeros(4); mujoco.mju_mat2Quat(q_tu, np.column_stack([x_m, y_m, z_m]).ravel())
    p_tu = np.array([0.24, -0.02, bench.T + 0.27])
    q_arm_tu = self.c.ik(d_ik, p_tu, q_tu, self.c.home)
    if q_arm_tu is None:
      q_arm_tu = self.c.home.copy()
    q_lift = self.c.home.copy()
    q_lift[1] = -1.65
    q_lift[2] = +1.35
    h_open = {j: 0.0 for j in self.c.joints}
    h_tu = dict(h_open)
    h_tu.update({
        'thumb_cmc': +0.10, 'thumb_abd': +0.90, 'thumb_mcp': -0.25, 'thumb_dip': -0.15,
        'index_mcp': 1.65, 'index_pip': 1.75,
        'middle_mcp': 1.65, 'middle_pip': 1.75,
        'ring_mcp': 1.65, 'ring_pip': 1.75,
        'pinky_mcp': 1.65, 'pinky_pip': 1.75,
    })
    self.thumbs_up_seq = [
        {'name': 'Home', 'q_arm': self.c.home.tolist(), 'hand': dict(h_open), 'duration': 0.50},
        {'name': 'Lift', 'q_arm': q_lift.tolist(), 'hand': dict(h_open), 'duration': 0.70},
        {'name': 'Approach', 'q_arm': q_arm_tu.tolist(), 'hand': dict(h_open), 'duration': 0.80},
        {'name': 'Thumbs Up', 'q_arm': q_arm_tu.tolist(), 'hand': dict(h_tu), 'duration': 0.65},
        {'name': 'Hold', 'q_arm': q_arm_tu.tolist(), 'hand': dict(h_tu), 'duration': 1.60},
    ]
    saved.write_text(json.dumps(self.thumbs_up_seq, indent=2), encoding='utf-8')

  def _reset_workpiece(self, m: mujoco.MjModel, d: mujoco.MjData, job: str) -> None:
    if job in ('cut', 'all'):
      for n in ('wire_flex', 'wire_a', 'wire_b'):
        q = m.joint(n).qposadr[0]
        d.joint(n).qpos[0] = m.qpos0[q]
        d.joint(n).qvel[0] = 0.0
      for n in ('wire_a', 'wire_b'):
        d.eq_active[m.equality(n).id] = 1
      d.userdata[0] = 0.0
    if job in ('screw', 'all'):
      for n in ('sw_screw', 'bolt_z', 'ratchet'):
        q = m.joint(n).qposadr[0]
        d.joint(n).qpos[0] = m.qpos0[q]
        d.joint(n).qvel[0] = 0.0
      d.userdata[1] = 0.0
    if job in ('bottle', 'all'):
      bw.reset_workpiece(m, d)
    if job in ('drill', 'all'):
      dw.reset_workpiece(m, d)
    if job in ('rj45', 'all'):
      rw.reset_workpiece(m, d)
    mujoco.mj_forward(m, d)

  def _reset_all(self, start_jobs: list[str] | None = None) -> None:
    m, d = self.handle.model, self.handle.data
    if m is None or d is None or self.c is None:
      return
    mujoco.mj_resetData(m, d)
    d.userdata[:] = 0.0
    for n in ('wire_a', 'wire_b'):
      d.eq_active[m.equality(n).id] = 1
    bw.reset_workpiece(m, d)
    dw.reset_workpiece(m, d)
    rw.reset_workpiece(m, d)
    if start_jobs and start_jobs[0] in ('bottle', 'rj45') and self.task_seqs.get(start_jobs[0]):
      self.hand = dict(self.task_seqs[start_jobs[0]][0]['hand'])
    else:
      self.hand = dict(show.TASKS['cut']['hand']['pregrasp'])
    self.c.pose(d, self.c.home, self.hand)
    self.c.command(d, self.c.home, self.hand)
    mujoco.mj_forward(m, d)

    self.gen = None
    self.active_job = ''
    first = start_jobs[0] if start_jobs else ''
    self.cam_mode = 'rj45_close' if first == 'rj45' else ('drill_close' if first == 'drill' else ('bottle_close' if first == 'bottle' else 'wide'))
    self.queue = list(start_jobs) if start_jobs else []
    self.headline = 'Running Workbench Dynamixel...' if self.queue else 'Ready — Workbench Dynamixel'
    self.subphase = ''
    self._send_status(m, d)

  def _run_drill(self, m: mujoco.MjModel, d: mujoco.MjData):
    self.active_job = 'drill'
    self.cam_mode = 'drill_close'
    self.headline = 'Station 4: DeWalt DCD791 Drill (XC330 Current-Based)'
    self._reset_workpiece(m, d, 'drill')
    q_cur = np.asarray(d.qpos[self.c.qarm], float).copy()
    h_cur = {j: float(d.qpos[self.c.qhand[j]]) for j in self.c.joints}
    for idx, wp in enumerate(self.drill_seq):
      self.subphase = f'[{idx + 1}/{len(self.drill_seq)}] {wp["name"]}'
      q_tgt = np.asarray(wp['q_arm'], float)
      h_tgt = wp['hand']
      steps = max(1, round(max(0.05, float(wp['duration'])) / m.opt.timestep))
      for k in range(1, steps + 1):
        s = bench.cell.smooth(k / steps)
        q = q_cur + s * (q_tgt - q_cur)
        h = {j: h_cur.get(j, 0.0) + s * (h_tgt.get(j, 0.0) - h_cur.get(j, 0.0)) for j in self.c.joints}
        self.c.command(d, q, h)
        yield
      q_cur = q_tgt.copy()
      h_cur = dict(h_tgt)

  def _blend_home_hand(self, m: mujoco.MjModel, d: mujoco.MjData, goal_hand: dict, seconds: float = 0.45):
    start_h = {j: float(d.qpos[self.c.qhand[j]]) for j in goal_hand}
    steps = max(1, round(seconds / m.opt.timestep))
    for i in range(1, steps + 1):
      s = bench.cell.smooth(i / steps)
      h = {j: start_h[j] + s * (goal_hand[j] - start_h[j]) for j in goal_hand}
      self.c.command(d, self.c.home, h)
      yield

  def _run_cut(self, m: mujoco.MjModel, d: mujoco.MjData):
    self.active_job = 'cut'
    self.cam_mode = 'wide'
    self.headline = 'Station 1: Cable Cutting (XC330 Current-Based)'
    self._reset_workpiece(m, d, 'cut')
    plan = show.TASKS['cut']
    yield from self._blend_home_hand(m, d, plan['hand']['pregrasp'], 0.45)
    for phase, _count, cmds in self.c.task_commands(plan, m, d):
      self.subphase = f'Cut: {phase}'
      if phase in ('lower', 'there', 'squeeze', 'cut', 'loosen', 'raise'):
        self.cam_mode = 'cut_close'
      elif phase in ('approach', 'pause', 'close', 'settle_grip', 'lift', 'carry', 'return_carry', 'place', 'open'):
        self.cam_mode = 'carry_cut'
      else:
        self.cam_mode = 'wide'
      for q_arm, hand in cmds:
        self.c.command(d, q_arm, hand)
        yield
      if phase == 'raise':
        self.subphase = 'Cable severed!'
        hold_q = d.ctrl[self.c.uarm].copy()
        hold_h = {j: float(d.ctrl[self.c.uhand[j]]) for j in self.c.joints}
        for _ in range(round(0.8 / m.opt.timestep)):
          self.c.command(d, hold_q, hold_h)
          yield

  def _run_screw(self, m: mujoco.MjModel, d: mujoco.MjData):
    self.active_job = 'screw'
    self.cam_mode = 'wide'
    self.headline = 'Station 2: 6-Stroke Screwdriver (XC330 Current-Based)'
    self._reset_workpiece(m, d, 'screw')
    poses = json.loads((WORKSHOP / 'trajectories' / 'plans' / 'regrip_poses.json').read_text(encoding='utf-8'))
    actuators = [self.c.uhand[name] for name in poses['joints']]
    positions = [self.c.qhand[name] for name in poses['joints']]
    full_plan = show.TASKS['screw']
    turning_idx = next(i for i, row in enumerate(full_plan['phases']) if row[0] == 'finger_turn_1')
    raise_idx = next(i for i, row in enumerate(full_plan['phases']) if row[0] == 'raise')
    pickup_plan = dict(full_plan, phases=full_plan['phases'][:turning_idx])
    return_plan = dict(full_plan, phases=full_plan['phases'][raise_idx:], finger_drive=True)

    obj0 = d.body('object').xpos.copy()
    yield from self._blend_home_hand(m, d, full_plan['hand']['pregrasp'], 0.45)
    for phase, _count, cmds in self.c.task_commands(pickup_plan, m, d):
      self.subphase = f'Screw pickup: {phase}'
      self.cam_mode = 'carry_screw' if phase not in ('settle', 'reach') else 'wide'
      for q_arm, hand in cmds:
        self.c.command(d, q_arm, hand)
        yield

    d.qacc_warmstart[:] = 0
    d.qfrc_applied[:] = 0
    self.cam_mode = 'screw_close'
    idx_mask = np.array([j.startswith('index_') for j in poses['joints']])

    def move_hand(target, seconds, label, stroke_idx):
      self.subphase = f'Stroke {stroke_idx}/6 — {label}'
      start = d.ctrl[actuators].copy()
      target = np.asarray(target, dtype=float)
      steps = round(seconds / m.opt.timestep)
      for k in range(1, steps + 1):
        d.ctrl[actuators] = start + bench.cell.smooth(k / steps) * (target - start)
        yield

    for i, st in enumerate(poses['strokes'], 1):
      yield from move_hand(st['turn'], 0.42, 'Turn CW', i)
      yield from move_hand(st['turn'], 0.10, 'Settle', i)
      yield from move_hand(d.qpos[positions].copy(), 0.06, 'Ease', i)
      yield from move_hand(st['release'], 0.11, 'Release', i)
      reset = np.asarray(st['reposition'])
      idx_only = np.where(idx_mask, reset, st['release'])
      lead = float(st['index_seconds']) * 0.80
      yield from move_hand(idx_only, lead, 'Index lead', i)
      yield from move_hand(reset, 0.16 - lead, 'Reposition', i)
      yield from move_hand(st['grip'], 0.18, 'Regrip', i)

    sq_goal = full_plan['hand']['squeeze']
    sq_start = {j: float(d.ctrl[self.c.uhand[j]]) for j in sq_goal}
    for k in range(1, 201):
      s = bench.cell.smooth(k / 200)
      for j in sq_goal:
        d.ctrl[self.c.uhand[j]] = sq_start[j] + s * (sq_goal[j] - sq_start[j])
      yield

    d_ik = mujoco.MjData(m)
    shift_xy = np.zeros(2)
    q_last = d.ctrl[self.c.uarm].copy()
    for phase, _count, cmds in self.c.task_commands(return_plan, m, d):
      self.subphase = f'Screw return: {phase}'
      self.cam_mode = 'carry_screw' if phase in ('raise', 'return_carry', 'place', 'open') else 'wide'
      if phase == 'place':
        shift_xy = np.clip(obj0[:2] - d.body('object').xpos[:2], -0.035, 0.035)
        d_ik.qpos[self.c.qarm] = q_last
        mujoco.mj_kinematics(m, d_ik)
        pm0, qm0 = self.c.mount_pose(d_ik)
        q_cen = self.c.ik(d_ik, pm0 + np.array([shift_xy[0], shift_xy[1], 0.0]), qm0, q_last)
        if q_cen is not None:
          q_start = q_last.copy()
          for k in range(1, 351):
            q_mid = q_start + bench.cell.smooth(k / 350) * (q_cen - q_start)
            self.c.command(d, q_mid, sq_goal)
            yield
          q_last = q_cen
      for q_arm, hand in cmds:
        if phase in ('place', 'loosen', 'open', 'clear') and np.linalg.norm(shift_xy) > 1e-4:
          d_ik.qpos[self.c.qarm] = q_arm
          mujoco.mj_kinematics(m, d_ik)
          p_m, q_m = self.c.mount_pose(d_ik)
          q_sol = self.c.ik(d_ik, p_m + np.array([shift_xy[0], shift_xy[1], 0.0]), q_m, q_last)
          if q_sol is not None:
            q_arm = q_sol
        q_last = q_arm
        self.c.command(d, q_arm, hand)
        yield

  def _run_bottle(self, m: mujoco.MjModel, d: mujoco.MjData):
    self.active_job = 'bottle'
    self.cam_mode = 'bottle_close'
    self.headline = 'Station 3: 3D-Printed Bottle Cap (XC330 Current-Based)'
    self._reset_workpiece(m, d, 'bottle')
    ids = [*self.c.uarm, *self.c.uhand.values()]
    start = d.ctrl[ids].copy()
    state = 'Thread engaged'
    for point in self.task_seqs['bottle']:
      if point.get('cap_event'):
        state = bw.cap_transition(m, d, point['cap_event']) or state
      self.subphase = f"Bottle: {point['name']} · {state}"
      target = np.array([*point['q_arm'], *(point['hand'][j] for j in self.c.uhand)])
      steps = max(1, round(point['duration'] / m.opt.timestep))
      for k in range(1, steps + 1):
        d.ctrl[ids] = start + bench.cell.smooth(k / steps) * (target - start)
        yield
      start = target

  def _run_rj45(self, m: mujoco.MjModel, d: mujoco.MjData):
    self.active_job = 'rj45'
    self.cam_mode = 'rj45_close'
    self.headline = 'Station 5: RJ45 Switch (XC330 Current-Based)'
    self._reset_workpiece(m, d, 'rj45')
    seq = self.task_seqs.get('rj45', [])
    if seq:
      q_cur = np.asarray(d.qpos[self.c.qarm], float).copy()
      h_cur = {j: float(d.qpos[self.c.qhand[j]]) for j in self.c.joints}
      for idx, wp in enumerate(seq):
        self.subphase = f'[{idx + 1}/{len(seq)}] {wp["name"]}'
        self.cam_mode = 'wide' if 'Home' in wp['name'] else 'rj45_close'
        q_tgt = np.asarray(wp['q_arm'], float)
        h_tgt = {j: float(wp['hand'].get(j, 0.0)) for j in self.c.joints}
        n = max(1, round(max(0.05, float(wp['duration'])) / m.opt.timestep))
        for k in range(1, n + 1):
          s = bench.cell.smooth(k / n)
          self.c.command(d, q_cur + s * (q_tgt - q_cur), {j: h_cur[j] + s * (h_tgt[j] - h_cur[j]) for j in self.c.joints})
          yield
        q_cur, h_cur = q_tgt.copy(), dict(h_tgt)
      return
    for _ in range(round(0.45 / m.opt.timestep)):
      self.c.command(d, self.c.home, {j: 0.0 for j in self.c.joints})
      yield
    for lbl, qa, hd in rctl.job_commands(self.c, m, d):
      self.subphase = lbl
      self.cam_mode = 'wide' if 'Home' in lbl else 'rj45_close'
      self.c.command(d, qa, hd)
      yield

  def _run_thumbs_up(self, m: mujoco.MjModel, d: mujoco.MjData):
    self.active_job = 'thumbs_up'
    self.cam_mode = 'thumbs_up'
    self.headline = 'Thumbs Up! (Editable Waypoints)'
    q_cur = np.asarray(d.qpos[self.c.qarm], float).copy()
    h_cur = {j: float(d.qpos[self.c.qhand[j]]) for j in self.c.joints}
    for idx, wp in enumerate(self.thumbs_up_seq):
      self.subphase = f'Waypoint {idx + 1}/{len(self.thumbs_up_seq)}: {wp["name"]}'
      q_tgt = np.asarray(wp['q_arm'], float)
      h_tgt = {j: float(wp['hand'].get(j, 0.0)) for j in self.c.joints}
      n = max(1, round(max(0.05, float(wp['duration'])) / m.opt.timestep))
      for k in range(1, n + 1):
        s = bench.cell.smooth(k / n)
        self.c.command(d, q_cur + s * (q_tgt - q_cur), {j: h_cur[j] + s * (h_tgt[j] - h_cur[j]) for j in self.c.joints})
        yield
      q_cur, h_cur = q_tgt.copy(), dict(h_tgt)

  def _run_seat_push(self, m: mujoco.MjModel, d: mujoco.MjData):
    self.active_job = 'seat_push'
    self.cam_mode = 'rj45_close'
    self.headline = 'Testing RJ45 Seat Push Waypoints (350 mA)'
    self._reset_workpiece(m, d, 'rj45')
    if not self.seat_push_seq:
      return
    wp0 = self.seat_push_seq[0]
    self.c.pose(d, np.asarray(wp0['q_arm'], float), wp0['hand'])
    self.c.command(d, np.asarray(wp0['q_arm'], float), wp0['hand'])
    mujoco.mj_forward(m, d)
    q_cur = np.asarray(wp0['q_arm'], float).copy()
    h_cur = {j: float(wp0['hand'].get(j, 0.0)) for j in self.c.joints}
    for idx, wp in enumerate(self.seat_push_seq):
      self.subphase = f'Seat Push [{idx + 1}/{len(self.seat_push_seq)}]: {wp["name"]}'
      q_tgt = np.asarray(wp['q_arm'], float)
      h_tgt = {j: float(wp['hand'].get(j, 0.0)) for j in self.c.joints}
      n = max(1, round(max(0.05, float(wp['duration'])) / m.opt.timestep))
      for k in range(1, n + 1):
        s = bench.cell.smooth(k / n)
        self.c.command(d, q_cur + s * (q_tgt - q_cur), {j: h_cur[j] + s * (h_tgt[j] - h_cur[j]) for j in self.c.joints})
        yield
      q_cur, h_cur = q_tgt.copy(), dict(h_tgt)

  def _set_task_preset(self, task: str) -> None:
    self.group_ma = task_group_currents(task)
    self._apply_dxl_limits()

  def _start_next_job(self, m: mujoco.MjModel, d: mujoco.MjData) -> None:
    if not self.queue:
      if self.booth_loop:
        self.queue = list(ALL_JOBS)
      else:
        self.active_job = ''
        self.headline = 'Done — Workbench Dynamixel'
        self.subphase = 'Adjust XC330 mA limits & replay any station!'
        return
    job = self.queue.pop(0)
    self._set_task_preset(job)
    if job == 'drill':
      self.gen = self._run_drill(m, d)
    elif job == 'cut':
      self.gen = self._run_cut(m, d)
    elif job == 'screw':
      self.gen = self._run_screw(m, d)
    elif job == 'bottle':
      self.gen = self._run_bottle(m, d)
    elif job == 'rj45':
      self.gen = self._run_rj45(m, d)
    elif job == 'seat_push':
      self.gen = self._run_seat_push(m, d)
    elif job == 'thumbs_up':
      self.gen = self._run_thumbs_up(m, d)

  def _send_status(self, m: mujoco.MjModel, d: mujoco.MjData) -> None:
    if self.c is None:
      return
    bid = m.body('dewalt_drill').id
    drill_lift_mm = max(0.0, (float(d.xpos[bid][2]) - dw.DRILL_Z) * 1000.0)
    drill_trig_mm = float(d.joint('dewalt_trigger_slide').qpos[0]) * 1000.0
    cap_deg = float(np.degrees(d.joint('cap_hinge').qpos[0]))
    cap_detached = not bool(d.eq_active[m.equality('cap_thread_weld').id])
    wire_cut = not bool(d.eq_active[m.equality('wire_a').id])
    a_f, b_f = bench.blade_force(m, d)
    blade_f = max(float(d.userdata[0]), min(a_f, b_f))
    bolt_deg = regrip.bolt_angle(d)
    rm = rw.rj45_metrics(m, d)

    motors_compact = []
    total_ma = 0.0
    peak_finger_ma = 0.0
    contact_count = 0
    saturated_count = 0
    if self.dxl is not None:
      tel = self.dxl.get_telemetry(d)
      for t in tel:
        total_ma += abs(t.present_current_ma)
        if t.model == 'XC330':
          peak_finger_ma = max(peak_finger_ma, abs(t.present_current_ma))
          if t.contact:
            contact_count += 1
          if t.saturated:
            saturated_count += 1
        motors_compact.append({
            'id': t.motor_id,
            'j': t.joint,
            'm': t.model,
            'lim': round(t.goal_current_ma, 0),
            'cur': round(t.present_current_ma, 1),
            'err': round(t.err_deg, 1),
            'sat': t.saturated,
            'con': t.contact,
        })

    wps_dirty = getattr(self, '_wps_dirty', True)
    wps_tick = getattr(self, '_wps_sync_cnt', 0)
    send_wps = wps_dirty or (wps_tick % 60 == 0)
    self._wps_dirty = False
    self._wps_sync_cnt = wps_tick + 1

    self.handle.send_to_viewer(
        DynamixelStatusSnapshot(
            headline=self.headline,
            subphase=self.subphase,
            active_job=self.active_job,
            cam_mode=self.cam_mode,
            booth_loop=self.booth_loop,
            drill_lift_mm=drill_lift_mm,
            drill_trig_mm=drill_trig_mm,
            drill_trig_pressed=drill_trig_mm >= 4.0,
            bottle_cap_deg=cap_deg,
            bottle_cap_detached=cap_detached,
            wire_cut=wire_cut,
            blade_force_n=blade_f,
            bolt_deg=bolt_deg,
            rj45_pull_mm=float(rm['pull_mm']),
            rj45_latch_deg=float(rm['latch_deg']),
            rj45_seated=bool(rm['seated_c0']),
            thumb_limit_ma=self.group_ma['thumb'],
            index_limit_ma=self.group_ma['index'],
            middle_limit_ma=self.group_ma['middle'],
            ring_limit_ma=self.group_ma['ring'],
            pinky_limit_ma=self.group_ma['pinky'],
            wrist_pwm_pct=self.wrist_pwm_pct,
            total_current_ma=total_ma,
            peak_finger_ma=peak_finger_ma,
            contact_count=contact_count,
            saturated_count=saturated_count,
            motors_json=json.dumps(motors_compact),
            tuner_target=self.tuner_target,
            tuner_active=self.tuner_active,
            tuner_wp_idx=self.tuner_wp_idx,
            tuner_msg=self.tuner_msg,
            tuner_wps_json=json.dumps(self._active_tuner_seq()) if send_wps else '',
        )
    )

  @messages.handler
  def on_post_step(self, event: messages.PostStepEvent) -> None:
    m, d = event.model, event.data
    if m is None or d is None or self.c is None:
      return
    bench.update(m, d)

  @messages.handler
  def on_pre_step(self, event: messages.PreStepEvent) -> None:
    m, d = event.model, event.data
    if m is None or d is None or self.c is None:
      return
    seq = self._active_tuner_seq()
    if self.tuner_active and seq:
      glide = getattr(self, '_tuner_glide', None)
      if glide is not None:
        q0, h0, q1, h1, k, n = glide
        k += 1
        s = bench.cell.smooth(min(1.0, k / max(1, n)))
        q_cmd = q0 + s * (q1 - q0)
        h_cmd = {j: h0[j] + s * (h1[j] - h0[j]) for j in self.c.joints}
        self.c.command(d, q_cmd, h_cmd)
        if k >= n:
          self._tuner_glide = None
        else:
          self._tuner_glide = (q0, h0, q1, h1, k, n)
      else:
        idx = max(0, min(self.tuner_wp_idx, len(seq) - 1))
        wp = seq[idx]
        self.c.command(d, np.asarray(wp['q_arm'], float), wp['hand'])
    else:
      if self.gen is None:
        if self.queue or self.booth_loop:
          self._start_next_job(m, d)
      if self.gen is not None:
        try:
          next(self.gen)
        except StopIteration:
          self.gen = None
    self.ticks += 1
    if self.ticks % 35 == 0:
      self._send_status(m, d)

  @messages.handler
  def on_waypoint_edit(self, ev: WaypointEditEvent) -> None:
    if self.c is None or self.handle.model is None or self.handle.data is None:
      return
    m, d = self.handle.model, self.handle.data
    if ev.action == 'set_target' and ev.target in TASK_META:
      self._wps_dirty = True
      self.tuner_target = ev.target
      seq = self._active_tuner_seq()
      lbl, _fname, cam_t = TASK_META[ev.target]
      self.tuner_wp_idx = min(16 if ev.target == 'rj45' else 0, max(0, len(seq) - 1))
      self.tuner_active = True
      self.gen = None
      self.queue = []
      self.booth_loop = False
      self.cam_mode = cam_t
      self._set_task_preset(ev.target)
      if ev.target in ('cut', 'screw', 'bottle', 'drill', 'rj45'):
        self._reset_workpiece(m, d, ev.target)
      if seq:
        wp = seq[self.tuner_wp_idx]
        self._tuner_glide = None
        self.c.pose(d, np.asarray(wp['q_arm'], float), wp['hand'])
        self.c.command(d, np.asarray(wp['q_arm'], float), wp['hand'])
        mujoco.mj_forward(m, d)
      self.headline = f'Editing {lbl} Waypoints (Live Sliders)'
      self.tuner_msg = f'{lbl}: [{self.tuner_wp_idx + 1}/{len(seq)}] {seq[self.tuner_wp_idx]["name"]}' if seq else f'{lbl}: no waypoints'
      self._send_status(m, d)
      return

    seq = self._active_tuner_seq()
    lbl, fname, cam_t = TASK_META.get(self.tuner_target, ('5. RJ45 Switch', 'waypoints_rj45.json', 'rj45_close'))

    if ev.action == 'toggle':
      self.tuner_active = bool(ev.flag)
      if self.tuner_active:
        self.gen = None
        self.queue = []
        self.booth_loop = False
        self.cam_mode = cam_t
        self._set_task_preset(self.tuner_target)
        self.tuner_wp_idx = min(self.tuner_wp_idx, max(0, len(seq) - 1))
        self.headline = f'Editing {lbl} Waypoints (Live Sliders)'
        self.tuner_msg = f'Holding waypoint {self.tuner_wp_idx + 1}/{len(seq)}'
    elif ev.action == 'select_wp' and seq:
      self.tuner_wp_idx = max(0, min(int(ev.wp_idx), len(seq) - 1))
      self.tuner_active = True
      self.gen = None
      self.cam_mode = cam_t
      wp = seq[self.tuner_wp_idx]
      q0 = np.asarray(d.ctrl[self.c.uarm], float).copy()
      h0 = {j: float(d.ctrl[self.c.uhand[j]]) for j in self.c.joints}
      q1 = np.asarray(wp['q_arm'], float).copy()
      h1 = {j: float(wp['hand'].get(j, 0.0)) for j in self.c.joints}
      # Crisp smooth glide (~0.35-0.65s sim time) so clicking waypoints feels smooth without dragging
      dur_s = min(0.65, max(0.35, 0.75 * float(wp.get('duration', 0.6))))
      n_steps = max(1, round(dur_s / m.opt.timestep))
      self._tuner_glide = (q0, h0, q1, h1, 0, n_steps)
      self.tuner_msg = f'Gliding to [{self.tuner_wp_idx + 1}/{len(seq)}] {wp["name"]} ({dur_s:.1f}s)'
    elif ev.action == 'set_arm' and seq:
      self._tuner_glide = None
      self._wps_dirty = True
      wp = seq[self.tuner_wp_idx]
      if 0 <= ev.joint_idx < 6:
        wp['q_arm'][ev.joint_idx] = float(ev.value)
    elif ev.action == 'jog_tcp' and seq:
      self._tuner_glide = None
      self._wps_dirty = True
      wp = seq[self.tuner_wp_idx]
      q_seed = np.asarray(wp['q_arm'], float)
      d_ik = mujoco.MjData(m)
      self.c.pose(d_ik, q_seed, wp['hand'])
      mujoco.mj_kinematics(m, d_ik)
      p_cur, q_cur = self.c.mount_pose(d_ik)
      p_tgt = np.asarray(p_cur, float).copy()
      q_tgt = np.asarray(q_cur, float).copy()
      ax = ev.joint_name
      val = float(ev.value)
      if ax == 'x':
        p_tgt[0] += val
      elif ax == 'y':
        p_tgt[1] += val
      elif ax == 'z':
        p_tgt[2] += val
      elif ax in ('rx', 'ry', 'rz'):
        axis_vec = np.array([1.0, 0.0, 0.0] if ax == 'rx' else ([0.0, 1.0, 0.0] if ax == 'ry' else [0.0, 0.0, 1.0]))
        dq_rot = np.zeros(4)
        mujoco.mju_axisAngle2Quat(dq_rot, axis_vec, val)
        q_new = np.zeros(4)
        mujoco.mju_mulQuat(q_new, dq_rot, q_tgt)
        q_tgt = q_new
      q_sol = self.c.ik(d_ik, p_tgt, q_tgt, q_seed)
      if q_sol is not None:
        wp['q_arm'] = q_sol.tolist()
        self.tuner_active = True
        self.gen = None
        unit = f'{val * 1000.0:+.0f}mm' if ax in ('x', 'y', 'z') else f'{np.degrees(val):+.0f}deg'
        self.tuner_msg = f'TCP {ax.upper()} {unit} -> [{p_tgt[0]*1000:.0f}, {p_tgt[1]*1000:.0f}, {p_tgt[2]*1000:.0f}] mm'
      else:
        self.tuner_msg = f'IK unreachable for TCP {ax.upper()} step'
    elif ev.action == 'set_hand' and seq:
      self._tuner_glide = None
      self._wps_dirty = True
      wp = seq[self.tuner_wp_idx]
      if ev.joint_name in self.c.joints:
        wp['hand'][ev.joint_name] = float(ev.value)
    elif ev.action == 'set_dur' and seq:
      self._wps_dirty = True
      seq[self.tuner_wp_idx]['duration'] = max(0.05, float(ev.value))
    elif ev.action == 'add_wp' and seq:
      self._wps_dirty = True
      cur = seq[self.tuner_wp_idx]
      new_wp = {
          'name': f'Pose {len(seq) + 1}',
          'q_arm': list(cur['q_arm']),
          'hand': dict(cur['hand']),
          'duration': 0.40 if self.tuner_target == 'seat_push' else 0.70,
      }
      seq.insert(self.tuner_wp_idx + 1, new_wp)
      self.tuner_wp_idx += 1
      self.tuner_msg = f'Inserted {new_wp["name"]}'
    elif ev.action == 'del_wp' and len(seq) > 2:
      removed = seq.pop(self.tuner_wp_idx)
      self.tuner_wp_idx = max(0, min(self.tuner_wp_idx, len(seq) - 1))
      self.tuner_msg = f'Deleted {removed["name"]}'
    elif ev.action == 'save':
      out = WORKSHOP / 'trajectories' / cfg.waypoint_folder(self.tuner_target) / fname
      out.write_text(json.dumps(seq, indent=2), encoding='utf-8')
      self.edited_tasks.add(self.tuner_target)
      self.tuner_msg = f'Saved {len(seq)} waypoints to {fname}!'
    elif ev.action in ('play', 'play_full'):
      self.tuner_active = False
      self.booth_loop = False
      out = WORKSHOP / 'trajectories' / cfg.waypoint_folder(self.tuner_target) / fname
      out.write_text(json.dumps(seq, indent=2), encoding='utf-8')
      self._reset_all(start_jobs=[self.tuner_target])
      self.tuner_msg = f'Saved & playing {lbl}...'
    self._send_status(m, d)

  @messages.handler
  def on_command(self, event: ShowcaseCommandEvent) -> None:
    self.tuner_active = False
    if event.action == 'reset':
      self.booth_loop = False
      self._reset_all(start_jobs=None)
    elif event.action == 'all':
      self._reset_all(start_jobs=list(ALL_JOBS))
    elif event.action in ('cut', 'screw', 'bottle', 'drill', 'rj45', 'thumbs_up'):
      self.booth_loop = False
      self._reset_all(start_jobs=[event.action])
    elif event.action == 'set_loop':
      self.booth_loop = event.flag
      if self.booth_loop and self.gen is None and not self.queue:
        self._reset_all(start_jobs=list(ALL_JOBS))

  @messages.handler
  def on_dxl_config(self, event: DynamixelConfigEvent) -> None:
    if event.preset == 'orca_default_300':
      for g in FINGER_GROUPS:
        self.group_ma[g] = 300.0
      self.wrist_pwm_pct = 100.0
    elif event.preset == 'drill_550':
      self.group_ma = {'thumb': 550.0, 'index': 350.0, 'middle': 550.0, 'ring': 550.0, 'pinky': 550.0}
      self.wrist_pwm_pct = 100.0
    elif event.preset == 'gentle_150':
      for g in FINGER_GROUPS:
        self.group_ma[g] = 150.0
      self.wrist_pwm_pct = 75.0
    elif event.preset == 'heavy_800':
      for g in FINGER_GROUPS:
        self.group_ma[g] = 800.0
      self.wrist_pwm_pct = 100.0

    if event.global_ma >= 0.0:
      for g in FINGER_GROUPS:
        self.group_ma[g] = float(event.global_ma)
    if event.thumb_ma >= 0.0:
      self.group_ma['thumb'] = float(event.thumb_ma)
    if event.index_ma >= 0.0:
      self.group_ma['index'] = float(event.index_ma)
    if event.middle_ma >= 0.0:
      self.group_ma['middle'] = float(event.middle_ma)
    if event.ring_ma >= 0.0:
      self.group_ma['ring'] = float(event.ring_ma)
    if event.pinky_ma >= 0.0:
      self.group_ma['pinky'] = float(event.pinky_ma)
    if event.wrist_pwm_pct >= 0.0:
      self.wrist_pwm_pct = float(event.wrist_pwm_pct)

    self._apply_dxl_limits()
    if self.handle.model is not None and self.handle.data is not None:
      self._send_status(self.handle.model, self.handle.data)
