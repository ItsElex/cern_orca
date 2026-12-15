"""Dear ImGui HUD & Live Dynamixel XC330/XC430 Telemetry Panel for workbench_dynamixel."""
from __future__ import annotations

import json
import sys
from pathlib import Path
import mujoco
import numpy as np
from mujoco.studio import messages, plugin
from mujoco.studio.app import plugins as app_plugins

DXL_DIR = Path(__file__).resolve().parent
WORKSHOP = DXL_DIR.parent
if str(DXL_DIR) not in sys.path:
  sys.path.insert(0, str(DXL_DIR))

from messages import DynamixelConfigEvent, DynamixelStatusSnapshot, ShowcaseCommandEvent, WaypointEditEvent

if str(WORKSHOP) not in sys.path:
  sys.path.append(str(WORKSHOP))

from simulation import bench
from simulation import bottle_workshop as bw
import config as cfg
from simulation import drill_workshop as dw
from simulation import rj45_workshop as rw
from simulation import show

imgui = app_plugins.imgui

BOTTLE_CLOSE_AT, BOTTLE_CLOSE_DIST, BOTTLE_CLOSE_AZ, BOTTLE_CLOSE_EL = bw.closeup()
DRILL_CLOSE_AT, DRILL_CLOSE_DIST, DRILL_CLOSE_AZ, DRILL_CLOSE_EL = dw.closeup()
RJ45_CLOSE_AT, _, _, _ = rw.closeup()
CAM_PRESETS = {
    'wide': ([0.34, 0.08, bench.T + 0.16], 1.15, 310.0, -24.0),
    'carry_cut': ([0.51, 0.07, bench.T + 0.17], 0.46, 255.0, -16.0),
    'cut_close': ([*cfg.WIRE_XY, bench.T + cfg.PLATE[2] + cfg.RISER + 0.065], 0.28, 244.0, -16.0),
    'carry_screw': ([0.30, 0.085, bench.T + 0.16], 0.50, 405.0, -18.0),
    'screw_close': show.driver_closeup(),
    'bottle_close': (list(BOTTLE_CLOSE_AT), BOTTLE_CLOSE_DIST, BOTTLE_CLOSE_AZ, BOTTLE_CLOSE_EL),
    'drill_close': (list(DRILL_CLOSE_AT), 0.56, DRILL_CLOSE_AZ, DRILL_CLOSE_EL),
    'rj45_close': ([RJ45_CLOSE_AT[0], RJ45_CLOSE_AT[1] - 0.02, RJ45_CLOSE_AT[2]], 0.34, 48.0, -14.0),
    'thumbs_up': ([0.16, 0.04, bench.T + 0.34], 0.44, 315.0, -8.0),
}


class DynamixelWorkbenchViewerPlugin(plugin.ViewerPlugin):
  def __init__(self) -> None:
    super().__init__()
    self.st = DynamixelStatusSnapshot()
    self.motors: list[dict] = []
    self.director_cam = True
    self.locked_preset: str | None = None
    self.cam_init = False

    # Local slider state synced from snapshot
    self.global_ma = 550.0
    self.thumb_ma = 550.0
    self.index_ma = 350.0
    self.middle_ma = 550.0
    self.ring_ma = 550.0
    self.pinky_ma = 550.0
    self.wrist_pwm = 100.0
    self._synced_once = False
    self.wps: list[dict] = []
    self.tcp_pos_step_mm: float = 5.0
    self.tcp_rot_step_deg: float = 5.0

  @messages.handler
  def on_status(self, snap: DynamixelStatusSnapshot) -> None:
    self.st = snap
    if not self._synced_once:
      self.thumb_ma = snap.thumb_limit_ma
      self.index_ma = snap.index_limit_ma
      self.middle_ma = snap.middle_limit_ma
      self.ring_ma = snap.ring_limit_ma
      self.pinky_ma = snap.pinky_limit_ma
      self.wrist_pwm = snap.wrist_pwm_pct
      self._synced_once = True
    try:
      self.motors = json.loads(snap.motors_json) if snap.motors_json else []
    except Exception:
      pass
    try:
      if snap.tuner_wps_json:
        self.wps = json.loads(snap.tuner_wps_json)
    except Exception:
      pass

  def _update_camera(self) -> None:
    target_key = self.locked_preset if self.locked_preset else (self.st.cam_mode if self.director_cam else None)
    if not target_key or target_key not in CAM_PRESETS:
      return
    at, dist, az, el = CAM_PRESETS[target_key]
    cam = self.viewer.camera
    if not self.cam_init:
      cam.type = mujoco.mjtCamera.mjCAMERA_FREE
      cam.lookat[:] = at
      cam.distance = dist
      cam.azimuth = az
      cam.elevation = el
      self.cam_init = True
    else:
      cam.lookat[:] += 0.065 * (np.array(at) - cam.lookat)
      cam.distance += 0.065 * (dist - cam.distance)
      cam.azimuth += 0.065 * ((az - cam.azimuth + 180.0) % 360.0 - 180.0)
      cam.elevation += 0.065 * (el - cam.elevation)

  def _draw_stations_hud(self) -> None:
    imgui.SetNextWindowSize(imgui.Vec2(410, 290), int(imgui.Cond.FirstUseEver))
    imgui.SetNextWindowPos(imgui.Vec2(20, 20), int(imgui.Cond.FirstUseEver))
    if not imgui.Begin('Workbench Dynamixel — Stations'):
      imgui.End()
      return

    imgui.TextColored(imgui.Vec4(0.45, 0.85, 1.0, 1.0), self.st.headline)
    if self.st.subphase:
      imgui.TextWrapped(self.st.subphase)
    imgui.Separator()

    if imgui.Button('4. DeWalt Drill', imgui.Vec2(125, 28)):
      self.viewer.send_to_sim(ShowcaseCommandEvent(action='drill'))
    imgui.SameLine()
    if imgui.Button('1. Cable Cut', imgui.Vec2(110, 28)):
      self.viewer.send_to_sim(ShowcaseCommandEvent(action='cut'))
    imgui.SameLine()
    if imgui.Button('2. Screw', imgui.Vec2(80, 28)):
      self.viewer.send_to_sim(ShowcaseCommandEvent(action='screw'))

    if imgui.Button('3. Bottle Cap', imgui.Vec2(125, 28)):
      self.viewer.send_to_sim(ShowcaseCommandEvent(action='bottle'))
    imgui.SameLine()
    if imgui.Button('5. RJ45 Switch', imgui.Vec2(125, 28)):
      self.viewer.send_to_sim(ShowcaseCommandEvent(action='rj45'))
    imgui.SameLine()
    if imgui.Button('Run All 5', imgui.Vec2(80, 28)):
      self.viewer.send_to_sim(ShowcaseCommandEvent(action='all'))

    if imgui.Button('Reset', imgui.Vec2(80, 26)):
      self.viewer.send_to_sim(ShowcaseCommandEvent(action='reset'))
    imgui.SameLine()
    if imgui.Button('Thumbs Up!', imgui.Vec2(110, 26)):
      self.viewer.send_to_sim(ShowcaseCommandEvent(action='thumbs_up'))

    imgui.Separator()
    imgui.Text(f'Drill lift: {self.st.drill_lift_mm:5.1f} mm | Trigger: {self.st.drill_trig_mm:4.1f} mm')
    imgui.Text(f'Total bus draw: {self.st.total_current_ma:5.0f} mA | Peak XC330: {self.st.peak_finger_ma:5.1f} mA')
    c_col = imgui.Vec4(0.3, 0.95, 0.45, 1.0) if self.st.contact_count > 0 else imgui.Vec4(0.7, 0.7, 0.7, 1.0)
    imgui.TextColored(
        c_col,
        f'Tactile-less Contact: {self.st.contact_count} joints | At Current Limit: {self.st.saturated_count}',
    )

    imgui.Separator()
    changed, val = imgui.Checkbox('Director Camera', self.director_cam)
    if changed:
      self.director_cam = val
    imgui.SameLine()
    if imgui.Button('Drill Cam'):
      self.locked_preset = 'drill_close'
    imgui.SameLine()
    if imgui.Button('Wide'):
      self.locked_preset = 'wide'
    imgui.SameLine()
    if imgui.Button('Auto'):
      self.locked_preset = None

    imgui.End()

  def _draw_dynamixel_panel(self) -> None:
    imgui.SetNextWindowSize(imgui.Vec2(470, 680), int(imgui.Cond.FirstUseEver))
    imgui.SetNextWindowPos(imgui.Vec2(445, 20), int(imgui.Cond.FirstUseEver))
    if not imgui.Begin('Dynamixel Controller (16x XC330 + 1x XC430)'):
      imgui.End()
      return

    imgui.TextColored(imgui.Vec4(1.0, 0.85, 0.35, 1.0), 'orca_core Mode 5 (XC330 CBP) & Mode 4 (XC430 Wrist)')
    imgui.Text('Presets (live Goal Current in mA):')
    if imgui.Button('Gentle 150mA'):
      self.global_ma = self.thumb_ma = self.index_ma = self.middle_ma = self.ring_ma = self.pinky_ma = 150.0
      self.wrist_pwm = 75.0
      self.viewer.send_to_sim(DynamixelConfigEvent(preset='gentle_150'))
    imgui.SameLine()
    if imgui.Button('orca_core 300mA'):
      self.global_ma = self.thumb_ma = self.index_ma = self.middle_ma = self.ring_ma = self.pinky_ma = 300.0
      self.wrist_pwm = 100.0
      self.viewer.send_to_sim(DynamixelConfigEvent(preset='orca_default_300'))
    imgui.SameLine()
    if imgui.Button('Drill 550mA'):
      self.global_ma = self.thumb_ma = self.middle_ma = self.ring_ma = self.pinky_ma = 550.0
      self.index_ma = 350.0
      self.wrist_pwm = 100.0
      self.viewer.send_to_sim(DynamixelConfigEvent(preset='drill_550'))
    imgui.SameLine()
    if imgui.Button('Max 800mA'):
      self.global_ma = self.thumb_ma = self.index_ma = self.middle_ma = self.ring_ma = self.pinky_ma = 800.0
      self.wrist_pwm = 100.0
      self.viewer.send_to_sim(DynamixelConfigEvent(preset='heavy_800'))

    imgui.Separator()
    ch, v = imgui.SliderFloat('All 16x XC330 (mA)##glob', self.global_ma, 50.0, 910.0, '%.0f mA')
    if ch:
      self.global_ma = self.thumb_ma = self.index_ma = self.middle_ma = self.ring_ma = self.pinky_ma = v
      self.viewer.send_to_sim(DynamixelConfigEvent(global_ma=v))

    ch, v = imgui.SliderFloat('Thumb XC330 (mA)##th', self.thumb_ma, 50.0, 910.0, '%.0f mA')
    if ch:
      self.thumb_ma = v
      self.viewer.send_to_sim(DynamixelConfigEvent(thumb_ma=v))

    ch, v = imgui.SliderFloat('Index XC330 (mA)##ix', self.index_ma, 50.0, 910.0, '%.0f mA')
    if ch:
      self.index_ma = v
      self.viewer.send_to_sim(DynamixelConfigEvent(index_ma=v))

    ch, v = imgui.SliderFloat('Middle XC330 (mA)##mi', self.middle_ma, 50.0, 910.0, '%.0f mA')
    if ch:
      self.middle_ma = v
      self.viewer.send_to_sim(DynamixelConfigEvent(middle_ma=v))

    ch, v = imgui.SliderFloat('Ring XC330 (mA)##ri', self.ring_ma, 50.0, 910.0, '%.0f mA')
    if ch:
      self.ring_ma = v
      self.viewer.send_to_sim(DynamixelConfigEvent(ring_ma=v))

    ch, v = imgui.SliderFloat('Pinky XC330 (mA)##pi', self.pinky_ma, 50.0, 910.0, '%.0f mA')
    if ch:
      self.pinky_ma = v
      self.viewer.send_to_sim(DynamixelConfigEvent(pinky_ma=v))

    ch, v = imgui.SliderFloat('Wrist XC430 PWM (%)##wr', self.wrist_pwm, 10.0, 100.0, '%.0f %%')
    if ch:
      self.wrist_pwm = v
      self.viewer.send_to_sim(DynamixelConfigEvent(wrist_pwm_pct=v))

    imgui.Separator()
    imgui.Text('Live Present Current (ADDR_PRESENT_CURRENT = 126):')
    tbl_flags = (
        int(imgui.TableFlags.Borders)
        | int(imgui.TableFlags.RowBg)
        | int(imgui.TableFlags.SizingFixedFit)
    )
    if imgui.BeginTable('dxl_tbl', 5, tbl_flags):
      col_fixed = int(imgui.TableColumnFlags.WidthFixed)
      col_stretch = int(imgui.TableColumnFlags.WidthStretch)
      imgui.TableSetupColumn('ID', col_fixed, 24.0)
      imgui.TableSetupColumn('Joint', col_fixed, 86.0)
      imgui.TableSetupColumn('Current (mA)', col_stretch, 1.0)
      imgui.TableSetupColumn('Err', col_fixed, 48.0)
      imgui.TableSetupColumn('State', col_fixed, 66.0)
      imgui.TableHeadersRow()

      for row in self.motors:
        imgui.TableNextRow(0, 22.0)
        imgui.TableSetColumnIndex(0)
        imgui.Text(f'{row["id"]:02d}')

        imgui.TableSetColumnIndex(1)
        imgui.Text(f'{row["j"]}')

        imgui.TableSetColumnIndex(2)
        lim = max(1.0, float(row['lim']))
        cur = float(row['cur'])
        frac = min(1.0, abs(cur) / lim)
        imgui.ProgressBar(frac, imgui.Vec2(-1.0, 20.0), f'{cur:+.0f}/{lim:.0f} mA')

        imgui.TableSetColumnIndex(3)
        imgui.Text(f'{row["err"]:+.1f}d')

        imgui.TableSetColumnIndex(4)
        if row['con']:
          imgui.TextColored(imgui.Vec4(0.3, 0.95, 0.45, 1.0), 'CONTACT')
        elif row['sat']:
          imgui.TextColored(imgui.Vec4(1.0, 0.55, 0.25, 1.0), 'AT LIMIT')
        else:
          imgui.TextColored(imgui.Vec4(0.6, 0.65, 0.7, 1.0), 'OK')

      imgui.EndTable()

    imgui.End()

  def _draw_thumbs_up_editor(self) -> None:
    imgui.SetNextWindowSize(imgui.Vec2(430, 590), int(imgui.Cond.FirstUseEver))
    imgui.SetNextWindowPos(imgui.Vec2(20, 325), int(imgui.Cond.FirstUseEver))
    imgui.Begin('Task Waypoint & TCP IK Editor')
    try:
      tgt = self.st.tuner_target
      imgui.TextColored(imgui.Vec4(0.65, 0.85, 1.0, 1.0), 'Select Task to Edit:')
      task_btns = (
          ('cut', '1. Cut'), ('screw', '2. Screw'), ('bottle', '3. Bottle'),
          ('drill', '4. Drill'), ('rj45', '5. RJ45'), ('thumbs_up', 'Thumbs Up'),
      )
      for ti, (tkey, tlbl) in enumerate(task_btns):
        if ti % 3 != 0:
          imgui.SameLine()
        mark = '* ' if tgt == tkey else ''
        if imgui.Button(f'{mark}{tlbl}##tgt_{tkey}', imgui.Vec2(128, 25)):
          self.viewer.send_to_sim(WaypointEditEvent(action='set_target', target=tkey))

      ch, val = imgui.Checkbox('Live Slider Mode (Hold Selected Waypoint)', self.st.tuner_active)
      if ch:
        self.viewer.send_to_sim(WaypointEditEvent(action='toggle', flag=val))

      if imgui.Button('Play Task', imgui.Vec2(115, 26)):
        self.viewer.send_to_sim(WaypointEditEvent(action='play'))
      imgui.SameLine()
      if imgui.Button('+ Add Pose', imgui.Vec2(88, 26)):
        self.viewer.send_to_sim(WaypointEditEvent(action='add_wp'))
      imgui.SameLine()
      if imgui.Button('- Del', imgui.Vec2(55, 26)):
        self.viewer.send_to_sim(WaypointEditEvent(action='del_wp'))
      imgui.SameLine()
      if imgui.Button('Save JSON', imgui.Vec2(95, 26)):
        self.viewer.send_to_sim(WaypointEditEvent(action='save'))

      if tgt == 'rj45':
        imgui.TextColored(
            imgui.Vec4(0.55, 0.88, 1.0, 1.0),
            f'RJ45 Live: Pull {self.st.rj45_pull_mm:+.1f} mm | Latch {self.st.rj45_latch_deg:.1f} deg | Seated: {"YES" if self.st.rj45_seated else "NO"}',
        )

      if self.st.tuner_msg:
        imgui.TextColored(imgui.Vec4(0.45, 0.95, 0.55, 1.0), self.st.tuner_msg)

      if self.wps:
        imgui.Separator()
        imgui.Text(f'Waypoints ({len(self.wps)}) — click any to edit:')
        if imgui.BeginChild('wp_scroll', imgui.Vec2(0, 130), True):
          for i, w in enumerate(self.wps):
            if i % 2 != 0:
              imgui.SameLine()
            sel = (i == self.st.tuner_wp_idx)
            prefix = '* ' if sel else ''
            lbl = f'{prefix}[{i + 1}] {w["name"]}##tu_wp_{i}'
            if imgui.Button(lbl, imgui.Vec2(190, 23)):
              self.viewer.send_to_sim(WaypointEditEvent(action='select_wp', wp_idx=i))
        imgui.EndChild()

        idx = max(0, min(self.st.tuner_wp_idx, len(self.wps) - 1))
        wp = self.wps[idx]
        imgui.Separator()
        ch_d, vd = imgui.SliderFloat('Duration (s)##tu_dur', float(wp['duration']), 0.05, 3.00, '%.2f s')
        if ch_d:
          self.viewer.send_to_sim(WaypointEditEvent(action='set_dur', value=vd))

        imgui.Separator()
        imgui.TextColored(imgui.Vec4(1.0, 0.85, 0.35, 1.0), 'TCP IK Jog (Position & Rotation):')
        pos_step = getattr(self, 'tcp_pos_step_mm', 5.0)
        rot_step = getattr(self, 'tcp_rot_step_deg', 5.0)
        # Position step selector + X/Y/Z buttons
        for step_mm in (2.0, 5.0, 10.0):
          if step_mm > 2.0:
            imgui.SameLine()
          lbl_s = f'*{int(step_mm)}mm' if abs(pos_step - step_mm) < 0.1 else f'{int(step_mm)}mm'
          if imgui.Button(f'{lbl_s}##pstep_{int(step_mm)}', imgui.Vec2(54, 22)):
            self.tcp_pos_step_mm = step_mm
            pos_step = step_mm
        imgui.SameLine()
        imgui.Text(' | ')
        for step_deg in (5.0, 10.0, 15.0):
          imgui.SameLine()
          lbl_r = f'*{int(step_deg)}d' if abs(rot_step - step_deg) < 0.1 else f'{int(step_deg)}d'
          if imgui.Button(f'{lbl_r}##rstep_{int(step_deg)}', imgui.Vec2(48, 22)):
            self.tcp_rot_step_deg = step_deg
            rot_step = step_deg

        dm = pos_step / 1000.0
        dr = float(np.radians(rot_step))
        for (ax_p, lbl_p), (ax_r, lbl_r) in (
            (('x', 'X'), ('rx', 'Roll')),
            (('y', 'Y'), ('ry', 'Pitch')),
            (('z', 'Z'), ('rz', 'Yaw')),
        ):
          if imgui.Button(f'{lbl_p} -##jog_{ax_p}_m', imgui.Vec2(88, 24)):
            self.viewer.send_to_sim(WaypointEditEvent(action='jog_tcp', joint_name=ax_p, value=-dm))
          imgui.SameLine()
          if imgui.Button(f'{lbl_p} +##jog_{ax_p}_p', imgui.Vec2(88, 24)):
            self.viewer.send_to_sim(WaypointEditEvent(action='jog_tcp', joint_name=ax_p, value=+dm))
          imgui.SameLine()
          if imgui.Button(f'{lbl_r} -##jog_{ax_r}_m', imgui.Vec2(92, 24)):
            self.viewer.send_to_sim(WaypointEditEvent(action='jog_tcp', joint_name=ax_r, value=-dr))
          imgui.SameLine()
          if imgui.Button(f'{lbl_r} +##jog_{ax_r}_p', imgui.Vec2(92, 24)):
            self.viewer.send_to_sim(WaypointEditEvent(action='jog_tcp', joint_name=ax_r, value=+dr))
        imgui.Separator()

        hand = wp['hand']
        imgui.Text('Thumb (deg):')
        for jn, lo, hi in (
            ('thumb_cmc', -41.0, 30.0),
            ('thumb_abd', -15.0, 55.0),
            ('thumb_mcp', -22.0, 104.0),
            ('thumb_dip', -13.0, 106.0),
        ):
          deg = float(np.degrees(float(hand.get(jn, 0.0))))
          ch_h, vh = imgui.SliderFloat(f'{jn}##h_{jn}', deg, lo, hi, '%.1f deg')
          if ch_h:
            self.viewer.send_to_sim(WaypointEditEvent(action='set_hand', joint_name=jn, value=float(np.radians(vh))))

        if tgt == 'rj45':
          imgui.Text('Index (deg):')
          for jn, lo, hi in (
              ('index_abd', -22.0, 29.0),
              ('index_mcp', -23.0, 104.0),
              ('index_pip', -9.0, 106.0),
          ):
            deg = float(np.degrees(float(hand.get(jn, 0.0))))
            ch_h, vh = imgui.SliderFloat(f'{jn}##h_sp_{jn}', deg, lo, hi, '%.1f deg')
            if ch_h:
              self.viewer.send_to_sim(WaypointEditEvent(action='set_hand', joint_name=jn, value=float(np.radians(vh))))

        if imgui.CollapsingHeader('UR5 Arm Joints (deg)'):
          q_arm = wp['q_arm']
          arm_names = ('J1 Base', 'J2 Shoulder', 'J3 Elbow', 'J4 Wrist1', 'J5 Wrist2', 'J6 Wrist3')
          for j in range(6):
            deg = float(np.degrees(q_arm[j]))
            ch_a, va = imgui.SliderFloat(f'{arm_names[j]}##arm_{j}', deg, -360.0, 360.0, '%.1f deg')
            if ch_a:
              self.viewer.send_to_sim(WaypointEditEvent(action='set_arm', joint_idx=j, value=float(np.radians(va))))

        if imgui.CollapsingHeader('Other Fingers & Wrist (deg)'):
          for jn, lo, hi in (
              ('wrist', -65.0, 40.0),
              ('index_abd', -22.0, 29.0), ('index_mcp', -23.0, 104.0), ('index_pip', -9.0, 106.0),
              ('middle_abd', -29.0, 25.0), ('middle_mcp', -25.0, 100.0), ('middle_pip', -13.0, 107.0),
              ('ring_abd', -27.0, 22.0), ('ring_mcp', -24.0, 102.0), ('ring_pip', -13.0, 104.0),
              ('pinky_abd', -31.0, 28.0), ('pinky_mcp', -21.0, 101.0), ('pinky_pip', -13.0, 108.0),
          ):
            deg = float(np.degrees(float(hand.get(jn, 0.0))))
            ch_h, vh = imgui.SliderFloat(f'{jn}##h_oth_{jn}', deg, lo, hi, '%.1f deg')
            if ch_h:
              self.viewer.send_to_sim(WaypointEditEvent(action='set_hand', joint_name=jn, value=float(np.radians(vh))))
      else:
        imgui.Text('Loading waypoints...')
    finally:
      imgui.End()

  @messages.handler
  def on_gui(self, event: messages.BuildGuiEvent) -> None:
    self._update_camera()
    self._draw_stations_hud()
    self._draw_dynamixel_panel()
    self._draw_thumbs_up_editor()
