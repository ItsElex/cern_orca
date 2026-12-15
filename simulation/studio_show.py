"""Workshop panel for individual jobs, the full sequence, and reset. Start with view.py."""
import copy
import dataclasses

import mujoco
import numpy as np
from mujoco.studio import messages, plugin
from mujoco.studio.app import plugins as app_plugins

from simulation import bench
from simulation import bottle_workshop
import cell
import config as cfg
from simulation import finger_screw
from simulation import look
from simulation.show import CUT_CLOSEUP_PHASES, LABEL, ORDER, TASKS, cut_closeup, driver_closeup

ORDER = [*ORDER, 'bottle']
LABEL = dict(LABEL, bottle='Open and reseal the bottle')
imgui = app_plugins.imgui


@dataclasses.dataclass(frozen=True)
class CommandEvent(messages.Event):
  name: str
  key: str = ''


@dataclasses.dataclass(frozen=True)
class StatusSnapshot(messages.Snapshot):
  text: str = ''
  wire: str = ''
  bolt: str = ''
  wire_cut: bool = False
  closeup: str = ''
  arm_holding: bool = False


class WorkshopSim(plugin.SimPlugin):
  c = None
  todo = None
  text, ticks = 'Ready', 0
  queue: list = []
  failed = False
  sample = None

  @messages.handler
  def on_load(self, event: messages.LoadModelEvent) -> bool:
    if event.path:
      return False
    self.c = bottle_workshop.Cell()
    look.studio(self.c.spec, [.47, .04, bench.T + .1], 1.6)
    self.handle.set_model(self.c.spec)
    return True

  def start_over(self):
    m, d = self.handle.model, self.handle.data
    mujoco.mj_resetData(m, d)
    self.hand = dict(TASKS[ORDER[0]]['hand']['pregrasp'])
    self.c.pose(d, self.c.home, self.hand)
    self.c.command(d, self.c.home, self.hand)
    mujoco.mj_forward(m, d)
    self.queue, self.todo, self.text = [], None, 'Ready'
    self.failed, self.sample = False, None
    self.phase = ''
    self.cut_force = None

  @messages.handler
  def on_model(self, event: messages.PostModelEvent) -> None:
    self.start_over()

  def job(self, name):
    if name == 'bottle':
      for phase, i, q, hand in bottle_workshop.job_commands(self.checker, self.handle.data, self.hand):
        yield phase, i, False, q, hand
      return
    t, dt = TASKS[name], self.handle.model.opt.timestep
    a, goal, n = dict(self.hand), t['hand']['pregrasp'], round(1 / dt)
    for i in range(n):  # at home, away from everything
      yield 'changing grip', i, False, self.c.home, {j: a[j] + (goal[j] - a[j]) * (i + 1) / n for j in goal}
    for phase, count, cmds in self.checker.task_commands(t, self.handle.model, self.handle.data):
      for i, (q, hand) in enumerate(cmds):
        yield phase, i, i == count - 1, q, hand

  def start_job(self, name, m, d):
    if name == 'bottle':
      bottle_workshop.reset_workpiece(m, d)
      self.checker = copy.copy(self.c)
      self.checker.model, self.checker.goal = m, name
      self.now, self.todo = name, self.job(name)
      return
    # Supply a fresh simulated workpiece only after a clean return to home.
    joints = {
        'cut': ('wire_flex', 'wire_a', 'wire_b'),
        'screw': ('sw_screw', 'bolt_z', 'ratchet'),
    }[name]
    for n in joints:
      q = m.joint(n).qposadr[0]
      d.joint(n).qpos[0] = m.qpos0[q]
      d.joint(n).qvel[0] = 0
    if name == 'cut':
      for n in ('wire_a', 'wire_b'):
        d.eq_active[m.equality(n).id] = 1
      d.userdata[0] = 0
      self.cut_force = None
    elif name == 'screw':
      d.userdata[1] = 0
    mujoco.mj_forward(m, d)
    self.checker = copy.copy(self.c)
    self.checker.model, self.checker.goal = m, name
    self.now, self.todo = name, self.job(name)

  @messages.handler
  def on_step(self, event: messages.PreStepEvent) -> None:
    m, d = self.handle.model, self.handle.data
    if d is None or self.c is None or m.nq != self.c.model.nq:
      return
    if self.todo is None and self.queue:
      self.start_job(self.queue.pop(0), m, d)
    if self.todo is not None:
      try:
        step = next(self.todo, None)
      except RuntimeError as error:
        self.queue, self.todo, self.failed = [], None, True
        self.text = f'Failed — {LABEL[self.now]} / {error}'
        return
      if step is None:
        self.todo, self.text = None, f'Passed — {LABEL[self.now]}'
      else:
        phase, i, phase_end, q, self.hand = step
        self.phase = phase
        self.c.command(d, q, self.hand)
        self.sample = (phase, i, phase_end)
        if phase.startswith(('finger_turn_', 'finger_reset_')):
          _, action, stroke = phase.split('_')
          action = 'Turning' if action == 'turn' else 'Resetting the grip'
          self.text = f'{action} · stroke {stroke} of {finger_screw.STROKES}'
        else:
          self.text = f'{LABEL[self.now]}: {phase}'

  @messages.handler
  def after_step(self, event: messages.PostStepEvent) -> None:
    m, d = event.model, event.data
    if self.c is None or m.nq != self.c.model.nq:
      return
    was_whole = bool(d.eq_active[m.equality('wire_a').id])
    cut = bench.update(m, d)
    if cut and was_whole:
      self.cut_force = float(d.userdata[0])
    if self.sample is not None:
      phase, i, phase_end = self.sample
      self.sample = None
      why = self.checker.step_failure(d, phase, check_contacts=i % 10 == 0)
      if why is None and phase_end:
        why = self.checker.check(phase, m, d, {})
      if why:
        if why != 'unstable':
          # Preserve the grip at a failed rack entry, before the release phase.
          joint_angles = self.hand if phase == 'place' and self.now == 'screw' else {
              j: float(d.qpos[self.c.qhand[j]]) for j in self.hand
          }
          self.c.command(d, d.qpos[self.c.qarm].copy(), joint_angles)
        self.queue, self.todo, self.failed = [], None, True
        self.text = f'Failed — {LABEL[self.now]} / {phase}: {why}. Start over to retry.'
    self.ticks += 1
    if self.ticks % 40 == 0:
      a, b = bench.blade_force(m, d)
      wire = 'CUT' if cut else f'whole · blades {a:.0f} / {b:.0f} N · filtered min {d.userdata[0]:.0f} N'
      if cut and self.cut_force is not None:
        wire += f' at {self.cut_force:.1f} N'
      angle = float(np.degrees(d.joint('sw_screw').qpos[0]))
      advance = -1000 * float(d.joint('bolt_z').qpos[0])
      closeup = ''
      arm_holding = self.todo is not None and self.now == 'screw' and finger_screw.arm_held(self.phase)
      if self.todo is not None:
        if self.now == 'cut' and self.phase in CUT_CLOSEUP_PHASES:
          closeup = 'cut'
        elif arm_holding:
          closeup = 'screw'
        elif self.now == 'bottle':
          closeup = 'bottle'
      self.handle.send_to_viewer(StatusSnapshot(
          self.text, wire, f'{angle:.0f}° · advanced {advance:.2f} mm', cut,
          closeup, arm_holding))

  @messages.handler
  def on_command(self, e: CommandEvent) -> None:
    if e.name == 'over':
      self.start_over()
    elif self.failed:
      return
    elif e.name == 'job' and e.key in LABEL:
      self.queue = self.queue + [e.key]
    elif e.name in ('all', 'both'):
      self.queue = self.queue + ORDER


class WorkshopPanel(plugin.ViewerPlugin):
  st = StatusSnapshot()
  automatic_closeup = True
  saved_view = None

  @messages.handler
  def on_status(self, s: StatusSnapshot) -> None:
    self.st = s

  def update_camera(self):
    camera = self.viewer.camera
    if self.automatic_closeup and self.st.closeup:
      if self.saved_view is None:
        self.saved_view = (camera.type, camera.lookat.copy(), camera.distance, camera.azimuth, camera.elevation)
        camera.type = mujoco.mjtCamera.mjCAMERA_FREE
      shot = {'cut': cut_closeup, 'screw': driver_closeup, 'bottle': bottle_workshop.closeup}[self.st.closeup]
      lookat, distance, azimuth, elevation = shot()
      camera.lookat[:] += .1 * (np.array(lookat) - camera.lookat)
      camera.distance += .1 * (distance - camera.distance)
      camera.azimuth += .1 * ((azimuth - camera.azimuth + 180.) % 360. - 180.)
      camera.elevation += .1 * (elevation - camera.elevation)
    elif self.saved_view is not None:
      camera.type, lookat, camera.distance, camera.azimuth, camera.elevation = self.saved_view
      camera.lookat[:] = lookat
      self.saved_view = None

  @messages.handler
  def on_gui(self, event: messages.BuildGuiEvent) -> None:
    self.update_camera()
    send = lambda n, k='': self.viewer.send_to_sim(CommandEvent(n, k))
    imgui.SetNextWindowSize(imgui.Vec2(350, 250), int(imgui.Cond.FirstUseEver))
    imgui.Begin('Workshop')
    try:
      imgui.TextWrapped(self.st.text)
      if self.st.arm_holding:
        imgui.TextColored(imgui.Vec4(.45, 1, .57, 1), 'UR5 holding position')
      if self.st.wire_cut:
        imgui.SetWindowFontScale(1.6)
        try:
          imgui.TextColored(imgui.Vec4(.45, 1, .57, 1), 'WIRE CUT')
        finally:
          imgui.SetWindowFontScale(1.)
      imgui.TextWrapped(f'Wire: {self.st.wire}')
      imgui.TextWrapped(f'Bolt: {self.st.bolt}')
      if imgui.Button('Run all'):
        send('all')
      imgui.SameLine()
      if imgui.Button('Start over'):
        send('over')
      for n in ORDER:
        if imgui.Button(LABEL[n]):
          send('job', n)
      _, self.automatic_closeup = imgui.Checkbox('Automatic close-ups', self.automatic_closeup)
    finally:
      imgui.End()
