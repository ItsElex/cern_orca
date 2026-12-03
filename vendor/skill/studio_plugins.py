"""Studio panel for grasps.json. Launched by view.py, which sets ORCA_GRASPS."""
import copy
import dataclasses
import json
import os

import mujoco
import numpy as np
from mujoco.studio import messages, plugin
from mujoco.studio.app import plugins as app_plugins

import grasp as g

imgui = app_plugins.imgui
PATH = os.environ['ORCA_GRASPS']
with open(PATH, encoding='utf8') as _f:
  DATA = json.load(_f)
GRASPS = DATA['grasps']
EDITED = os.path.splitext(PATH)[0] + '.edited.json'


@dataclasses.dataclass(frozen=True)
class CommandEvent(messages.Event):
  name: str
  key: str = ''
  value: float = 0.


@dataclasses.dataclass(frozen=True)
class StatusSnapshot(messages.Snapshot):
  text: str = ''
  grasp: dict = dataclasses.field(default_factory=dict)
  scene: dict = dataclasses.field(default_factory=dict)


class GraspSim(plugin.SimPlugin):
  scene = None
  index = 0
  text = 'Ready'
  cur: dict = {}
  steps = -1   # -1 holds the pregrasp; otherwise steps since Close was pressed
  push = None  # (axis, sign, steps left)
  args: dict = dict(DATA['scene'])
  start = True

  def build(self):
    self.scene = g.Scene(**self.args)
    self.start = True
    self.handle.set_model(self.scene.spec)

  def report(self):
    self.handle.send_to_viewer(StatusSnapshot(
        text=self.text, scene=dict(self.args),
        grasp={k: copy.deepcopy(self.cur[k]) for k in ('pregrasp', 'close', 'pos')}))

  def restart(self):
    self.steps, self.push = -1, None
    self.scene.reset(self.handle.data, self.cur)

  @messages.handler
  def on_load(self, event: messages.LoadModelEvent) -> bool:
    if event.path:
      return False
    if not self.cur:
      self.cur = copy.deepcopy(GRASPS[0])
    self.build()
    return True

  @messages.handler
  def on_model(self, event: messages.PostModelEvent) -> None:
    if self.start:
      self.start, self.steps, self.push = False, -1, None
      self.scene.reset(event.data, self.cur)
    self.report()

  @messages.handler
  def on_step(self, event: messages.PreStepEvent) -> None:
    m, d, c = self.handle.model, self.handle.data, self.cur
    s = self.scene
    if d is None or m.nq != s.model.nq:
      return
    x = d.body('object').xfrc_applied
    x[:] = 0
    if self.steps < 0:
      return
    self.steps += 1
    k = min(1., self.steps / 300)
    if self.steps <= 350:  # same close, squeeze, release timing as grasp.evaluate
      s.set_ctrl(d, {j: c['pregrasp'][j] + (c['close'][j] - c['pregrasp'][j]) * k
                     for j in s.joints})
      if self.steps == 350:
        target, now = dict(c['close']), s.joints_of(d)
        for f in (*g.KINDS[c['kind']], 'thumb'):
          for j in (f + '_mcp', f + ('_dip' if f == 'thumb' else '_pip')):
            target[j] = float(np.clip(now[j] + DATA['squeeze_rad'], *s.range[j]))
        s.set_ctrl(d, target)
    elif self.steps >= 450:
      d.eq_active[m.equality('hold').id] = 0
      weight = self.args['mass'] * 9.81
      x[2] = -weight
      if self.push:
        axis, sign, left = self.push
        x[axis] += sign * DATA['push']
        self.push = (axis, sign, left - 1) if left > 1 else None

  @messages.handler
  def on_command(self, event: CommandEvent) -> None:
    n = event.name
    try:
      if n == 'select':
        self.cur = copy.deepcopy(GRASPS[int(event.value)])
        self.text = f'Grasp #{int(event.value)}'
        if self.args != DATA['scene']:
          self.args = dict(DATA['scene'])
          self.build()
        self.restart()
      elif n == 'close':
        self.restart()
        self.steps = 0
      elif n == 'open':
        self.restart()
      elif n == 'push':
        if self.steps < 650:
          self.text = 'Close first, then push'
        else:
          self.push = (int(event.key), event.value, 250)
      elif n in ('pregrasp', 'close_pose'):
        pose = 'pregrasp' if n == 'pregrasp' else 'close'
        self.cur[pose][event.key] = event.value
        self.text = 'Edited: not tested'
        self.restart()
      elif n == 'pos':
        self.cur['pos'][int(event.key)] = event.value
        self.text = 'Edited: not tested'
        self.restart()
      elif n == 'scene':
        self.args = {**self.args, event.key: event.value}
        self.text = 'Edited: not tested'
        self.build()
      elif n == 'size':
        kind, _, a = self.args['obj'].partition(':')
        a = a.split(',')
        a[int(event.key)] = f'{event.value:.4f}'
        self.args = {**self.args, 'obj': f'{kind}:{",".join(a)}'}
        self.text = 'Edited: not tested'
        self.build()
      elif n in ('test', 'save'):
        r = g.evaluate(self.scene, self.cur, DATA['push'], DATA['squeeze_rad'], DATA['torque'])
        self.text = (f"PASS score {r['score']:.2f}, shift {r['shift_mm']:.1f} mm, "
                     f"rotation {r['rot_deg']:.1f} deg" if r['ok'] else f"FAIL: {r['why']}")
        if n == 'save' and r['ok']:
          self.save({**self.cur, **r})
        elif n == 'save':
          self.text += ' (not saved)'
    except (ValueError, OSError) as e:
      self.text = f'Error: {e}'
    self.report()

  def save(self, h):
    out = {**DATA, 'scene': self.args, 'grasps': []}
    if os.path.exists(EDITED):
      with open(EDITED, encoding='utf8') as f:
        old = json.load(f)
      if old['scene'] != self.args:
        raise ValueError(f'{EDITED} holds grasps for another object; move it first')
      out = old
    # The original search's robustness result does not apply to an edited grasp.
    for k in ('recheck', 'robust', 'transfer', 'select', 'real_deg'):
      h.pop(k, None)
    h['object_pos_in_mount'], h['object_quat_in_mount'] = self.scene.to_hand(h['pos'], h['quat'])
    out['grasps'].append(h)
    tmp = EDITED + '.tmp'
    with open(tmp, 'w', encoding='utf8') as f:
      json.dump(out, f, indent=1)
    os.replace(tmp, EDITED)
    self.text += f' saved to {os.path.basename(EDITED)}'


class GraspPanel(plugin.ViewerPlugin):
  status = StatusSnapshot()

  @messages.handler
  def on_status(self, s: StatusSnapshot) -> None:
    self.status = s

  def send(self, name, key='', value=0.):
    self.viewer.send_to_sim(CommandEvent(name, str(key), float(value)))

  def slider(self, label, value, lo, hi, *cmd):
    changed, v = imgui.SliderFloat(label, float(value), float(lo), float(hi))
    if changed:
      self.send(*cmd, v)

  @messages.handler
  def on_gui(self, event: messages.BuildGuiEvent) -> None:
    st = self.status
    imgui.SetNextWindowSize(imgui.Vec2(420, 480), int(imgui.Cond.FirstUseEver))
    imgui.Begin('ORCA grasps')
    try:
      imgui.TextWrapped(st.text)
      for i, h in enumerate(GRASPS):
        if imgui.Button(f"#{i} {'ready' if 'real_deg' in h else 'sim only'} {h.get('transfer', 0):.0%}##g{i}"):
          self.send('select', value=i)
        if i % 3 != 2 and i + 1 < len(GRASPS):
          imgui.SameLine()
      for i, (label, name) in enumerate((('Close and hold', 'close'), ('Open', 'open'),
                                         ('Test', 'test'), ('Save', 'save'))):
        if i:
          imgui.SameLine()
        if imgui.Button(label):
          self.send(name)
      for i in range(6):
        if i:
          imgui.SameLine()
        if imgui.Button(f"Push {'+-'[i % 2]}{'xyz'[i // 2]}"):
          self.send('push', i // 2, 1 - 2 * (i % 2))
      if not st.grasp:
        return
      if imgui.CollapsingHeader('Object'):
        for k, hi in (('mass', 2.), ('friction', 2.)):
          self.slider(k, st.scene[k], .01, hi, 'scene', k)
        kind, _, a = st.scene['obj'].partition(':')
        if kind != 'mesh':
          for i, v in enumerate(a.split(',')):
            self.slider(f'size {i} (m)', float(v), .005, .25, 'size', i)
        for i, v in enumerate(st.grasp['pos']):
          self.slider(f"position {'xyz'[i]}", v, GRASPS[0]['pos'][i] - .08,
                      GRASPS[0]['pos'][i] + .08, 'pos', i)
      for title, pose, name in (('Open pose (rad)', 'pregrasp', 'pregrasp'),
                                ('Closing target (rad)', 'close', 'close_pose')):
        if imgui.CollapsingHeader(title):
          for j, v in st.grasp[pose].items():
            self.slider(f'{j}##{pose}', v, -1.2, 1.9, name, j)
    finally:
      imgui.End()
