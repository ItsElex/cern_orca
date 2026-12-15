"""Cut the wire and drive the bolt with fingers in one simulation.
python -m simulation.show           how often the whole show works, with errors
python -m simulation.show out.mp4   high-quality video (needs pillow and imageio_ffmpeg)"""
import json
import sys

import config as cfg
import mujoco
import numpy as np

from simulation import bench
import cell
from simulation import finger_screw

TASKS = json.loads((cfg.PLANS / 'tasks.json').read_text())
TASKS['screw'] = finger_screw.make_plan(TASKS['screw'])
ORDER = [n for n in ('cut', 'screw') if n in TASKS]
LABEL = dict(cut='Cut the wire', screw='Turn the bolt with fingers')
CUT_CLOSEUP_PHASES = ('lower', 'there', 'squeeze', 'cut', 'loosen', 'raise')


def cut_closeup():
  return [*cfg.WIRE_XY, bench.T + cfg.PLATE[2] + cfg.RISER + .065], .28, 244., -16.


def driver_closeup():
  return [*cfg.BOLT_XY, bench.T + .15], .29, 420., -12.


def play(c, errors=None, on_step=None):
  """Nothing is reset between the jobs."""
  m = c.perturbed(errors) if errors else c.model
  d, e, out = mujoco.MjData(m), errors or {}, {}
  off, arm = e.get('hand', {}), np.array(e.get('arm', np.zeros(6)))
  shifted = lambda h: {j: v + off.get(j, 0) for j, v in h.items()}
  hand = TASKS[ORDER[0]]['hand']['pregrasp']
  c.pose(d, c.home + arm, shifted(hand))
  c.command(d, c.home + arm, shifted(hand))
  mujoco.mj_forward(m, d)
  for name in ORDER:
    goal, n = TASKS[name]['hand']['pregrasp'], round(1 / m.opt.timestep)
    for i in range(n):  # change the hand's posture at home
      c.command(d, c.home + arm, shifted({j: hand[j] + (goal[j] - hand[j]) * (i + 1) / n for j in goal}))
      mujoco.mj_step(m, d)
      if on_step:
        on_step(m, d, name, 'posture')
    hand = goal
    out[name] = c.run(TASKS[name], e, start=(m, d), on_step=on_step and (lambda m, d, p, name=name: on_step(m, d, name, p)))
  return out


_c = None


def start():
  global _c
  _c = bench.Cell(cfg.HERE / 'light.mjb')


def one(i):
  r = play(_c, _c.errors(i, 4242))
  return {n: r[n]['ok'] for n in r}


def shot(name, phase):
  """(look at, distance, azimuth, elevation) for the main view."""
  T = bench.T
  if name == 'cut' and phase in CUT_CLOSEUP_PHASES:
    return cut_closeup()
  if name == 'screw' and finger_screw.arm_held(phase):
    return driver_closeup()
  station = dict(cut=((cfg.CRADLE_XY, .165), (cfg.WIRE_XY, .165)), screw=((cfg.RACK_XY, .15), (cfg.BOLT_XY, .115)))[name]
  use = phase in ('lower', 'there', 'squeeze', 'cut', 'loosen', 'raise', 'driven', 'unturn') or phase.startswith(
      ('turn', 'press', 'back', 'regrip', 'firm', 'loosen', 'open')) and phase != 'open'
  if name == 'screw' and phase in ('squeeze', 'loosen'):
    use = False
  if phase in ('posture', 'settle', 'reach', 'return', 'stop'):
    return [.45, .02, T + .22], 1.45, 300, -20
  if phase in ('carry', 'return_carry'):
    return [(station[0][0][0] + station[1][0][0]) / 2, .06, T + .20], .72, 300, -18
  xy, z = station[use]
  return [*xy, T + z], (.36 if name == 'cut' else .44 if not use else .34), 300, -16


def video(path):
  import subprocess
  import imageio_ffmpeg
  from simulation import look
  from PIL import Image, ImageDraw, ImageFont
  c = bench.Cell()
  look.studio(c.spec, [.47, .04, bench.T + .1], 1.6)
  c.model = c.spec.compile()
  W, H, FPS = 1600, 900, 25
  main, small = look.Camera(c.model, W, H), None
  font = ImageFont.truetype('segoeui.ttf', 30)
  ff = subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(), '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24',
                         '-s', f'{W}x{H}', '-r', str(FPS), '-i', '-', '-c:v', 'libx264', '-crf', '19', '-preset', 'medium',
                         '-pix_fmt', 'yuv420p', '-movflags', '+faststart', path], stdin=subprocess.PIPE)
  s = dict(n=0, cam=None)
  every = round(1 / FPS / c.model.opt.timestep)

  def frame(m, d, name, phase):
    s['n'] += 1
    if s['n'] % every:
      return
    at, dist, az, el = shot(name, phase)
    goal = np.array([*at, dist, az, el])
    s['cam'] = goal if s['cam'] is None else s['cam'] + (goal - s['cam']) * .055  # glide, never jump
    k = s['cam']
    img = Image.fromarray(main.shoot(d, k[:3], k[3], k[4], k[5]))
    g = ImageDraw.Draw(img)
    g.text((40, H - 70), LABEL[name], font=font, fill=(235, 238, 242))
    if name == 'screw':
      g.text((W - 330, H - 70), f"bolt {np.degrees(d.joint('sw_screw').qpos[0]):4.0f}°", font=font, fill=(235, 238, 242))
    if name == 'cut' and not d.eq_active[m.equality('wire_a').id]:
      g.text((W - 240, H - 70), 'WIRE CUT', font=font, fill=(125, 255, 157))
    ff.stdin.write(np.asarray(img).tobytes())
  print({n: (r['ok'], r['why'], r['phase']) for n, r in play(c, on_step=frame).items()}, s['n'] // every, 'frames')
  ff.stdin.close()
  ff.wait()


if __name__ == '__main__':
  if len(sys.argv) > 1:
    video(sys.argv[1])
  else:
    from concurrent.futures import ProcessPoolExecutor
    c = bench.Cell()
    print('no errors:', {n: (r['ok'], r['why']) for n, r in play(c).items()})
    del c
    bench.save_light(cfg.HERE / 'light.mjb')
    with ProcessPoolExecutor(14, initializer=start) as ex:
      r = list(ex.map(one, range(96)))
    print('96 whole shows with errors:', {n: f'{np.mean([x[n] for x in r]):.0%}' for n in ORDER},
          'all:', f'{np.mean([all(x.values()) for x in r]):.0%}')
