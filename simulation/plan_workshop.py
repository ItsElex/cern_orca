"""Plan both jobs: pick up the tool, carry it, use it, put it back. Run grip_search.py cut and screw first.
Writes layout.json (station directions, resting pose) and tasks.json."""
import json
import math
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor

import mujoco
import numpy as np

import config as cfg
from simulation import bench
import cell
from simulation import planner as pl

T, SEEDS, WORKERS = bench.T, 6, 16
UP = dict(cut=.075, screw=.115)     # how far the tool is lifted out
RISE = dict(cut=.12, screw=.03)     # on top of the approach, before swinging home
SEAT = .006                         # the cutters are pushed this much further down, onto their stop
PRESS, PUSH = .0015, .004           # into the socket on arrival, and harder before each turn


def mul(a, b):
  p, q = np.zeros(3), np.zeros(4)
  mujoco.mju_mulPose(p, q, *(np.array(x, float) for x in (*a, *b)))
  return p, q


def inverse(a):
  p, q = np.zeros(3), np.zeros(4)
  mujoco.mju_negPose(p, q, *(np.array(x, float) for x in a))
  return p, q


def rot(q, v):
  out = np.zeros(3)
  mujoco.mju_rotVecQuat(out, np.array(v, float), q)
  return out


def shift(a, v):
  return a[0] + v, a[1]


def between(a, b, step=.02):
  n = max(3, round(float(np.linalg.norm(b[0] - a[0])) / step) + 1)
  return pl.line(a[0], b[0], a[1], n)


def glide(a, b, n):
  """Hand poses from a to b, turning evenly on the way."""
  q, v, out = np.zeros(4), np.zeros(3), []
  mujoco.mju_subQuat(v, b[1], a[1])
  for t in np.linspace(0, 1, n)[1:]:
    q = np.array(a[1], float)
    mujoco.mju_quatIntegrate(q, v, t)
    out.append((a[0] + (b[0] - a[0]) * t, q))
  return out


def set_yaw(m, yaw):
  for n in ('cradle', 'wire'):
    m.body_quat[m.body(n).id] = bench.yawed(yaw)
  m.body_quat[m.body('sw_cutter').id] = m.qpos0[m.joint('cutter_free').qposadr[0] + 3:][:4] = bench.standing(yaw)


def chain(c, d, start, legs):
  """Arm angles along consecutive legs of hand poses; None where the arm would have to jump."""
  out, q = {}, start
  for name, poses in legs:
    path = pl.follow(c, d, q, poses)
    if path is None:
      return None, name
    out[name], q = path, path[-1]
  return out, ''


def legs_for(kind, t, yaw):
  """(first hand pose, [(leg, hand poses)...]) for one way of holding the tool."""
  hold = (t['tool_pos_in_mount'], t['tool_quat_in_mount'])
  if kind == 'cut':
    here = np.array([*cfg.CRADLE_XY, T + cfg.PIVOT_Z])
    there = np.array([*cfg.WIRE_XY, T + cfg.PIVOT_Z - SEAT])
  else:
    here = np.array([*cfg.RACK_XY, T + cfg.PLATE[2] + .001])
    there = np.array([*cfg.BOLT_XY, T + bench.SEAT + cfg.PROUD + .004 - PRESS])
  a = mul((here, bench.yawed(yaw)), inverse(hold))
  b = mul((there, bench.yawed(yaw)), inverse(t['held']))      # as the tool really sits in the hand
  put = mul((here, bench.yawed(yaw)), inverse(t['after']))
  into = np.array(t['into_in_mount'])
  away = -rot(a[1], into / np.linalg.norm(into)) * cfg.APPROACH
  up, top = np.array([0, 0, UP[kind]]), np.array([0, 0, RISE[kind]])
  above_a, above_put = shift(a, up), shift(put, up)
  above_b = (np.array([*b[0][:2], above_a[0][2]]), b[1])  # carry level
  first = shift(a, away + top)
  L = [('approach', between(first, shift(a, away)) + between(shift(a, away), a)), ('lift', between(a, above_a)),
       ('carry', glide(above_a, above_b, 13)), ('lower', between(above_b, b))]
  if kind == 'cut':
    end = b
    L += [('raise', between(b, above_b))]
    last = above_b
  else:
    drop = np.array([0, 0, -cfg.PITCH * cfg.TURN_DEG / 360])
    pose = shift(b, np.array([0, 0, -PUSH]))
    L.append(('press', pl.line(b[0], pose[0], b[1], 3)))
    for k in range(cfg.STROKES):  # the ratchet: drive forwards, turn back without letting go
      turn = pl.orbit(there, pose[0], pose[1], -cfg.TURN_DEG, 13)
      turn = [(p + drop * (i + 1) / len(turn), q) for i, (p, q) in enumerate(turn)]
      L.append((f'turn{k}', turn))
      pose = turn[-1]
      if k + 1 < cfg.STROKES:
        L.append((f'back{k}', pl.orbit(there, pose[0], pose[1], cfg.TURN_DEG, 13)))
        pose = L[-1][1][-1]
    # Let go and take it again as at the rack, so it sits in the hand as planned for putting it back.
    nominal = (np.array(t['tool_pos_in_mount']), np.array(t['tool_quat_in_mount']))
    q_tool = np.zeros(4)
    mujoco.mju_mulQuat(q_tool, np.array(pose[1], float), nominal[1])
    fixed = mul((there + drop * cfg.STROKES + [0, 0, PRESS], q_tool), inverse(nominal))
    L.append(('regrasp', pl.line(pose[0], fixed[0], pose[1], 4)))
    pose = fixed
    high = (pose[0] + [0, 0, above_b[0][2] - pose[0][2]], pose[1])
    L += [('raise', between(pose, high)), ('unturn', pl.orbit(there, high[0], high[1], cfg.TURN_DEG, 13))]
    last = (L[-1][1][-1][0], above_b[1])
  lead = .002 * (kind == 'screw')  # let the driver drop the last bit into its rack
  home_a = shift(put, np.array([0, 0, lead]))
  L += [('return_carry', glide(last, above_put, 13)), ('place', between(above_put, home_a)),
        ('retreat', glide(home_a, shift(put, away), 8) + glide(shift(put, away), first, 8))]
  return first, L


def core(c, kind, t, yaw, rng, why):
  d = mujoco.MjData(c.model)
  mujoco.mj_forward(c.model, d)
  first, L = legs_for(kind, t, yaw)
  out = []
  for _ in range(SEEDS):
    q = c.ik(d, *first, pl.elbow_up(rng))
    if q is None:
      why['ik'] = why.get('ik', 0) + 1
      continue
    A, bad = chain(c, d, q, L)
    if A is None:
      why['path ' + bad] = why.get('path ' + bad, 0) + 1
      continue
    c.goal = kind
    H, bad = t, None
    tool = c.model.joint('object_free' if kind == 'screw' else 'cutter_free').qposadr[0]
    z = d.qpos[tool + 2]
    for name, path in A.items():
      carried = name not in ('approach', 'retreat')
      d.qpos[tool + 2] = z + 5 * carried  # the carried tool is not where it stands
      bad = pl.free(c, d, path, H['squeeze'] if carried and kind == 'screw' else H['hold'] if carried else H['pregrasp'], 0)
      if bad:
        bad = name + ': ' + bad
        break
    d.qpos[tool + 2] = z
    if bad:
      why[bad] = why.get(bad, 0) + 1
      continue
    out.append(dict(goal=kind, arm=A, hand={k: t[k] for k in ('pregrasp', 'hold', 'squeeze')},
                    phases=phases(kind, A), yaw=int(yaw)))
    A.update(grip=[A['approach'][-1]], there=[A['lower'][-1]], put=[A['place'][-1]])
    for k in range(cfg.STROKES if kind == 'screw' else 0):
      A[f'at{k}'] = [A[f'turn{k}'][-1]]
    if kind == 'screw':
      A['again'] = [A['regrasp'][-1]]
  return out


def phases(kind, A):
  P, H, S = 'pregrasp', 'hold', 'squeeze'
  G = S if kind == 'screw' else H      # the grip used for carrying
  out = [['settle', 'home', P, P, .5], ['reach', 'reach', P, P, 0], ['approach', 'approach', P, P, 1.4],
         ['pause', 'grip', P, P, .3], ['close', 'grip', P, H, 1.]]
  out += [['squeeze', 'grip', H, S, .4]] if kind == 'screw' else []
  out += [['settle_grip', 'grip', G, G, .2], ['lift', 'lift', G, G, 1.4], ['carry', 'carry', G, G, 1.6],
          ['lower', 'lower', G, G, 1.8], ['there', 'there', G, G, .3]]
  if kind == 'cut':
    out += [['squeeze', 'there', H, S, 1.2], ['cut', 'there', S, S, .4], ['loosen', 'there', S, H, .8]]
  else:
    out += [['press', 'press', S, S, .5]]
    for k in range(cfg.STROKES):
      out += [[f'turn{k}', f'turn{k}', S, S, 1.8]] + ([[f'back{k}', f'back{k}', S, S, 1.2]] if k + 1 < cfg.STROKES else [])
    out += [['driven', f'at{cfg.STROKES - 1}', S, S, .2], ['loosen_last', f'at{cfg.STROKES - 1}', S, H, .3],
            ['open_last', f'at{cfg.STROKES - 1}', H, P, .7], ['regrasp', 'regrasp', P, P, .8], ['close_again', 'again', P, H, .8],
            ['squeeze_again', 'again', H, S, .3]]
  out += [['raise', 'raise', G, G, 1.4]] + ([['unturn', 'unturn', G, G, 1.2]] if kind == 'screw' else [])
  out += [['return_carry', 'return_carry', G, G, 1.6], ['place', 'place', G, G, 1.8]]
  out += [['loosen', 'put', S, H, .3]] if kind == 'screw' else []
  return out + [['open', 'put', H, P, 1.], ['clear', 'put', P, P, .3], ['retreat', 'retreat', P, P, 1.4],
                ['return', 'return', P, P, 0], ['stop', 'end', P, P, .4]]


# ---- worker processes: one bench each ------------------------------------------
_cell = None


def start(layout):
  vars(cfg).update(layout)
  global _cell
  _cell = bench.Cell(cfg.HERE / 'light.mjb')


def nominal(t):
  return _cell.run(t)


def trial(x):
  t, i, seed = x
  return _cell.run(t, _cell.errors(i, seed))


def rates(ex, ts, n, seed):
  r = list(ex.map(trial, [(t, i, seed) for t in ts for i in range(n)], chunksize=3))
  return [float(np.mean([x['ok'] for x in r[k * n:(k + 1) * n]])) for k in range(len(ts))], r


def count(rs):
  out = {}
  for r in rs:
    k = 'ok' if r['ok'] else r['phase'] + ': ' + r['why']
    out[k] = out.get(k, 0) + 1
  return dict(sorted(out.items(), key=lambda x: -x[1])[:8])


def choose(ex, name, ts):
  got = list(ex.map(nominal, ts))
  print(name, 'without errors:', count(got), flush=True)
  good = [t for t, r in zip(ts, got) if r['ok']]
  for n, seed, keep in ((9, 1, 8), (27, 2, 3), (54, 3, 1)):
    if not good:
      return None
    s, r = rates(ex, good, n, seed)
    order = np.argsort(s)[::-1][:keep]
    print('  round of', n, [round(s[i], 2) for i in order[:6]], count(r), flush=True)
    good = [good[i] for i in order]
  return good[0]


def main():
  (cfg.PLANS / 'layout.json').unlink(missing_ok=True)
  c, f = bench.Cell(), cfg.HERE / 'cores.pkl'
  if '--again' in sys.argv and f.exists():
    found = pickle.loads(f.read_bytes())
  else:
    found = {}
    for kind, yaws in (('cut', range(0, 360, 20)), ('screw', range(0, 360, 20))):
      found[kind], why = [], {}
      grips = json.loads((cfg.PLANS / f'grips_{kind}.json').read_text())
      candidates = list(enumerate(grips[:10])) if kind == 'cut' else [(4, grips[4])]
      for k, t in candidates:
        for yaw in yaws:
          set_yaw(c.model, yaw if kind == 'cut' else cfg.CRADLE_YAW_DEG)
          found[kind] += core(c, kind, t, yaw, np.random.default_rng([3, k, yaw]), why)
      print(kind, len(found[kind]), 'ways for the arm', dict(sorted(why.items(), key=lambda x: -x[1])[:9]), flush=True)
    f.write_bytes(pickle.dumps(found))
  if not all(found.values()):
    raise SystemExit('the arm cannot do it')
  w = lambda q: (q + np.pi) % (2 * np.pi) - np.pi
  E = {k: np.array([(np.min(p, 0) + np.max(p, 0)) / 2 for x in cs
                    for p in [np.vstack(list(x['arm'].values()))]]) for k, cs in found.items()}
  D = E['cut'][:, None] - E['screw'][None]
  D = np.where(np.arange(6) == 2, np.abs(D), np.abs(w(D))).max(2)
  order = np.dstack(np.unravel_index(np.argsort(D, axis=None), D.shape))[0]
  print('closest pair, deg:', round(math.degrees(D.min())), flush=True)
  d = mujoco.MjData(c.model)
  mujoco.mj_forward(c.model, d)
  homes, why = [], {}
  for i, j in order[:4000:10]:
    a, b = E['cut'][i], E['screw'][j]
    h = w(a + np.where(np.arange(6) == 2, b - a, w(b - a)) / 2)
    yaw = found['cut'][i]['yaw']
    set_yaw(c.model, yaw)
    ok = {}
    for k, cs in found.items():
      mine = [x for x in cs if k == 'screw' or x['yaw'] == yaw]
      mine = sorted(mine, key=lambda x: pl.swing(h, x['arm'])[0])[:30]
      c.goal, ok[k] = '', []  # on the way there and home, nothing may be touched
      for x in mine:
        t, r = pl.complete(c, x, h)
        why[k + ': ' + r] = why.get(k + ': ' + r, 0) + 1
        if t:
          ok[k].append(t)
        if len(ok[k]) >= 12:
          break
      if not ok[k]:
        break
    if all(ok.get(k) for k in found):
      n = min(len(v) for v in ok.values())
      homes.append((n, h, yaw, ok))
      print('home', np.degrees(h).round().tolist(), 'cradle', yaw, {k: len(v) for k, v in ok.items()}, flush=True)
      if sum(x[0] >= 5 for x in homes) >= 3 or len(homes) >= 10:
        break
  print(dict(sorted(why.items(), key=lambda x: -x[1])[:10]), flush=True)
  if not homes:
    raise SystemExit('no resting pose suits both jobs')
  del c
  best = None
  for _, h, yaw, ok in sorted(homes, key=lambda x: -x[0])[:3]:
    layout = dict(HOME_DEG=np.degrees(h).tolist(), CRADLE_YAW_DEG=float(yaw), WIRE_YAW_DEG=float(yaw))
    vars(cfg).update(layout)
    bench.save_light(cfg.HERE / 'light.mjb')
    with ProcessPoolExecutor(WORKERS, initializer=start, initargs=(layout,)) as ex:
      picked = {k: choose(ex, k, v) for k, v in ok.items()}
      if not all(picked.values()):
        continue
      for k, t in picked.items():
        _, r = rates(ex, [t], 198, 1000)  # errors never used for choosing
        t['stress_success'] = float(np.mean([x['ok'] for x in r]))
        print(f"{k:6s} {t['stress_success']:.0%}", {a: round(b, 2) for a, b in t['calm'].items()}, count(r), flush=True)
    s = min(t['stress_success'] for t in picked.values())
    if best is None or s > best[0]:
      best = s, layout, picked
      (cfg.PLANS / 'layout.json').write_text(json.dumps(layout))
      (cfg.PLANS / 'tasks.json').write_text(json.dumps(picked))
    if s > .9:
      break
  if best is None:
    raise SystemExit('no plan survived')


if __name__ == '__main__':
  main()
