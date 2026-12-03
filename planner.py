"""Shared path tools: straight hand paths, calm ways from and to home, calmness and clearance."""
import math

import mujoco
import numpy as np

import cell
import config as cfg

L = lambda path: [list(map(float, q)) for q in path]
BODIES = ('ur5_forearm_link', 'ur5_wrist_1_link', 'ur5_wrist_2_link', 'ur5_wrist_3_link', 'orca_right_tower',
          'orca_right_carpals', 'orca_right_middle_dp')


def measure(c, t):
  m, d, P, parts = c.model, mujoco.MjData(c.model), [], []
  ids = [m.body(b).id for b in BODIES]
  for _, _, cmds in cell.commands(t, .02):
    for q, hand in cmds:
      c.pose(d, q, hand)
      mujoco.mj_kinematics(m, d)
      P.append(q)
      parts.append(d.xpos[ids].copy())
  P, parts = np.array(P), np.array(parts)
  return dict(swing_deg=float(np.degrees(np.abs(P - P[0]).max())),
              above_table_m=float(parts[..., 2].max() - cell.preview.TABLE_Z),
              speed_m_s=float(np.linalg.norm(np.diff(parts, axis=0), axis=2).max() / .02),
              seconds=float(sum(x[1] for x in cell.timeline(t))))


def elbow_up(rng):
  return np.radians([rng.uniform(-180, 180), rng.uniform(-130, -50), rng.choice([-1, 1]) * rng.uniform(40, 130),
                     rng.uniform(-180, 180), rng.choice([-1, 1]) * rng.uniform(40, 140), rng.uniform(-180, 180)])


def follow(c, d, seed, poses):
  """Arm angles along a list of hand poses, or None if the arm would have to jump."""
  out = [np.array(seed)]
  for p, q in poses:
    x = c.ik(d, p, q, out[-1])
    if x is None or np.abs(x - out[-1]).max() > .35:
      return None
    out.append(x)
  return out


def line(a, b, quat, n=9):
  return [(a + (b - a) * t, quat) for t in np.linspace(0, 1, n)[1:]]


def orbit(centre, pos, quat, deg, n=9):
  """Hand poses turning about the vertical axis through `centre`."""
  out = []
  for t in np.linspace(0, 1, n)[1:]:
    a = math.radians(deg) * t
    r, p, q = np.array([math.cos(a / 2), 0, 0, math.sin(a / 2)]), np.zeros(3), np.zeros(4)
    mujoco.mju_rotVecQuat(p, np.asarray(pos) - centre, r)
    mujoco.mju_mulQuat(q, r, quat)
    out.append((centre + p, q))
  return out


def free(c, d, path, hand, allow):
  for q in path:
    c.pose(d, q, hand)
    mujoco.mj_fwdPosition(c.model, d)
    why = c.bad_contact(d, allow)
    if why:
      return why
  return None


def swing(home, A):
  ends = np.array([A['approach'][0], A['retreat'][-1]])
  turn = np.round((home - ends[0]) / (2 * np.pi)) * 2 * np.pi
  turn[2] = 0  # the elbow cannot make a full turn
  return float(np.abs(ends + turn - home).max()), turn


def complete(c, core, home):
  """Add the straight joint paths from and to home. None if they hit anything or are not calm."""
  _, turn = swing(home, core['arm'])
  A = {k: [np.array(q) + turn for q in p] for k, p in core['arm'].items()}
  if any(np.abs(np.array(p)).max() > 2 * np.pi - .05 for p in A.values()):
    return None, 'joint range'
  a, b = A['approach'][0], A['retreat'][-1]
  A.update(home=[home], end=[home], reach=[home + (a - home) * x for x in np.linspace(0, 1, 30)])
  A['return'] = [b + (home - b) * x for x in np.linspace(0, 1, 30)]
  d = mujoco.MjData(c.model)
  mujoco.mj_forward(c.model, d)
  why = free(c, d, A['reach'] + A['return'], core['hand']['pregrasp'], 0)
  if why:
    return None, why
  t = {**core, 'arm': {k: L(p) for k, p in A.items()}}
  t['calm'] = r = measure(c, t)
  if r['swing_deg'] > .95 * cfg.MAX_SWING_DEG or r['above_table_m'] > cfg.MAX_HEIGHT or \
      r['speed_m_s'] > .95 * cfg.MAX_POINT_SPEED:
    return None, 'not calm'
  return t, ''
