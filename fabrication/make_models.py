"""Every part's shape, built from dimensions (mm). Writes meshes/*.obj in metres.

uv run --offline --no-project --isolated --python 3.11 --with trimesh --with manifold3d --with scipy python -m fabrication.make_models
"""
import math
from pathlib import Path

import numpy as np
from manifold3d import CrossSection, Manifold

from config import WIRE_GUIDE_HALF_GAP

OUT = Path(__file__).resolve().parents[1] / 'meshes'
TAU = 2 * math.pi


def tris(m):
  x = m.to_mesh()
  return np.asarray(x.vert_properties)[:, :3].astype(float), np.asarray(x.tri_verts)


def save(name, V, F, crease=32., scale=.001):
  """OBJ with vertex normals: smooth across gentle edges, crisp across sharp ones."""
  V, F = np.asarray(V, float), np.asarray(F, int)
  fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
  area = np.linalg.norm(fn, axis=1)
  F, fn, area = F[area > 1e-9], fn[area > 1e-9], area[area > 1e-9]
  unit = fn / area[:, None]
  at = [[] for _ in V]
  for i, f in enumerate(F):
    for v in f:
      at[v].append(i)
  cos, N, key, rows = math.cos(math.radians(crease)), [], {}, []
  for i, f in enumerate(F):
    row = []
    for v in f:
      near = [j for j in at[v] if unit[j] @ unit[i] > cos]
      n = fn[near].sum(0)
      n /= np.linalg.norm(n)
      k = (round(n[0], 3), round(n[1], 3), round(n[2], 3))
      if k not in key:
        key[k] = len(N) + 1
        N.append(n)
      row.append(f'{v + 1}//{key[k]}')
    rows.append('f ' + ' '.join(row))
  (OUT / f'{name}.obj').write_text('\n'.join(
      ['v %.7f %.7f %.7f' % tuple(p * scale) for p in V] + ['vn %.4f %.4f %.4f' % tuple(n) for n in N] + rows) + '\n')
  print(f'{name:22s} {len(F):6d} triangles', (V.max(0) - V.min(0)).round(1))


def put(name, m, crease=32.):
  save(name, *tris(m), crease=crease)


def loft(rings, close=True):
  """Skin closed rings of equal length (first to last), with flat ends."""
  R, n = np.array(rings), len(rings[0])
  V, F = R.reshape(-1, 3), []
  for i in range(len(R) - 1):
    for k in range(n):
      a, b, c, d = i * n + k, i * n + (k + 1) % n, (i + 1) * n + k, (i + 1) * n + (k + 1) % n
      F += [(a, b, d), (a, d, c)]
  V = np.vstack([V, R[0].mean(0), R[-1].mean(0)])
  for k in range(n):
    F += [(len(V) - 2, (k + 1) % n, k), (len(V) - 1, (len(R) - 1) * n + k, (len(R) - 1) * n + (k + 1) % n)]
  return V, np.array(F)


def revolve(profile, n=96):
  """Turned part from (radius, height) points, about z."""
  return Manifold.revolve(CrossSection([profile]), n)


def rounded_rect(x, y, r, n=12):
  return CrossSection.square([x - 2 * r, y - 2 * r], True).offset(r, __import__('manifold3d').JoinType.Round, 2, 4 * n)


def block(x, y, z, r=4., c=1.):
  """Plate or block with rounded corners and chamfered top and bottom edges, bottom at z = 0."""
  q = rounded_rect(x, y, r)
  s = rounded_rect(x - 2 * c, y - 2 * c, max(r - c, .3))
  thin = .01
  lo = s.extrude(thin) + q.extrude(thin).translate([0, 0, c])
  hi = q.extrude(thin).translate([0, 0, z - c - thin]) + s.extrude(thin).translate([0, 0, z - thin])
  return (lo + hi).hull()


def cyl(r, h, z=0., n=72, r2=None):
  return Manifold.cylinder(h, r, r if r2 is None else r2, n).translate([0, 0, z])


def hexagon(af, h, z=0.):
  return Manifold.cylinder(h, af / math.sqrt(3), af / math.sqrt(3), 6).translate([0, 0, z])


def spline(P, n):
  """Smooth curve through the control points (Catmull-Rom)."""
  P = np.array(P, float)
  P = np.vstack([2 * P[0] - P[1], P, 2 * P[-1] - P[-2]])
  out = []
  for i in range(1, len(P) - 2):
    for t in np.linspace(0, 1, n, endpoint=False):
      a, b, c, d = P[i - 1:i + 3]
      out.append(.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t ** 2 + (3 * b - a - 3 * c + d) * t ** 3))
  return np.array(out + [P[-2]])


# ---------------------------------------------------------------- side cutters
# Modelled closed, jaws down (-z), pivot at the origin, axis along y. Half A: handle at -x, jaw at +x.
GRIP = [(-6.3, 13, 3.8, 4.6), (-7.6, 22, 4.5, 5.8), (-9.1, 38, 5.1, 6.8), (-9.8, 56, 5.3, 7.2),
        (-9.6, 76, 5.2, 7.2), (-8.9, 96, 5.0, 7.0), (-8.2, 110, 4.6, 6.4), (-7.9, 117, 3.6, 4.8)]
JAW, DISC, THICK = 21., 8.5, 4.6


def sdf_half():
  """Forged steel of half A: lapped pivot disc, jaw and neck with blended transitions."""
  def smin(a, b, k):
    h = max(k - abs(a - b), 0.) / k
    return min(a, b) - h * h * k / 4

  neck = np.array([(-1., 2.), (-4.9, 10.), (-7.6, 22.), (-9.0, 37.)])

  def f(x, y, z):
    d2 = math.hypot(x, z)
    disc = max(d2 - DISC, abs(y - 1.6) - 3.)            # A's lap, towards +y
    # jaw: wedge between the cutting plane x = 0 and a curved back
    t = min(max(-z / JAW, 0.), 1.)
    w, h = 6.0 * (1 - t) ** .8 + 2.3, THICK * (1 - .55 * t)
    bevel = -x * .94 + (abs(y) - .35) * .5               # two flats meeting at the cutting edge
    jaw = max(-x, x - w, abs(y) - h, z + 1., -JAW - z, bevel)
    best = 1e9
    for (ax, az), (bx, bz) in zip(neck, neck[1:]):
      u = ((x - ax) * (bx - ax) + (z - az) * (bz - az)) / ((bx - ax) ** 2 + (bz - az) ** 2)
      u = min(max(u, 0.), 1.)
      best = min(best, math.hypot(x - ax - u * (bx - ax), z - az - u * (bz - az)))
    n = max(best - 4.1, abs(y) - 3.6)
    body = smin(smin(disc, n, 3.), jaw, 1.2)
    lap = max(d2 - DISC - .25, y + .02 + 1.4)            # room for the other half's disc
    return -max(body, -lap)
  return f


def grip_rings(grow=0., ridges=True, n=48):
  C = spline([(x, z, a, b) for x, z, a, b in GRIP], 22)
  rings = []
  T = np.gradient(C[:, :2], axis=0)
  T /= np.linalg.norm(T, axis=1)[:, None]
  for i, ((x, z, a, b), t) in enumerate(zip(C, T)):
    s = i / (len(C) - 1)
    soft = math.sin(math.pi * min(s / .9, 1.)) if ridges else 0.
    cut = .28 * soft * max(0., math.sin(i * .62)) ** 4 if ridges else 0.  # fine finger ribs
    ring = []
    for k in range(n):
      u = TAU * k / n
      c, q = math.cos(u), math.sin(u)
      e = .82  # slightly squared ellipse
      px, py = (abs(c) ** e) * math.copysign(1, c) * (a + grow - cut), (abs(q) ** e) * math.copysign(1, q) * (b + grow - cut)
      ring.append((x + px * t[1], py, z - px * t[0]))
    rings.append(ring[::-1])
  a, b = rings[0], rings[-1]  # rounded ends
  cap = lambda r, k, dz: (np.array(r).mean(0) + (np.array(r) - np.array(r).mean(0)) * k + [0, 0, dz]).tolist()
  rings = [cap(a, .6, -1.2), cap(a, .9, -.7)] + rings
  rings += [cap(b, .86, 1.2), cap(b, .6, 2.0), cap(b, .25, 2.3)]
  return rings


def pliers():
  steel = Manifold.level_set(sdf_half(), [-17, -6, -23, 14, 6, 40], .42, 0.)
  V, F = tris(steel)
  save('cutter_steel', V, F, 55)
  V, F = loft(grip_rings())
  save('cutter_grip', V, F, 50)
  # rivet, with a turned step and a slot
  r = revolve([(0, -5.4), (3.6, -5.4), (4.1, -4.9), (4.1, 4.9), (3.6, 5.4), (0, 5.4)])
  ring = revolve([(2.5, 5.2), (2.9, 5.2), (2.9, 5.6), (2.5, 5.6)])
  put('cutter_rivet', (r - ring).rotate([90, 0, 0]))
  # return spring: a leaf on each half, bowed towards the other
  c = spline([(-4.6, 15), (-2.6, 22), (-1.2, 31), (-.9, 37), (-1.9, 42)], 10)
  t = np.gradient(c, axis=0)
  t /= np.linalg.norm(t, axis=1)[:, None]
  rings = [[(x + sx * .35 * n[1], sy * 2.2, z - sx * .35 * n[0]) for sx, sy in ((1, 1), (1, -1), (-1, -1), (-1, 1))]
           for (x, z), n in zip(c, t)]
  save('cutter_spring', *loft(rings), crease=20)
  # what physics uses: convex pieces
  R = [np.array(r) for r in grip_rings(ridges=False, n=20)]
  for i, (a, b) in enumerate(((0, 46), (45, 90), (89, 133), (132, len(R) - 1))):
    V, F = tris(Manifold.hull_points(np.vstack(R[a:b + 1:6] + [R[b]])))
    save(f'col_grip{i}', V, F)
  jaw = []
  for t in (0., .33, .66, .9, 1.):
    w, h = 6.0 * (1 - t) ** .8 + 2.3, THICK * (1 - .55 * t)
    z = -JAW * t * .97 - .6 * (t == 0)
    lead = 1.6 * (t == 1.)  # the tips' inner edges are bevelled: they steer the wire into the gap
    jaw += [(lead, .35, z), (lead, -.35, z), (h * .5 + lead, h, z), (h * .5 + lead, -h, z), (w * .8, h, z), (w * .8, -h, z),
            (w, h * .5, z), (w, -h * .5, z)]
  V, F = tris(Manifold.hull_points(np.array(jaw)))
  save('col_jaw', V, F)


# ---------------------------------------------------------------- hex screwdriver 6 x 75
# Tip at z = 0, blade up to 75, handle 75..166.
HANDLE = [(78, 6.2), (79, 8.6), (80, 9.8), (84, 10.0), (88, 9.6), (93, 10.4), (100, 12.8), (108, 14.4), (118, 15.0),
          (138, 15.0), (148, 14.7), (155, 13.9), (160, 12.2), (164, 8.6), (166, 4.0)]


def fluted(z0, z1, inset=0., depth=1.15, n=144):
  z, r = spline(HANDLE, 10).T
  rings = []
  grid = np.linspace(z0, z1, int((z1 - z0) / .9) + 2)
  for q in grid:
    rad = np.interp(q, z, r) - inset
    s = np.interp(q, [94, 104, 142, 156], [0, 1, 1, 0])
    rings.append([(math.cos(TAU * k / n) * R, math.sin(TAU * k / n) * R, q) for k in range(n)
                  for R in [rad - depth * s * max(0., math.cos(6 * TAU * k / n)) ** 2.2]])
  return rings


def screwdriver():
  save('driver_bolster', *loft(fluted(75, 91)), crease=40)
  save('driver_grip', *loft(fluted(91, 150)), crease=40)
  save('driver_cap', *loft(fluted(150, 166)), crease=40)
  blade = revolve([(0, 13), (2.7, 13), (3., 13.6), (3., 68), (3.9, 70), (3.9, 76), (0, 76)])
  put('driver_blade', blade)
  tip = hexagon(6., 12.2, 1.6) + (hexagon(6., .01, 1.6) + hexagon(4.9, .01, 0)).hull() + (hexagon(6., .01, 13.6) + cyl(2.9, .01, 15.2)).hull()
  put('driver_tip', tip, 25)
  z, r = spline(HANDLE, 10).T
  cuts = (75, 80, 92, 104, 116, 140, 154, 166)
  for i, (a, b) in enumerate(zip(cuts, cuts[1:])):
    ring = [(math.cos(TAU * k / 24) * np.interp(q, z, r), math.sin(TAU * k / 24) * np.interp(q, z, r), q)
            for q in (a, b) for k in range(24)]
    save(f'driver/col{i}', *tris(Manifold.hull_points(np.array(ring))))
  put('driver_bit/tip', (hexagon(6., 12., 2.) + hexagon(4.9, .01, 0)).hull())
  put('driver_bit/blade', cyl(3.0, 63, 13, 24))
  ring = revolve([(6.5, 72), (9.2, 72), (9.8, 72.6), (9.8, 77.4), (9.2, 78), (6.5, 78)], 120)
  for k in range(30):  # knurled ratchet collar
    ring -= Manifold.cube([1.2, 1.2, 4.6], True).rotate([0, 0, 45]).translate([10.1, 0, 75]).rotate([0, 0, 12 * k])
  put('driver_ratchet', ring, 30)


# ---------------------------------------------------------------- ISO 4762 M8 x 25 cap screw
# Underside of the head at z = 0, head up to 8, thread down to -25.
def bolt():
  n, p = 96, 1.25
  head = revolve([(0, 0), (6.5, 0), (6.5, 7.4), (6.2, 7.8), (5.7, 8), (0, 8)], 160)
  V, F = tris(head)
  a = np.arctan2(V[:, 1], V[:, 0])
  r = np.hypot(V[:, 0], V[:, 1])
  k = np.where((r > 6.4) & (V[:, 2] < 7.5), 1 - .012 * (np.arange(len(V)) >= 0) * (np.cos(80 * a) > 0), 1.)
  from manifold3d import Mesh
  head = Manifold(Mesh(np.hstack([V[:, :2] * k[:, None], V[:, 2:]]).astype(np.float32), F.astype(np.uint32)))
  socket = hexagon(6.1, 6, 4.0) + (hexagon(6.1, .01, 7.5) + cyl(4.0, .01, 8.02)).hull() + cyl(3.0, 1.2, 2.81, r2=3.0)
  put('bolt_head', head - socket, 28)
  rings = []
  for z in np.arange(.2, -25.01, -p / 14):
    fade = min(1., (z + 25) / 1.6)
    ring = []
    for i in range(n):
      u = (z / p - i / n) % 1.
      tri = min(1., max(0., abs(u - .5) * 2 * 1.25 - .12))
      ring.append((math.cos(TAU * i / n) * (3.32 + .66 * tri) * (.86 + .14 * fade),
                   math.sin(TAU * i / n) * (3.32 + .66 * tri) * (.86 + .14 * fade), z))
    rings.append(ring[::-1])
  save('bolt_thread', *loft(rings), crease=40)
  washer = revolve([(4.3, 0), (8, 0), (8, 1.3), (7.7, 1.6), (4.6, 1.6), (4.3, 1.3)])
  put('washer', washer)
  small = revolve([(0, 0), (4.25, 0), (4.25, 4.6), (4.0, 5), (0, 5)], 64) - hexagon(4, 4, 2.2)
  put('m5_head', small, 28)


# ---------------------------------------------------------------- stations
def stations():
  plate = block(430, 180, 12, 10, 1.2)
  for x in (-195, -22, 22, 195):
    for y in (-75, 75):
      plate -= cyl(3.4, 20, -2).translate([x, y, 0]) + cyl(5.5, 8, 6.4).translate([x, y, 0])
  put('plate', plate, 28)

  # screwdriver rack: a turned aluminium column with a funnel
  col = revolve([(17, 0), (17, 4), (13, 8), (10, 12), (10, 56), (13, 66), (13.5, 79.5), (12.9, 80.5), (8.7, 80.5),
                 (4.6, 60.5), (4.6, 0)])
  put('rack', col, 28)
  # bolt block, with a chamfered threaded hole and two mounting screws' counterbores
  b = block(84, 64, 34, 5, 1.2) - cyl(4.1, 60, -5) - cyl(4.1, 1.2, 32.9, r2=5.2)
  for x in (-33, 33):
    for y in (-23, 23):
      b -= cyl(4.8, 10, 28).translate([x, y, 0])
  put('bolt_block', b, 28)
  # guide ring above the bolt on three slender legs: leads the driver's tip into the socket
  ring = revolve([(4.0, 0), (9, 0), (15, 12), (15, 24), (14.3, 24.8), (13.2, 24.8), (4.0, 6.0)])
  put('guide', ring, 28)
  leg = cyl(2.2, 30, 0, 40) + cyl(4.4, 2.4, 0, 48)
  put('guide_leg', leg, 28)
  foot = revolve([(10.2, 0), (21, 0), (21, 1.6), (20.4, 2.2), (10.2, 2.2)])
  put('guide_foot', foot, 28)

  # V cradle for the cutters' head: two cheeks, guiding the pivot disc in x
  def cheek(top, low, height, pocket):
    prof = [(9.0, 0), (22, 0), (22, height - 1.5), (20.5, height), (17.5, height), (9.0, low), (9.0, top)]
    prof = prof if not pocket else [(5.2, 0), (22, 0), (22, height - 1.5), (20.5, height), (17.5, height), (9.0, low), (8.1, 16)]
    c = CrossSection([[(x, z) for x, z in prof]])
    return c.extrude(20).translate([0, 0, -10]).rotate([90, 0, 0])
  for name, pocket in (('cradle', True), ('wire_v', False)):
    c = cheek(2, 22, 31, pocket)
    put(name, c + c.mirror([1, 0, 0]), 28)
  def wall(inside):
    w = CrossSection([[(inside, 0), (inside + 10, 0), (inside + 10, 21), (inside + 9, 22), (inside + 8, 22), (inside, 14)]])
    w = w.extrude(26).translate([0, 0, -13]).rotate([90, 0, 0]).rotate([0, 0, 90])
    return w + w.mirror([0, 1, 0])
  put('cradle_sides', wall(5.3), 28)
  put('wire_sides', wall(1000 * WIRE_GUIDE_HALF_GAP) - Manifold.cube([8, 80, 60], True).translate([0, 0, 30]), 28)
  put('cradle_floor', block(64, 34, 8, 4, .8), 28)
  # wire station: terminal posts
  post = block(16, 12, 40, 2.5, .8) - cyl(1.1, 30, -15, 32).rotate([90, 0, 0]).translate([0, 0, 33])
  put('post', post, 28)
  knob = revolve([(0, 0), (3.2, 0), (3.2, 2), (5.2, 2.4), (5.2, 7), (4.6, 7.8), (0, 7.8)], 60)
  for k in range(18):
    knob -= cyl(.55, 10, 2, 12).translate([5.3 * math.cos(TAU * k / 18), 5.3 * math.sin(TAU * k / 18), 0])
  put('post_knob', knob, 28)
  put('post_bar', block(16, 22, 16, 2, .6).translate([0, 0, -1]), 28)
  r = block(62, 34, 100, 3, 1)
  for s in (-1, 1):  # slots, as in machined risers
    r -= block(30, 60, 62, 8, .3).translate([0, 0, 18]) if s > 0 else Manifold()
  put('riser', r, 28)


if __name__ == '__main__':
  (OUT / 'driver').mkdir(parents=True, exist_ok=True)
  (OUT / 'driver_bit').mkdir(parents=True, exist_ok=True)
  pliers()
  screwdriver()
  bolt()
  stations()
