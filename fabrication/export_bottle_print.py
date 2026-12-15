"""Generate millimeter-scale STL files for the rotary-table bottle demo."""
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile
import sys

from manifold3d import Manifold, Mesh
import numpy as np
import trimesh

from fabrication.export_3d_print import cyl, revolve

LEAD = 6.5
ROOT = 14.25
THREAD_DEPTH = 1.25
SHOULDER = 80.
NECK_H = 8.5
CAP_H = 20.
CLEARANCES = {'standard': .35, 'loose': .50}


def radial_solid(heights, radius):
  """Sample a closed radial boundary about Z in millimeters."""
  n = 144
  angles = np.arange(n) * (2 * np.pi / n)
  r = radius(heights[:, None], angles[None, :])
  shape = (len(heights), n)
  x, y = np.broadcast_to(r * np.cos(angles), shape), np.broadcast_to(r * np.sin(angles), shape)
  points = np.column_stack((x.ravel(), y.ravel(), np.broadcast_to(heights[:, None], shape).ravel()))
  points = np.vstack((points, [0, 0, heights[0]], [0, 0, heights[-1]]))
  ring = np.arange(n)
  nxt = (ring + 1) % n
  lower = np.arange(len(heights) - 1)[:, None] * n
  faces = np.concatenate((
      np.stack((lower + ring, lower + nxt, lower + n + nxt), axis=-1).reshape(-1, 3),
      np.stack((lower + ring, lower + n + nxt, lower + n + ring), axis=-1).reshape(-1, 3),
      np.column_stack((np.full(n, len(points) - 2), nxt, ring)),
      np.column_stack((np.full(n, len(points) - 1), lower[-1] + n + ring, lower[-1] + n + nxt)),
  ))
  result = Manifold(Mesh(points.astype(np.float32), faces.astype(np.uint32)))
  assert result.volume() > 0, result.status()
  return result


def flank(z, angle, half_flat):
  """A truncated trapezoid in a single-start right-hand helix."""
  phase = z - LEAD * angle / (2 * np.pi)
  distance = np.abs((phase + LEAD / 2) % LEAD - LEAD / 2)
  return np.clip(1 - (distance - half_flat) / 1.35, 0, 1)


def male_neck():
  def radius(z, a):
    engagement = np.minimum(np.clip((z - .35) / 1.6, 0, 1),
                            np.clip((NECK_H - .45 - z) / 1.5, 0, 1))
    chamfer = .55 * np.clip(z - (NECK_H - 1), 0, 1)
    return ROOT - chamfer + THREAD_DEPTH * engagement * flank(z, a, .47)

  return radial_solid(np.linspace(-.15, NECK_H, 129), radius)


def bottle(neck):
  body = revolve([
      (0., 0.), (24.7, 0.), (25.3, .6), (25.3, 14.),
      (22.5, 18.), (22.5, 68.), (25.3, 72.), (25.3, 75.),
      (24.3, 76.), (17.3, 79.2), (17.3, SHOULDER),
      (0., SHOULDER),
  ], n=144)
  inside = revolve([
      (0., 2.4), (20.0, 2.4), (20.0, 66.), (12.0, 77.),
      (12.0, 90.), (0., 90.),
  ], n=144)
  return (body + neck.translate([0, 0, SHOULDER])) - inside


def test_neck(neck):
  puck = revolve([(0, 0), (19, 0), (20, 1), (20, 4), (0, 4)], n=144)
  return (puck + neck.translate([0, 0, 4.])) - cyl(12., 16., -1., n=144)


def guide_cup():
  """Self-centering 14 mm bottle guide cup (prints upright, zero supports).

  Pocket ID = 51.9 mm (0.65 mm radial clearance on the 50.6 mm bottle base).
  Flared 45-deg rim opens to 63 mm to catch +/-5.5 mm set-down error while
  staying completely below the ORCA hand's 18..68 mm finger wrap zone.
  """
  outer = revolve([
      (0., 0.), (33.7, 0.), (34.5, 0.8), (34.5, 13.2),
      (33.7, 14.0), (31.5, 14.0), (25.95, 8.5), (25.95, 2.5),
      (0., 2.5),
  ], n=144)
  # Three M4 counterbored mounting holes on a 32 mm bolt circle (or use VHB tape on the flat base).
  holes = Manifold()
  for k in range(3):
    a = 2.0 * np.pi * k / 3.0
    hx, hy = 16.0 * np.cos(a), 16.0 * np.sin(a)
    holes += cyl(2.2, 6.0, -1.0, n=32).translate([hx, hy, 0.0])
  return outer - holes


def cap_shell(clearance):
  def outside(z, a):
    edge = np.clip(np.minimum(z, CAP_H - z) / 1.0, 0, 1)
    return 18.9 + .6 * edge - .55 * edge * (.5 - .5 * np.cos(20 * a))**2

  def cavity_radius(z, a):
    thread = ROOT + clearance + THREAD_DEPTH * flank(z, a, .47 + .28)
    # A wide lead-in aligns the neck before either thread flank touches.
    lead_in = (ROOT + THREAD_DEPTH + clearance + .50
               - (THREAD_DEPTH + .50) * np.clip(z / 1.65, 0, 1))
    # The roof is above the neck and well away from the moving thread.
    roof = np.clip((z-14.)/3.5, 0, 1) * 3.5
    return np.maximum(thread, lead_in) - roof

  outside_shape = radial_solid(np.linspace(0., CAP_H, 41), outside)
  cavity = radial_solid(np.linspace(-.4, 17.5, 241), cavity_radius)
  return outside_shape - cavity


def stl(path, shape):
  mesh = shape.to_mesh()
  result = trimesh.Trimesh(vertices=mesh.vert_properties[:, :3], faces=mesh.tri_verts)
  assert result.is_volume and len(result.split()) == 1, path
  result.export(path)
  reloaded = trimesh.load_mesh(path)
  assert reloaded.is_volume and len(reloaded.split()) == 1, path
  print(path.name, np.round(reloaded.extents, 2), round(reloaded.volume / 1000, 2), 'cm^3', flush=True)


def check_thread(neck, cap):
  male = test_neck(neck)
  overlaps = []
  for lift in np.linspace(0., NECK_H+.5, 37):
    moving = cap.rotate([0, 0, 360 * lift / LEAD]).translate([0, 0, 4 + lift])
    overlaps.append((male ^ moving).volume())
  assert max(overlaps) < .02, f'Screw path interference: {max(overlaps):.3f} mm^3'
  wrong_phase = cap.rotate([0, 0, 180.]).translate([0, 0, 4.])
  assert (male ^ wrong_phase).volume() > 3., 'Thread has no engagement'
  print(f'Checked 37 aligned screw poses, worst CAD interference {max(overlaps):.4f} mm^3', flush=True)


GUIDE = """# ORCA bottle print kit

The print files use millimeters. Import at 100% scale.

1. Print 03_test_neck.stl and 02_cap_standard.stl first. The cap model is already oriented with its closed face on the build plate. The test neck and bottle print upright.
2. Let them cool. Try threading the cap onto the test neck by hand. Lift off once the thread clears, then try placing it back on with light fingertip pressure. If it binds, clear any print debris and try 02b_cap_loose.stl. Both caps work with the same bottle and test neck.
3. Print 01_bottle_body.stl once you have a cap that starts and turns freely. A 0.16 or 0.20 mm layer height is a reasonable starting point for the thread coupon. Check the shoulder and thread overhangs in your slicer.
4. Add a contrasting mark to the cap so the audience can see its rotation. Teach the pickup and thread-seating poses with the printed parts.

The bottle is hollow and has a 45 mm grip section. The cap is approximately 39 mm across and 20 mm tall. The custom right-hand thread has a 6.5 mm lead. Standard clearance is 0.35 mm radially and loose clearance is 0.50 mm. The two sets of mating surfaces were checked along an aligned screw path in CAD. Printed fit, hand grasp, and thread starting under misalignment still need bench checks.

The bottle is a manipulation prop for dry use.
"""


def main(folder):
  folder.mkdir(parents=True, exist_ok=True)
  neck = male_neck()
  stl(folder / '01_bottle_body.stl', bottle(neck))
  stl(folder / '03_test_neck.stl', test_neck(neck))
  stl(folder / '04_bottle_guide_cup.stl', guide_cup())
  for (fit, clearance), filename in zip(CLEARANCES.items(),
                                        ('02_cap_standard.stl', '02b_cap_loose.stl'), strict=True):
    shell = cap_shell(clearance)
    print(f'{fit} fit', flush=True)
    check_thread(neck, shell)
    stl(folder / filename, shell.rotate([180, 0, 0]).translate([0, 0, CAP_H]))
  guide = folder / 'PRINT_GUIDE.md'
  guide.write_text(GUIDE, encoding='utf-8')
  archive = folder / 'ORCA bottle print kit.zip'
  with ZipFile(archive, 'w', ZIP_DEFLATED) as package:
    for path in sorted(folder.glob('*.stl')):
      package.write(path, path.name)
    package.write(guide, guide.name)
  with ZipFile(archive) as package:
    assert package.testzip() is None and len(package.namelist()) == 6
  print(archive)


if __name__ == '__main__':
  main(Path(sys.argv[1]))

