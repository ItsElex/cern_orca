"""Split a hollow mesh into convex pieces and prove the holes stayed open.

uv run --no-project --python 3.11 --with coacd --with trimesh --with scipy --with rtree
  --with networkx --with pillow python split.py part.obj out_folder     (mesh in metres)
"""
import os
import sys

import coacd
import numpy as np
import trimesh


def inside(hull, p):
  d = np.sum(hull.face_normals * hull.triangles[:, 0], axis=1)
  return np.all(p @ hull.face_normals.T <= d + 1e-9, axis=1)


def filled_fraction(mesh, hulls, n=20000, clearance=.0005):
  """Share of the part's empty space that the pieces wrongly fill."""
  p = np.random.default_rng(0).uniform(*mesh.bounds, (n, 3))
  p = p[inside(mesh.convex_hull, p)]
  p = p[~mesh.contains(p)]
  if len(p):
    p = p[np.abs(trimesh.proximity.signed_distance(mesh, p)) > clearance]
  if len(p) < 20:
    return 0.  # no empty space worth speaking of
  return float(np.mean(np.any([inside(h, p) for h in hulls], axis=0)))


def split(path, out, threshold=.02, max_hulls=32):
  mesh = trimesh.load(path, force='mesh')
  if not mesh.is_watertight:
    raise ValueError('mesh is not watertight: inside and outside cannot be told apart')
  if mesh.extents.max() > 1:
    raise ValueError('mesh is over 1 m: it must be in metres')
  if os.path.isdir(out) and os.listdir(out):
    raise ValueError(f'{out} is not empty')
  coacd.set_log_level('error')
  parts = coacd.run_coacd(coacd.Mesh(mesh.vertices, mesh.faces), threshold=threshold,
                          max_convex_hull=max_hulls, seed=0)
  hulls = [trimesh.Trimesh(v, f).convex_hull for v, f in parts]
  bad = filled_fraction(mesh, hulls)
  if bad > .02:
    raise ValueError(f'{bad:.0%} of the empty space is filled in: '
                     'lower the threshold or raise the piece limit')
  os.makedirs(out, exist_ok=True)
  for i, h in enumerate(hulls):
    h.export(os.path.join(out, f'piece{i:02d}.obj'))
  return len(hulls), bad


if __name__ == '__main__':
  try:
    n, bad = split(sys.argv[1], sys.argv[2])
  except ValueError as e:
    raise SystemExit(f'error: {e}')
  print(f'{n} pieces, {bad:.1%} of empty space filled -> {os.path.abspath(sys.argv[2])}')
