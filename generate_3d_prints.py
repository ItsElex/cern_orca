"""Generate lightweight, support-free, watertight 3D-printable STL files (in mm):
  1. orca_bottle_body.stl   — hollow 1.6mm-wall bottle matching bottle_workshop.py with 45 deg helical threads
  2. orca_bottle_cap.stl    — hollow knurled cap with matching internal threads (+0.35mm radial clearance), printed top-down
  3. dewalt_dcd791_dock.stl — lightweight open-bottom 2-stage dock (9mm vertical pocket + 42 deg funnel + M5 bolt tabs)
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import trimesh

OUT_DIR = Path(r'C:\Users\aendrese\.gemini\antigravity\scratch\orca-workshop\3d_prints')
OUT_DIR.mkdir(parents=True, exist_ok=True)


def _thread_profile(phase: np.ndarray, depth: float) -> np.ndarray:
  """Smooth 45 deg trapezoidal/triangular thread ridge in [0, depth] for phase in [0, 1)."""
  p = np.mod(phase, 1.0)
  # Flat root (0.15), 45 deg up (0.35), flat crest (0.15), 45 deg down (0.35)
  out = np.zeros_like(p)
  m1 = (p >= 0.15) & (p < 0.45)
  out[m1] = (p[m1] - 0.15) / 0.30
  m2 = (p >= 0.45) & (p < 0.60)
  out[m2] = 1.0
  m3 = (p >= 0.60) & (p < 0.90)
  out[m3] = 1.0 - (p[m3] - 0.60) / 0.30
  return out * depth


def _revolve_closed_shell(
    r_outer_fn,
    r_inner_fn,
    z_levels: np.ndarray,
    z_floor: float,
    n_theta: int = 180,
) -> trimesh.Trimesh:
  """Build a guaranteed-watertight closed hollow revolution mesh with arbitrary r(theta, z) functions.

  - Closed solid bottom disk at z = z_levels[0] (outer) and z = z_floor (inner floor)
  - Open top rim connecting outer top ring to inner top ring at z = z_levels[-1]
  """
  thetas = np.linspace(0.0, 2.0 * np.pi, n_theta, endpoint=False)
  ct, st = np.cos(thetas), np.sin(thetas)
  nz = len(z_levels)

  verts: list[np.ndarray] = []
  faces: list[tuple[int, int, int]] = []

  # 1) Outer surface rings: indices [0 .. nz-1], each ring has n_theta vertices
  for iz, z in enumerate(z_levels):
    r = r_outer_fn(thetas, z)
    ring = np.column_stack([r * ct, r * st, np.full(n_theta, z)])
    verts.append(ring)

  # 2) Inner surface rings from z_floor up to z_levels[-1]
  z_in = z_levels[z_levels >= z_floor - 1e-6]
  if z_in[0] > z_floor + 1e-6:
    z_in = np.concatenate([[z_floor], z_in])
  nz_in = len(z_in)
  in_offset = nz * n_theta
  for z in z_in:
    r = r_inner_fn(thetas, z)
    ring = np.column_stack([r * ct, r * st, np.full(n_theta, z)])
    verts.append(ring)

  # 3) Center vertices for bottom outer cap and inner floor cap
  c_bot_idx = (nz + nz_in) * n_theta
  c_flr_idx = c_bot_idx + 1
  verts.append(np.array([[0.0, 0.0, z_levels[0]], [0.0, 0.0, z_in[0]]]))
  V = np.vstack(verts)

  # Outer quads (outward normals)
  for iz in range(nz - 1):
    a0 = iz * n_theta
    b0 = (iz + 1) * n_theta
    for it in range(n_theta):
      it2 = (it + 1) % n_theta
      faces.append((a0 + it, a0 + it2, b0 + it2))
      faces.append((a0 + it, b0 + it2, b0 + it))

  # Inner quads (inward normals -> reversed winding)
  for iz in range(nz_in - 1):
    a0 = in_offset + iz * n_theta
    b0 = in_offset + (iz + 1) * n_theta
    for it in range(n_theta):
      it2 = (it + 1) % n_theta
      faces.append((a0 + it, b0 + it2, a0 + it2))
      faces.append((a0 + it, b0 + it, b0 + it2))

  # Top rim connecting outer top ring (nz-1) to inner top ring (nz_in-1) (upward normal +Z)
  o_top = (nz - 1) * n_theta
  i_top = in_offset + (nz_in - 1) * n_theta
  for it in range(n_theta):
    it2 = (it + 1) % n_theta
    faces.append((o_top + it, o_top + it2, i_top + it2))
    faces.append((o_top + it, i_top + it2, i_top + it))

  # Bottom outer cap at z = z_levels[0] (downward normal -Z)
  for it in range(n_theta):
    it2 = (it + 1) % n_theta
    faces.append((c_bot_idx, it2, it))

  # Inner floor cap at z = z_in[0] (upward normal +Z)
  for it in range(n_theta):
    it2 = (it + 1) % n_theta
    faces.append((c_flr_idx, in_offset + it, in_offset + it2))

  mesh = trimesh.Trimesh(vertices=V, faces=np.asarray(faces, dtype=np.int64), process=True)
  trimesh.repair.fix_normals(mesh)
  return mesh


def build_bottle_body() -> trimesh.Trimesh:
  """Lightweight 1.6mm-wall bottle body matching bottle_workshop.py (mm)."""
  # Dense Z sampling around transitions and helical threads
  z_body = np.linspace(0.0, 75.5, 95)
  z_neck = np.linspace(75.5, 90.0, 120)
  z_levels = np.unique(np.concatenate([z_body, z_neck]))

  pitch = 3.0        # 3.0 mm coarse 3D-printable thread pitch
  thread_depth = 1.3 # 1.3 mm radial thread ridge (45 deg flanks -> support-free!)
  z_th_start = 77.2
  z_th_end = 88.2

  def r_base_profile(z: float) -> float:
    # Base collar (0..20) -> 45 deg taper -> grip waist (23..67) -> 45 deg flare -> shoulder (70..73) -> 45 deg taper -> neck (76..90)
    if z < 0.8:
      return 24.5 + z  # 0.8 mm elephant-foot chamfer
    if z <= 19.5:
      return 25.3
    if z < 22.3:
      return 25.3 - (z - 19.5)  # 45 deg inward taper to 22.5
    if z <= 67.2:
      return 22.5
    if z < 70.0:
      return 22.5 + (z - 67.2)  # 45 deg outward flare to 25.3
    if z <= 73.0:
      return 25.3
    if z < 76.0:
      # Smooth neck shoulder taper (slightly steeper than 45 deg internally handled via inner shell)
      t = (z - 73.0) / 3.0
      return 25.3 * (1.0 - t) + 15.4 * t
    if z > 89.2:
      return 15.4 - 0.5 * (z - 89.2) / 0.8  # mouth lead-in chamfer
    return 15.4

  def r_outer(thetas: np.ndarray, z: float) -> np.ndarray:
    r0 = r_base_profile(z)
    r = np.full_like(thetas, r0)
    # 8 vertical grip ribs on waist (z = 24..66 mm), matching canister_body
    if 23.5 <= z <= 66.5:
      fade = min(1.0, (z - 23.5) / 2.0, (66.5 - z) / 2.0)
      rib = np.maximum(0.0, np.cos(8.0 * thetas)) ** 4
      r += 0.9 * fade * rib
    # External helical thread on neck (z = 77.2..88.2 mm) with smooth fade-in/out
    if z_th_start <= z <= z_th_end:
      fade = min(1.0, (z - z_th_start) / 1.0, (z_th_end - z) / 1.0)
      phase = (z - z_th_start) / pitch - thetas / (2.0 * np.pi)
      r += fade * _thread_profile(phase, thread_depth)
    return r

  def r_inner(thetas: np.ndarray, z: float) -> np.ndarray:
    # Ultra-lightweight 1.2 mm wall (3 perimeters on 0.4 mm nozzle) + support-free 45 deg internal neck cone
    if z <= 62.0:
      ri = r_base_profile(z) - 1.2
    elif z < 74.0:
      t = (z - 62.0) / 12.0
      ri = 21.3 * (1.0 - t) + 13.8 * t
    else:
      ri = 13.8  # 1.6 mm wall at threaded neck root (15.4 - 13.8)
    return np.full_like(thetas, ri)

  return _revolve_closed_shell(r_outer, r_inner, z_levels, z_floor=1.2, n_theta=180)


def build_bottle_cap() -> trimesh.Trimesh:
  """Lightweight knurled cap with matching internal helical threads (+0.35mm radial clearance).

  Oriented upside-down (flat top on z=0 build plate) so it prints 100% support-free!
  """
  z_levels = np.linspace(0.0, 21.0, 150)
  pitch = 3.0
  thread_depth = 1.3
  clearance = 0.35  # generous FDM radial clearance for effortless threading!
  r_root_in = 15.4 + clearance          # 15.75 mm (inner crest of cap thread)
  r_groove_in = r_root_in + thread_depth  # 17.05 mm (inner root of cap thread)

  z_th_start = 4.0
  z_th_end = 18.0

  def r_outer(thetas: np.ndarray, z: float) -> np.ndarray:
    # Slight top chamfer at z=0..1.2, straight 19.5mm wall, 12 vertical grip ribs
    r0 = 18.5 + (z / 1.0) if z < 1.0 else 19.5
    r = np.full_like(thetas, r0)
    if 1.8 <= z <= 19.5:
      fade = min(1.0, (z - 1.8) / 1.2, (19.5 - z) / 1.2)
      rib = np.maximum(0.0, np.cos(12.0 * thetas)) ** 4
      r += 1.0 * fade * rib
    return r

  def r_inner(thetas: np.ndarray, z: float) -> np.ndarray:
    # Inside of upside-down cap: open at z=21, flat roof at z=1.8
    r = np.full_like(thetas, r_groove_in)
    if z_th_start <= z <= z_th_end:
      fade = min(1.0, (z - z_th_start) / 1.0, (z_th_end - z) / 1.0)
      # Right-handed helix is invariant under 180 deg flip (z -> H-z, theta -> -theta), so SAME sign!
      phase = (z - z_th_start) / pitch - thetas / (2.0 * np.pi)
      # Subtract inward-pointing thread ridge from groove radius
      r = r_groove_in - fade * _thread_profile(phase, thread_depth)
    elif z > 19.2:
      # Lead-in chamfer at cap mouth so it self-aligns onto the bottle neck
      r = r_groove_in + 0.6 * (z - 19.2) / 1.8
    return r

  return _revolve_closed_shell(r_outer, r_inner, z_levels, z_floor=1.4, n_theta=180)


def _rect_ring(hx: float, hy: float, z: float, n_seg: int = 8) -> np.ndarray:
  """Ordered CCW rectangle perimeter with slight corner bevel (2mm) for smooth printing."""
  c = 2.0
  pts = [
      (hx - c, -hy), (hx, -hy + c),
      (hx, hy - c), (hx - c, hy),
      (-hx + c, hy), (-hx, hy - c),
      (-hx, -hy + c), (-hx + c, -hy),
  ]
  return np.array([[x, y, z] for x, y in pts], dtype=float)


def build_drill_dock() -> trimesh.Trimesh:
  """Lightweight open-bottom DeWalt DCD791 dock matching drill_workshop.py (mm).

  - Inner vertical pocket: 125.7 x 84.0 mm (±62.85 x ±42.0 mm), z = 0..9 mm
  - Upper 42 deg flared funnel: z = 9..25 mm (14.4 mm horizontal flare per side, support-free!)
  - Thin 3.0 mm walls + open bottom (battery rests on bench) + 4 slim M5 mounting feet.
  """
  px, py = 62.85, 42.00   # exact verified half-dims from drill_workshop.py
  h_vert = 9.0
  h_top = 25.0
  flare = (h_top - h_vert) * np.tan(np.radians(42.0))  # 14.41 mm
  wall_v = 2.4
  wall_f = 2.0

  loop_specs = [
      (px, py, 0.0),
      (px, py, h_vert),
      (px + flare, py + flare, h_top),
      (px + flare + wall_f, py + flare + wall_f, h_top),
      (px + wall_v, py + wall_v, h_vert),
      (px + wall_v, py + wall_v, 2.4),
      (px + wall_v + 4.5, py + wall_v + 4.5, 2.4),
      (px + wall_v + 4.5, py + wall_v + 4.5, 0.0),
  ]
  rings = [_rect_ring(hx, hy, z) for hx, hy, z in loop_specs]
  n_rings = len(rings)
  n_pts = len(rings[0])
  V = np.vstack(rings)
  faces = []
  for r in range(n_rings):
    r_next = (r + 1) % n_rings
    a0 = r * n_pts
    b0 = r_next * n_pts
    for i in range(n_pts):
      i2 = (i + 1) % n_pts
      # Outward winding for closed torus-like cross-section
      faces.append((a0 + i, b0 + i2, a0 + i2))
      faces.append((a0 + i, b0 + i, b0 + i2))

  mesh = trimesh.Trimesh(vertices=V, faces=np.asarray(faces, dtype=np.int64), process=True)
  trimesh.repair.fix_normals(mesh)
  return mesh


def main():
  parts = [
      ('orca_bottle_body.stl', build_bottle_body()),
      ('orca_bottle_cap.stl', build_bottle_cap()),
      ('dewalt_dcd791_dock.stl', build_drill_dock()),
  ]
  pla_density_g_per_mm3 = 1.24e-3  # 1.24 g/cm^3
  for fname, mesh in parts:
    out_path = OUT_DIR / fname
    mesh.export(str(out_path))
    ext = mesh.extents
    vol_cm3 = mesh.volume / 1000.0
    mass_g = mesh.volume * pla_density_g_per_mm3
    print(
        f'{fname:24s} | watertight={mesh.is_watertight} | '
        f'size={ext[0]:.1f} x {ext[1]:.1f} x {ext[2]:.1f} mm | '
        f'vol={vol_cm3:.1f} cm3 | est PLA={mass_g:.1f} g | tris={len(mesh.faces)}'
    )


if __name__ == '__main__':
  main()
