"""Generate high-quality sculpted D-carabiner and machined rail stand meshes (meshes/*.obj in metres).

Run via:
  uv run --offline --no-project --isolated --python 3.11 --with trimesh --with manifold3d --with scipy python -m fabrication.make_carabiner_models
"""
from __future__ import annotations

import math
from pathlib import Path
import manifold3d as mf
from manifold3d import CrossSection, Manifold
import numpy as np

from fabrication.make_models import block, cyl, loft, put, revolve, save, spline, tris

TAU = 2.0 * math.pi

# Exact geometry matching carabiner_workshop.py (in mm)
HINGE = np.array([20.5, 0.0, -25.0])
NOSE = np.array([24.5, 0.0, 26.0])
FRAME_CTRL = np.array([
    HINGE,
    [12.0, 0.0, -39.0],
    [1.0, 0.0, -43.0],
    [-13.0, 0.0, -39.0],
    [-24.5, 0.0, -25.0],
    [-24.5, 0.0, 21.0],
    [-17.0, 0.0, 36.0],
    [1.0, 0.0, 43.0],
    [16.0, 0.0, 38.0],
    NOSE,
])
RAIL_HEIGHT = 176.0
RAIL_HALF_LENGTH = 95.0
BAR_RADIUS = 4.0


def build_carabiner_frame() -> None:
  """Forged I-beam D-carabiner frame with recessed side flutes, hinge clevis, and keylock nose."""
  # Smooth high-res spline through the 2D (x, z) frame control points
  xz = spline(FRAME_CTRL[:, [0, 2]], 14)
  tang = np.gradient(xz, axis=0)
  tang /= np.linalg.norm(tang, axis=1, keepdims=True)
  # Inward/outward normal in (x, z)
  norm = np.column_stack([tang[:, 1], -tang[:, 0]])

  n_prof = 40
  rings = []
  n_pts = len(xz)
  for idx, ((px, pz), (nx, nz)) in enumerate(zip(xz, norm)):
    s = idx / (n_pts - 1)
    # Taper gently near hinge (s~0) and nose (s~1); bold forged I-beam along spine & baskets
    end_fade = math.sin(math.pi * min(max((s - 0.04) / 0.92, 0.0), 1.0)) ** 0.45
    rx = 4.15 + 0.55 * end_fade   # in-plane half-width (radial)
    ry = 3.95 + 0.15 * end_fade   # out-of-plane half-thickness (Y)
    flute_depth = 1.05 * end_fade  # authentic forged I-beam side recess!
    ring = []
    for k in range(n_prof):
      u = TAU * k / n_prof
      cu, su = math.cos(u), math.sin(u)
      # Rounded rectangle / I-beam cross-section:
      # cu = radial (in-plane), su = out-of-plane (Y)
      e = 0.78
      lx = (abs(cu) ** e) * math.copysign(1.0, cu) * rx
      ly = (abs(su) ** e) * math.copysign(1.0, su) * ry
      # Pinch Y smoothly near cu = 0 (center of the I-beam web!)
      web = math.exp(-((cu / 0.42) ** 2))
      ly -= math.copysign(flute_depth * web * (abs(su) ** 0.7), su)
      ring.append((px + lx * nx, ly, pz + lx * nz))
    rings.append(ring[::-1])

  V, F = loft(rings)
  # Convert lofted frame to Manifold so we can boolean-cut the hinge clevis slot & keylock nose notch!
  frame_m = Manifold(mf.Mesh(V.astype(np.float32), F.astype(np.uint32)))

  # Add sculpted hinge clevis boss at HINGE and cut central 4.6 mm slot for the gate tang
  gate_vec = NOSE - HINGE
  gate_len = float(np.linalg.norm(gate_vec))
  gate_ang_deg = math.degrees(math.atan2(gate_vec[0], gate_vec[2]))

  clevis = cyl(4.6, 8.2, -4.1, n=48).rotate([90.0, 0.0, 0.0]).translate(HINGE.tolist())
  clevis_slot = (
      Manifold.cube([12.0, 4.4, 16.0], True)
      .rotate([0.0, gate_ang_deg, 0.0])
      .translate((HINGE + np.array([0.0, 0.0, 3.5])).tolist())
  )
  # Keylock nose shroud & bevel at NOSE
  nose_boss = cyl(4.5, 8.0, -4.0, n=48).rotate([90.0, 0.0, 0.0]).translate(NOSE.tolist())
  nose_notch = (
      Manifold.cube([6.5, 4.8, 7.0], True)
      .rotate([0.0, gate_ang_deg, 0.0])
      .translate((NOSE - np.array([0.5, 0.0, 3.2])).tolist())
  )
  frame_m = (frame_m + clevis + nose_boss) - clevis_slot - nose_notch
  put('carabiner_frame', frame_m, crease=38.0)

  # --- Machined Straight Gate (origin at HINGE, extending along NOSE - HINGE!) ---
  # Build vertically along +Z from z = 0 to z = gate_len, then tilt by gate_ang_deg about Y!
  barrel = revolve(
      [
          (0.0, 4.5),
          (3.2, 4.5),
          (4.1, 6.2),
          (4.1, gate_len - 5.5),
          (3.4, gate_len - 3.0),
          (2.4, gate_len - 0.5),
          (0.0, gate_len - 0.5),
      ],
      n=72,
  )
  # Fine machined grip grooves along the upper half of the gate barrel
  for z_g in np.linspace(16.0, gate_len - 10.0, 10):
    groove = revolve([(3.65, z_g - 0.55), (4.5, z_g - 0.55), (4.5, z_g + 0.55), (3.65, z_g + 0.55)], n=64)
    barrel -= groove
  # Hinge tang fitting cleanly inside the frame's 4.4 mm clevis slot
  tang_m = (
      cyl(4.0, 4.0, -2.0, n=48).rotate([90.0, 0.0, 0.0])
      + Manifold.cube([6.4, 4.0, 7.5], True).translate([0.0, 0.0, 3.5])
  )
  # Keylock nose tongue at top of gate
  tip_m = Manifold.cube([4.2, 4.0, 6.5], True).translate([0.0, 0.0, gate_len - 2.0])
  gate_m = (barrel + tang_m + tip_m).rotate([0.0, gate_ang_deg, 0.0])
  put('carabiner_gate', gate_m, crease=32.0)

  # --- Stainless Pivot Rivet Pin (at HINGE) ---
  pin = revolve(
      [(0.0, -4.3), (1.6, -4.3), (2.1, -3.8), (2.1, 3.8), (1.6, 4.3), (0.0, 4.3)], n=48
  ).rotate([90.0, 0.0, 0.0])
  put('carabiner_pin', pin, crease=28.0)


def build_rail_stand() -> None:
  """Machined dark-anodized rail stand with tapered posts, stainless bar, and brass collars."""
  # Base plate: centered at z = -RAIL_HEIGHT (thickness 12 mm -> z in [-151, -139])
  base_w, base_l, base_h = 72.0, 2.0 * (RAIL_HALF_LENGTH + 12.0), 12.0
  base = block(base_w, base_l, base_h, r=6.0, c=1.2)
  for sx in (-25.0, 25.0):
    for sy in (-(RAIL_HALF_LENGTH + 2.0), RAIL_HALF_LENGTH + 2.0):
      base -= cyl(2.6, 16.0, -2.0, n=32).translate([sx, sy, 0.0]) + cyl(4.6, 6.0, 7.2, n=32).translate([sx, sy, 0.0])
  put('carabiner_stand_base', base.translate([0.0, 0.0, -RAIL_HEIGHT]), crease=28.0)

  # Sleek tapered upright pillar (origin at (0, 0, 0) = rail axis, going down to base top z = -RAIL_HEIGHT + 12)
  post_h = RAIL_HEIGHT - base_h  # 139 mm
  # Loft from wide 24x16 mm foot at bottom to 18x14 mm rounded boss at rail axis
  p_bot = block(24.0, 16.0, 0.2, r=3.5, c=0.05).translate([0.0, 0.0, -post_h])
  p_top = block(18.0, 14.0, 0.2, r=4.0, c=0.05).translate([0.0, 0.0, 7.0])
  post = (p_bot + p_top).hull()
  # Weight-saving arch cutout along Y (front-to-back)
  arch = block(8.0, 30.0, 82.0, r=3.5, c=0.1).translate([0.0, 0.0, -post_h + 22.0])
  post -= arch
  # Through-bore for the stainless rail
  post -= cyl(BAR_RADIUS + 0.1, 24.0, -12.0, n=48).rotate([90.0, 0.0, 0.0])
  put('carabiner_stand_post', post, crease=28.0)

  # Brushed stainless steel crossbar (along Y from -RAIL_HALF_LENGTH-8 to +RAIL_HALF_LENGTH+8)
  bar = cyl(BAR_RADIUS, 2.0 * (RAIL_HALF_LENGTH + 8.0), -(RAIL_HALF_LENGTH + 8.0), n=64).rotate([90.0, 0.0, 0.0])
  put('carabiner_rail_bar', bar, crease=28.0)

  # Brass end-stop collar (at y = 0, length 8 mm)
  collar = revolve(
      [(BAR_RADIUS, -4.0), (9.5, -4.0), (10.2, -3.2), (10.2, 3.2), (9.5, 4.0), (BAR_RADIUS, 4.0)], n=64
  ).rotate([90.0, 0.0, 0.0])
  put('carabiner_rail_collar', collar, crease=28.0)


if __name__ == '__main__':
  build_carabiner_frame()
  build_rail_stand()
