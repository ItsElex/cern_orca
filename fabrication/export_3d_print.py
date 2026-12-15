"""Generate two independent, fast-printing Task Mini-Plates (1 unit = 1 mm)
AND matching MuJoCo visual meshes (.obj in metres).

Each task sits on its own lightweight 4.5 mm dogbone mini-plate so the tool-to-objective
vector and yaw are permanently hard-locked in one rigid print!
  - Plate 1 (Screwdriver + M8 Bolt): 01_screw_task_plate.stl + 02_bolt_funnel.stl
  - Plate 2 (Wire Shear + Plier Funnel): 03_cut_task_plate_and_stems.stl + 04_plier_funnel_cup.stl
    + 05_wire_y_clamp_head.stl + 06_wire_knobs_m4_x2.stl
  - Plus 07_tslot_keys_and_plate_spacer.stl (aligns both mini-plates in the Y=+54.2 mm T-slot)

Run via:
  uv run --offline --no-project --isolated --python 3.11 --with trimesh --with manifold3d --with scipy python -m fabrication.export_3d_print
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import manifold3d as mf
from manifold3d import CrossSection, Manifold
import numpy as np
import trimesh

HERE = Path(__file__).resolve().parent
OUT = HERE / 'print_stl'
MESH_DIR = HERE.parent / 'meshes'
TAU = 2.0 * math.pi

import config as cfg

# Physical bench 14 mm T-slot groove Y-centres on cobot_station_visual.obj:
TSLOT_Y_RACK_M = 0.1042   # groove 6 in front of UR5 base
TSLOT_Y_MAIN_M = 0.0542   # groove 5 in front of UR5 base

H_RACK = 1000.0 * cfg.FIXTURE_HEIGHT   # 92.5 mm above bench
H_BOLT = 1000.0 * cfg.BLOCK_TOP        # 46.0 mm above bench
BASE_THICK = 4.5                       # slim, stiff 4.5 mm mini-plate thickness


def rounded_rect(x: float, y: float, r: float, n: int = 12) -> CrossSection:
  r = min(r, min(x, y) / 2 - 0.05)
  return CrossSection.square([x - 2 * r, y - 2 * r], True).offset(
      r, mf.JoinType.Round, 2, 4 * n
  )


def block(x: float, y: float, z: float, r: float = 3.5, c: float = 0.5) -> Manifold:
  q = rounded_rect(x, y, r)
  s = rounded_rect(x - 2 * c, y - 2 * c, max(r - c, 0.2))
  thin = 0.01
  lo = s.extrude(thin) + q.extrude(thin).translate([0, 0, c])
  hi = q.extrude(thin).translate([0, 0, z - c - thin]) + s.extrude(thin).translate([0, 0, z - thin])
  return (lo + hi).hull()


def rib(start, end, width):
  """Round-ended bridge between fixture hubs or mounting ears, in mm."""
  pad = Manifold.cylinder(BASE_THICK, width / 2, width / 2, 48)
  return (pad.translate([*start, 0]) + pad.translate([*end, 0])).hull()


def cyl(r: float, h: float, z: float = 0.0, n: int = 64, r2: float | None = None) -> Manifold:
  return Manifold.cylinder(h, r, r if r2 is None else r2, n).translate([0, 0, z])


def hex_prism(af: float, h: float, z: float = 0.0, rot_deg: float = 0.0) -> Manifold:
  r_circ = af / math.sqrt(3.0)
  m = Manifold.cylinder(h, r_circ, r_circ, 6).translate([0, 0, z])
  return m.rotate([0, 0, rot_deg]) if rot_deg else m


def revolve(profile: list[tuple[float, float]], n: int = 84) -> Manifold:
  return Manifold.revolve(CrossSection([profile]), n)


def iso_internal_thread_cutter(
    major_d: float,
    pitch: float,
    z_bot: float,
    z_top: float,
    clearance: float = 0.25,
    n_seg: int = 48,
) -> Manifold:
  """Watertight ISO 68-1 metric internal thread cutter (subtract from solid boss).

  Includes `clearance` radial allowance (default +0.25 mm) for FDM 3D printing so a
  standard steel metric bolt threads in smoothly by hand without binding.
  """
  r_major = major_d / 2.0 + clearance
  # ISO minor diameter = D - 1.08253 * P
  r_minor = (major_d - 1.08253 * pitch) / 2.0 + clearance
  r_core_overlap = max(0.8, r_minor - 0.85)

  # 6-point true 60-deg ISO metric V-thread groove cross-section (r, dz)
  # Base starts at r_minor (+-0.42*P) and tapers at 60-deg included angle to r_major (+-0.10*P),
  # with inner overlap tab into core cylinder for clean boolean union.
  prof = [
      (r_core_overlap, -0.44 * pitch),
      (r_minor, -0.42 * pitch),
      (r_major, -0.10 * pitch),
      (r_major, +0.10 * pitch),
      (r_minor, +0.42 * pitch),
      (r_core_overlap, +0.44 * pitch),
  ]
  n_p = len(prof)

  z_start = z_bot - pitch
  z_end = z_top + pitch
  n_turns = (z_end - z_start) / pitch
  n_steps = max(n_seg, int(math.ceil(n_turns * n_seg)))

  verts: list[list[float]] = []
  faces: list[list[int]] = []
  for i in range(n_steps + 1):
    theta = TAU * (i / n_seg)
    ct, st = math.cos(theta), math.sin(theta)
    zc = z_start + pitch * (i / n_seg)
    for r, dz in prof:
      verts.append([r * ct, r * st, zc + dz])

  # Connect consecutive n_p-vertex rings (consistent half-edge orientation!)
  for i in range(n_steps):
    b0 = n_p * i
    b1 = n_p * (i + 1)
    for k in range(n_p):
      kn = (k + 1) % n_p
      v00, v01 = b0 + k, b0 + kn
      v10, v11 = b1 + k, b1 + kn
      faces.append([v00, v01, v11])
      faces.append([v00, v11, v10])

  # Cap start (fan opposite of ring 0 edges) and end (fan opposite of ring n_steps edges)
  for k in range(1, n_p - 1):
    faces.append([0, k + 1, k])
  e0 = n_p * n_steps
  for k in range(1, n_p - 1):
    faces.append([e0, e0 + k, e0 + k + 1])

  v_arr = np.asarray(verts, dtype=np.float64)
  f_arr = np.asarray(faces, dtype=np.int64)
  tm_helix = trimesh.Trimesh(vertices=v_arr, faces=f_arr, process=False)
  if tm_helix.volume < 0:
    f_arr = f_arr[:, [0, 2, 1]]
  mesh_mf = mf.Mesh(
      vert_properties=np.asarray(v_arr, dtype=np.float32),
      tri_verts=np.asarray(f_arr, dtype=np.uint32),
  )
  helix = Manifold(mesh_mf)
  assert not helix.is_empty(), f'Helix manifold failed: {helix.status()}'
  core = cyl(r_minor - 0.02, z_end - z_start, z_start, n=n_seg + 3)
  chamfer_top = cyl(r_minor - 0.02, 1.6, z_top - 1.2, n=n_seg + 3, r2=r_major + 1.0)
  return helix + core + chamfer_top


def _bayonet_lug(r_inner: float, r_outer: float, width: float, z0: float, h: float, ang_deg: float, chamfer: float = 1.4) -> Manifold:
  """Single radial bayonet lug with 45-deg self-supporting bottom chamfer."""
  # Build radial bar along +X then rotate to ang_deg
  length = r_outer - r_inner
  cx = r_inner + length / 2.0
  # Main rectangular lug body
  body = Manifold.cube([length, width, h], True).translate([cx, 0.0, z0 + h / 2.0])
  if chamfer > 0.05:
    # 45-deg self-supporting taper underneath the lug so it prints support-free on the stem!
    top_slice = Manifold.cube([length, width, 0.05], True).translate([cx, 0.0, z0 + 0.025])
    bot_slice = Manifold.cube([0.2, width, 0.05], True).translate([r_inner + 0.1, 0.0, z0 - chamfer])
    body = body + (top_slice + bot_slice).hull()
  return body.rotate([0.0, 0.0, ang_deg])


def _bayonet_male_post() -> Manifold:
  """Male 10.0 mm quarter-turn (45-deg) asymmetric bayonet post on top of Cut Task stems.

  - Pilot shaft: r = 5.95 mm, h = 10.0 mm (deep pilot prevents wobble)
  - Two opposing asymmetric lugs (180 deg apart, widths 4.6 mm & 6.0 mm) so heads ONLY
    fit in the exact 60-deg simulation orientation (poka-yoke, cannot install 180 deg off!).
  - 45-deg underside chamfers for 100% support-free FDM printing.
  """
  shaft = cyl(5.95, 9.4, -0.3, n=56) + cyl(5.95, 0.9, 9.1, n=56, r2=5.1)
  lug_a = _bayonet_lug(5.2, 9.1, width=4.6, z0=5.8, h=3.0, ang_deg=0.0, chamfer=1.6)
  lug_b = _bayonet_lug(5.2, 9.1, width=6.0, z0=5.8, h=3.0, ang_deg=180.0, chamfer=1.6)
  return shaft + lug_a + lug_b


def _bayonet_female_socket() -> Manifold:
  """Female 45-deg ramped bayonet twist-lock socket recessed into the flat underside of heads.

  How to assemble:
    1. Align head at -45 deg from final orientation and drop straight down 10 mm onto stem.
    2. Twist 45 deg CLOCKWISE (top view) to the hard stop — the 0.45 mm ramped roof wedges
       the lugs down tight with zero axial play and zero wobble!
  """
  clr = 0.25
  # Central pilot bore (r = 6.20 mm, depth = 10.5 mm) + bottom entry chamfer
  bore = cyl(5.95 + clr, 10.8, -0.3, n=56) + cyl(6.8, 0.9, -0.3, n=56, r2=5.95 + clr)

  # Vertical entry channels at -45 deg & +135 deg (asymmetric widths matching lugs + clearance)
  entry_a = _bayonet_lug(5.0, 9.1 + clr, width=4.6 + 2 * clr, z0=-0.3, h=9.6, ang_deg=-45.0, chamfer=0.0)
  entry_b = _bayonet_lug(5.0, 9.1 + clr, width=6.0 + 2 * clr, z0=-0.3, h=9.6, ang_deg=135.0, chamfer=0.0)

  # Swept 45-deg ramped locking channels (-45 deg -> 0 deg, and +135 deg -> +180 deg)
  # As you twist CW from -45 deg to 0 deg, the locking roof ramps gently down by 0.45 mm
  # so the bayonet wedges tightly at the 0-deg hard stop!
  sweep = Manifold()
  n_arc = 10
  for base_ang, w_lug in ((0.0, 4.6), (180.0, 6.0)):
    w_slot = w_lug + 2 * clr
    prev_a = None
    for i in range(n_arc + 1):
      frac = i / n_arc  # 0 at entry (-45 deg), 1 at locked stop (0 deg)
      ang = base_ang - 45.0 * (1.0 - frac)
      # Entry has generous 3.55 mm slot height; locked end narrows to 3.20 mm (+0.20 mm snug fit!)
      # Include matching 1.85 mm underside chamfer so male lug's 45-deg print chamfer clears cleanly!
      z_lo = 5.55 + 0.12 * frac
      h_slot = 3.55 - 0.28 * frac
      cur = _bayonet_lug(5.0, 9.1 + clr, width=w_slot, z0=z_lo, h=h_slot, ang_deg=ang, chamfer=1.85)
      if prev_a is not None:
        sweep += (prev_a + cur).hull()
      prev_a = cur

  return bore + entry_a + entry_b + sweep


def save_obj_metres(name: str, m: Manifold) -> None:
  md = m.to_mesh()
  V = np.asarray(md.vert_properties)[:, :3].astype(np.float64) * 0.001
  F = np.asarray(md.tri_verts).astype(np.int64)
  tm = trimesh.Trimesh(vertices=V, faces=F, process=True)
  tm.export(MESH_DIR / f'{name}.obj')


def export_stl(name: str, m: Manifold) -> dict:
  assert m.status() == mf.Error.NoError and not m.is_empty(), f'{name} invalid manifold: {m.status()}'
  md = m.to_mesh()
  verts = np.asarray(md.vert_properties)[:, :3].astype(np.float64)
  faces = np.asarray(md.tri_verts).astype(np.int64)
  tm = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
  path = OUT / f'{name}.stl'
  ext = tm.extents
  vol_cm3 = float(tm.volume) / 1000.0
  info = dict(
      name=name,
      path=path.name,
      watertight=bool(tm.is_watertight),
      volume_cm3=round(vol_cm3, 1),
      size_mm=[round(float(v), 1) for v in ext],
  )
  assert tm.is_volume, f'{name} is not a closed solid mesh'
  tm.export(path)
  print(
      f'{name:36s} | {info["size_mm"][0]:5.1f} x {info["size_mm"][1]:5.1f} x {info["size_mm"][2]:5.1f} mm '
      f'| {info["volume_cm3"]:5.1f} cm^3'
  )
  return info


# ---------------------------------------------------------------------------
# MINI-PLATE 1: Screw Task Plate (Screwdriver Funnel + M8 Bolt Pedestal)
# Origin = midpoint between RACK_XY (0.245, 0.100) and BOLT_XY (0.350, 0.070)
#          -> world (0.2975, 0.0850) m
# ---------------------------------------------------------------------------
SCREW_PLATE_ORIGIN_M = ((cfg.RACK_XY[0] + cfg.BOLT_XY[0]) / 2.0, (cfg.RACK_XY[1] + cfg.BOLT_XY[1]) / 2.0)


def build_screw_task_plate(major_d: float = 8.0, pitch: float = 1.25) -> tuple[Manifold, Manifold, Manifold]:
  ox, oy = SCREW_PLATE_ORIGIN_M
  rx, ry = 1000.0 * (cfg.RACK_XY[0] - ox), 1000.0 * (cfg.RACK_XY[1] - oy)   # (-52.5, +15.0) mm
  bx, by = 1000.0 * (cfg.BOLT_XY[0] - ox), 1000.0 * (cfg.BOLT_XY[1] - oy)   # (+52.5, -15.0) mm

  # T-slot groove Y positions in this mini-plate's local frame:
  y_slot_main = 1000.0 * (TSLOT_Y_MAIN_M - oy)  # 54.2 - 85.0 = -30.8 mm
  y_slot_rack = 1000.0 * (TSLOT_Y_RACK_M - oy)  # 104.2 - 85.0 = +19.2 mm

  # Sleek dogbone mini-plate connecting Rack, Bolt, and 3x M6 T-slot mounting ears:
  # - Two M6 holes on the main Y=+54.2 mm T-slot at x = (-15.0, +72.0) mm (aligns plate straight along T-slot!)
  # - One M6 hole on the upper Y=+104.2 mm T-slot at x = -72.0 mm right beside the screwdriver rack!
  hub_rack = block(28.0, 28.0, BASE_THICK, r=13.5, c=0.5).translate([rx, ry, 0])
  hub_bolt = block(38.0, 38.0, BASE_THICK, r=18.5, c=0.5).translate([bx, by, 0])
  ear_up = block(22.0, 20.0, BASE_THICK, r=9.5, c=0.5).translate([-72.0, y_slot_rack, 0])
  ear_lo_l = block(22.0, 20.0, BASE_THICK, r=9.5, c=0.5).translate([-15.0, y_slot_main, 0])
  ear_lo_r = block(22.0, 20.0, BASE_THICK, r=9.5, c=0.5).translate([72.0, y_slot_main, 0])

  rack, bolt = (rx, ry), (bx, by)
  upper, lower_left, lower_right = (-72., y_slot_rack), (-15., y_slot_main), (72., y_slot_main)
  base = hub_rack + hub_bolt + ear_up + ear_lo_l + ear_lo_r
  base += rib(rack, bolt, 14.) + rib(rack, upper, 13.) + rib(bolt, lower_right, 13.)
  base += rib(rack, lower_left, 12.) + rib(bolt, lower_left, 12.)

  # --- Integrated Slim Screwdriver Funnel Tube at (rx, ry) ---
  rack_outer = revolve(
      [
          (0.0, 0.5),
          (10.2, 0.5),
          (7.6, 8.0),
          (7.6, 66.0),
          (11.8, 78.0),
          (12.2, H_RACK - 0.8),
          (11.5, H_RACK),
          (0.0, H_RACK),
      ],
      n=84,
  ).translate([rx, ry, 0.0])
  rack_bore = revolve(
      [
          (0.0, -3.0),
          (4.4, -3.0),
          (4.4, 72.5),
          (8.6, H_RACK),
          (9.4, H_RACK + 0.4),
          (0.0, H_RACK + 0.4),
      ],
      n=84,
  ).translate([rx, ry, 0.0])

  # --- Integrated Threaded Metric Bolt Pedestal at (bx, by) ---
  bolt_boss = (
      cyl(16.5, 3.0, BASE_THICK - 0.5, n=84, r2=15.0)
      + cyl(15.0, H_BOLT - 0.8, 0.5, n=84)
      + cyl(15.0, 0.8, H_BOLT - 0.8, n=84, r2=14.2)
  ).translate([bx, by, 0.0])
  bolt_hollow = revolve([(0.0, -2.0), (11.5, -2.0), (11.5, 14.0), (0.0, 21.5)], n=64).translate([bx, by, 0.0])
  # Full 24 mm continuous ISO metric internal thread (z = 22..46 mm) + lower clearance relief
  bolt_thread = iso_internal_thread_cutter(major_d, pitch, z_bot=22.0, z_top=H_BOLT, clearance=0.25, n_seg=48)
  bolt_lower_clr = cyl(major_d / 2.0 + 0.6, 25.0, -2.0, n=48)
  bolt_bore = (bolt_thread + bolt_lower_clr).translate([bx, by, 0.0])

  ears = Manifold()
  ear_holes = Manifold()
  for k in range(3):
    a = TAU * k / 3.0 + 0.5
    ex, ey = 19.5 * math.cos(a), 19.5 * math.sin(a)
    ix, iy = 12.0 * math.cos(a), 12.0 * math.sin(a)
    ears += (
        cyl(3.8, 4.0, H_BOLT - 4.0, n=36).translate([bx + ex, by + ey, 0])
        + cyl(3.8, 4.0, H_BOLT - 4.0, n=36).translate([bx + ix, by + iy, 0])
        + cyl(2.5, 1.0, H_BOLT - 12.5, n=36).translate([bx + ix, by + iy, 0])
    ).hull()
    ear_holes += cyl(1.43, 12.0, H_BOLT - 11.5, n=32).translate([bx + ex, by + ey, 0])

  # 3x M6 T-slot mounting thru-holes
  m6_holes = (
      cyl(3.25, 12.0, -2.0, n=40).translate([-72.0, y_slot_rack, 0])
      + cyl(3.25, 12.0, -2.0, n=40).translate([-15.0, y_slot_main, 0])
      + cyl(3.25, 12.0, -2.0, n=40).translate([72.0, y_slot_main, 0])
  )

  plate1 = (base + rack_outer + bolt_boss + ears) - rack_bore - bolt_hollow - bolt_bore - ear_holes - m6_holes

  # --- Slim 3-Leg Tip Guide Funnel (prints flat upside-down with zero supports) ---
  z_g0 = 15.8
  z_top = z_g0 + 24.8
  f_outer = revolve(
      [(0.0, z_g0), (7.2, z_g0), (16.8, z_g0 + 11.5), (17.2, z_top), (0.0, z_top)], n=84
  )
  f_inner = revolve(
      [(0.0, z_g0 - 1.0), (4.15, z_g0 - 1.0), (4.15, z_g0 + 6.0), (13.35, z_top + 0.2), (0.0, z_top + 0.2)],
      n=84,
  )
  legs = Manifold()
  leg_holes = Manifold()
  for k in range(3):
    a = TAU * k / 3.0 + 0.5
    lx, ly = 14.2 * math.cos(a), 14.2 * math.sin(a)
    tx, ty = 19.5 * math.cos(a), 19.5 * math.sin(a)
    legs += cyl(2.6, z_top - 0.5, 0.0, n=40).translate([lx, ly, 0])
    legs += (
        cyl(3.6, 3.4, 0.0, n=36).translate([lx, ly, 0])
        + cyl(3.6, 3.4, 0.0, n=36).translate([tx, ty, 0])
        + cyl(2.6, 1.5, 8.5, n=36).translate([lx, ly, 0])
    ).hull()
    leg_holes += cyl(1.65, 8.0, -2.0, n=32).translate([tx, ty, 0])

  funnel_up = (f_outer + legs) - f_inner - leg_holes
  funnel_print = funnel_up.translate([0, 0, -z_top]).rotate([180.0, 0.0, 0.0])
  return plate1, funnel_print, funnel_up


# ---------------------------------------------------------------------------
# MINI-PLATE 2: Cut Task Plate (Wire Stand Stem + Plier Funnel Stem, 105 mm locked!)
# Origin = midpoint between WIRE_XY (0.460, 0.070) and CRADLE_XY (0.565, 0.070)
#          -> world (0.5125, 0.0700) m
# ---------------------------------------------------------------------------
CUT_PLATE_ORIGIN_M = ((cfg.WIRE_XY[0] + cfg.CRADLE_XY[0]) / 2.0, (cfg.WIRE_XY[1] + cfg.CRADLE_XY[1]) / 2.0)


def _plier_funnel_cup_local() -> Manifold:
  """A wide mouth and continuous taper center a range of cutter heads."""
  def loft_sections(sections):
    rings = [rounded_rect(width, depth, radius).extrude(.2).translate([0, 0, z])
             for z, width, depth, radius in sections]
    result = Manifold()
    for bottom, top in zip(rings, rings[1:]):
      result += (bottom + top).hull()
    return result

  outer = loft_sections([
      (0., 20., 20., 9.),
      (10., 29., 23., 7.),
      (32., 45., 33., 10.),
      (44., 50., 37., 11.),
      (44.8, 48.5, 35.5, 10.5),
  ])
  cavity = loft_sections([
      (8., 17., 12., 3.),
      (19., 25., 17., 5.),
      (32., 36., 25., 7.),
      (45.3, 44., 31., 9.),
  ])
  return outer - cavity


def build_cut_task_plate() -> tuple[Manifold, Manifold, Manifold, Manifold, Manifold]:
  ox, oy = CUT_PLATE_ORIGIN_M
  wx, wy = 1000.0 * (cfg.WIRE_XY[0] - ox), 1000.0 * (cfg.WIRE_XY[1] - oy)     # (-52.5, 0.0) mm
  cx, cy = 1000.0 * (cfg.CRADLE_XY[0] - ox), 1000.0 * (cfg.CRADLE_XY[1] - oy) # (+52.5, 0.0) mm
  y_slot = 1000.0 * (TSLOT_Y_MAIN_M - oy)                                     # 54.2 - 70.0 = -15.8 mm

  # Sleek 4.5 mm dogbone mini-plate connecting both stems + 2x M6 T-slot ears at x = (-68.0, +68.0), y = -15.8 mm!
  hub_w = block(26.0, 26.0, BASE_THICK, r=12.5, c=0.5).translate([wx, wy, 0])
  hub_c = block(26.0, 26.0, BASE_THICK, r=12.5, c=0.5).translate([cx, cy, 0])
  ear_l = block(22.0, 20.0, BASE_THICK, r=9.5, c=0.5).translate([-68.0, y_slot, 0])
  ear_r = block(22.0, 20.0, BASE_THICK, r=9.5, c=0.5).translate([68.0, y_slot, 0])

  wire, cradle = (wx, wy), (cx, cy)
  left, right = (-68., y_slot), (68., y_slot)
  base = hub_w + hub_c + ear_l + ear_r
  base += rib(wire, cradle, 12.) + rib(left, right, 9.)
  base += rib(wire, left, 13.) + rib(cradle, right, 13.)

  # Lower split plane by 5.5 mm (112.0 -> 106.5 mm) so the deep 10.5 mm bayonet socket
  # fits inside the flat-bottomed heads while keeping wire & plier world Z 100% IDENTICAL!
  z_split = 106.5
  dz_head = 5.5

  def make_bayonet_stem(sx: float, sy: float, yaw_deg: float) -> Manifold:
    col = (
        cyl(11.5, 3.0, BASE_THICK - 0.5, n=72, r2=9.2)
        + cyl(9.2, z_split - 8.5, 0.5, n=72)
        + cyl(9.2, 4.0, z_split - 8.5, n=72, r2=11.6)
        + cyl(11.6, 4.5, z_split - 4.5, n=72)
    )
    post = _bayonet_male_post().rotate([0, 0, yaw_deg]).translate([0, 0, z_split])
    return (col + post).translate([sx, sy, 0.0])

  stem_w = make_bayonet_stem(wx, wy, cfg.WIRE_YAW_DEG)
  stem_c = make_bayonet_stem(cx, cy, cfg.CRADLE_YAW_DEG)

  m6_holes = (
      cyl(3.25, 12.0, -2.0, n=40).translate([-68.0, y_slot, 0])
      + cyl(3.25, 12.0, -2.0, n=40).translate([68.0, y_slot, 0])
  )
  # Bore after joining the stems to the base so both hollows open underneath (leaving solid top below bayonet).
  hollow = cyl(6.2, z_split - 12.0, -2.0, n=56)
  plate2 = (base + stem_w + stem_c) - m6_holes
  plate2 -= hollow.translate([wx, wy, 0]) + hollow.translate([cx, cy, 0])

  # --- Modular Top 1: Twist-Lock Plier Funnel Cup (04_plier_funnel_cup.stl) ---
  # Raise cup by +5.5 mm on a matching r=11.6 mm bayonet base collar so cup rim & floor Z stay identical!
  cup_collar = (
      cyl(11.6, dz_head + 6.0, 0.0, n=72)
      + cyl(11.6, 5.0, dz_head + 6.0, n=72, r2=13.0)
  )
  cup_raw = _plier_funnel_cup_local().translate([0.0, 0.0, dz_head]) + cup_collar
  plier_cup = cup_raw - _bayonet_female_socket()

  # --- Modular Top 2: Twist-Lock Open Y-Fork Wire Clamp Head (05_wire_y_clamp_head.stl) ---
  # Thickened 11.5 mm hub accommodates the 10.5 mm bayonet socket while keeping wire channel Z identical!
  hub = block(40.0, 24.0, 6.0 + dz_head, r=4.5, c=0.5)
  beam = block(12.0, 88.0, 5.6, r=2.5, c=0.5).translate([0.0, 0.0, dz_head])
  # Tapered under-ribs supporting the Y-beam cleanly down to the flat base
  beam_rib = (
      block(12.0, 24.0, 0.4, r=2.5, c=0.0)
      + block(12.0, 52.0, 0.4, r=2.5, c=0.0).translate([0.0, 0.0, dz_head])
  ).hull()
  prof = [(6.7, 5.8 + dz_head), (18.5, 5.8 + dz_head), (18.5, 31.0 + dz_head),
          (16.8, 32.5 + dz_head), (15.2, 32.5 + dz_head), (9.0, 25.5 + dz_head), (5.3, 5.8 + dz_head)]
  ear = CrossSection([prof]).extrude(12.0).translate([0, 0, -6.0]).rotate([90.0, 0.0, 0.0])
  ears_v = ear + ear.mirror([1, 0, 0])
  posts = Manifold()
  post_cuts = Manifold()
  for s in (-1.0, 1.0):
    py = s * 38.0
    posts += block(13.0, 12.0, 22.5, r=2.2, c=0.5).translate([0.0, py, 0.2 + dz_head])
    # Both clamps feed along local Y, with the nut above the wire channel.
    wire_z = 1000 * (.008 + .0215 - cfg.WIRE_BELOW) + dz_head
    floor = wire_z - 500 * cfg.WIRE_DIAMETER
    post_cuts += Manifold.cube([3.2, 20., 2.6], True).translate([0, py, floor + 1.3])
    post_cuts += cyl(2.2, 12., floor + 1.3, n=32).translate([0, py, 0])
    post_cuts += hex_prism(7.30, 3.6, z=17.55 + dz_head).translate([0, py, 0])
    post_cuts += Manifold.cube([20., 7.30, 3.6], True).translate([-10, py, 19.35 + dz_head])

  wire_raw = (hub + beam + beam_rib + ears_v + posts) - post_cuts
  wire_head = wire_raw - _bayonet_female_socket()

  # Visual combined Plate 2 for MuJoCo Studio
  plate2_vis = (
      plate2
      + plier_cup.rotate([0, 0, cfg.CRADLE_YAW_DEG]).translate([cx, cy, z_split])
      + wire_head.rotate([0, 0, cfg.WIRE_YAW_DEG]).translate([wx, wy, z_split])
  )
  return plate2, plier_cup, wire_head, build_knobs(), plate2_vis


def build_knobs() -> Manifold:
  one = revolve([(0.0, 0.0), (5.0, 0.0), (5.0, 2.5), (8.2, 3.6), (8.2, 9.8), (7.5, 10.5), (0.0, 10.5)], n=60)
  for k in range(16):
    a = TAU * k / 16.0
    one -= cyl(0.7, 7.5, 3.0, n=12).translate([8.3 * math.cos(a), 8.3 * math.sin(a), 0.0])
  one -= cyl(2.15, 14.0, -1.0, n=32) + hex_prism(7.15, 4.8, z=6.0)
  return one.translate([-10.0, 0.0, 0.0]) + one.translate([10.0, 0.0, 0.0])


def build_tslot_keys_and_plate_spacer() -> Manifold:
  """Five slot centering bushings and a spacer between the adjacent bushings."""
  screw_right_x = SCREW_PLATE_ORIGIN_M[0] * 1000 + 72.
  cut_left_x = CUT_PLATE_ORIGIN_M[0] * 1000 - 68.
  gap = cut_left_x - screw_right_x - 20.
  parts = Manifold()
  for i in range(5):
    bushing = block(20.0, 13.5, 3.0, r=2.0, c=0.3) - cyl(3.3, 8.0, -2.0, n=32)
    parts += bushing.translate([0.0, i * 16.5, 0.0])
  spacer = block(gap, 13.5, 2.8, r=1.5, c=0.3).translate([42.0, 16.5, 0.0])
  return parts + spacer


def main() -> None:
  OUT.mkdir(parents=True, exist_ok=True)

  print('Generating Two Independent Task Mini-Plates in:', OUT)
  plate1, bolt_fun_print, bolt_fun_up = build_screw_task_plate(major_d=8.0, pitch=1.25)
  plate1_m6, _, _ = build_screw_task_plate(major_d=6.0, pitch=1.00)
  plate2, plier_cup, wire_head, knobs, plate2_vis = build_cut_task_plate()
  spacers = build_tslot_keys_and_plate_spacer()

  # Save MuJoCo visual meshes (.obj in metres) so Studio shows the exact two mini-plates!
  save_obj_metres('screw_task_plate', plate1)
  save_obj_metres('bolt_funnel_slim', bolt_fun_up)
  save_obj_metres('cut_task_plate', plate2_vis)

  manifest = [
      export_stl('01_screw_task_plate', plate1),
      export_stl('01b_screw_task_plate_m6_threaded', plate1_m6),
      export_stl('02_bolt_funnel', bolt_fun_print),
      export_stl('03_cut_task_plate_and_stems', plate2),
      export_stl('04_plier_funnel_cup', plier_cup),
      export_stl('05_wire_y_clamp_head', wire_head),
      export_stl('06_wire_knobs_m4_x2', knobs),
      export_stl('07_tslot_bushings_and_plate_spacer', spacers),
  ]
  total_cm3 = sum(x['volume_cm3'] for x in manifest)
  print(f'\nTOTAL ACROSS BOTH TASK PLATES: {total_cm3:.1f} cm^3')

  # Full assembled reference STL
  ox1, oy1 = SCREW_PLATE_ORIGIN_M
  ox2, oy2 = CUT_PLATE_ORIGIN_M
  bx_rel = 1000.0 * (cfg.BOLT_XY[0] - ox1)
  by_rel = 1000.0 * (cfg.BOLT_XY[1] - oy1)
  asm = (
      (plate1 + bolt_fun_up.translate([bx_rel, by_rel, H_BOLT])).translate([1000 * ox1 - 405, 1000 * oy1 - 75, 0])
      + plate2_vis.translate([1000 * ox2 - 405, 1000 * oy2 - 75, 0])
  )
  manifest.append(export_stl('99_both_task_plates_reference', asm))
  (OUT / 'manifest.json').write_text(json.dumps(manifest, indent=2))


if __name__ == '__main__':
  main()
