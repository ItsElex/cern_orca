"""Unified 4-station workbench: Cable Cutting + Screwdriver + 3D-Printed Bottle + Handheld DeWalt DCD791 Drill."""
from pathlib import Path
import mujoco
import numpy as np

from simulation import bench
from simulation import bottle_workshop as bw

G = mujoco.mjtGeom
MESH_DIR = Path(__file__).resolve().parents[1] / 'meshes'

# Open front-center workbench spot cleanly clear of UR5 base, bottle, screwdriver, and cable rig
# Note: CAD already has chuck pointing -X and pistol grip back facing +X (ideal for right-hand approach along -X!)
DRILL_XY = np.array([0.22, 0.30])
DRILL_Z = bench.T + 0.001
DRILL_YAW_DEG = 0.0

# Articulated trigger button sits directly over the CAD trigger face (x=-44mm, z=130mm)
TRIGGER_LOCAL = np.array([-0.048, 0.0, 0.130])
TRIGGER_STROKE = 0.012  # 12 mm inward pull along +X into grip


def add_drill(spec):
  mats = {
      'dewalt_yellow': ([0.97, 0.76, 0.04, 1.0], 0.10, 0.34),
      'dewalt_black': ([0.11, 0.12, 0.13, 1.0], 0.08, 0.55),
      'dewalt_charcoal': ([0.20, 0.21, 0.23, 1.0], 0.35, 0.42),
      'dewalt_steel': ([0.72, 0.75, 0.79, 1.0], 0.82, 0.28),
      'dewalt_trigger_mat': ([0.14, 0.15, 0.17, 1.0], 0.06, 0.48),
  }
  for name, (rgba, metallic, roughness) in mats.items():
    spec.add_material(name=name, rgba=rgba, metallic=metallic, roughness=roughness)

  vis_parts = [
      ('dewalt_body', 'dewalt_yellow'),
      ('dewalt_batt_bot', 'dewalt_yellow'),
      ('dewalt_batt_top', 'dewalt_black'),
      ('dewalt_collar', 'dewalt_charcoal'),
      ('dewalt_flange', 'dewalt_steel'),
      ('dewalt_chuck', 'dewalt_charcoal'),
  ]
  for mname, _ in vis_parts:
    spec.add_mesh(name=mname, file=str(MESH_DIR / f'{mname}.obj'))
  spec.add_mesh(name='dewalt_trigger', file=str(MESH_DIR / 'dewalt_trigger.obj'))

  col_files = sorted(MESH_DIR.glob('dewalt_col_*.obj'))
  assert col_files, 'No dewalt_col_*.obj CoACD collision hulls found!'
  for cf in col_files:
    spec.add_mesh(name=cf.stem, file=str(cf))

  yaw_rad = np.radians(DRILL_YAW_DEG)
  quat = [np.cos(0.5 * yaw_rad), 0.0, 0.0, np.sin(0.5 * yaw_rad)]
  drill = spec.worldbody.add_body(name='dewalt_drill', pos=[*DRILL_XY, DRILL_Z], quat=quat)
  drill.add_freejoint(name='dewalt_drill_free')

  for mname, mat in vis_parts:
    drill.add_geom(
        name=f'{mname}_vis', type=G.mjGEOM_MESH, meshname=mname, material=mat,
        group=2, contype=0, conaffinity=0, mass=0.0,
    )

  # Distribute 0.55 kg realistic handheld drill mass across CoACD collision hulls
  hull_mass = 0.55 / len(col_files)
  for cf in col_files:
    drill.add_geom(
        name=f'{cf.stem}_geom', type=G.mjGEOM_MESH, meshname=cf.stem,
        group=3, mass=hull_mass, condim=4, priority=1,
        friction=[1.2, 0.02, 0.002], solref=[0.004, 1.0],
        rgba=[0.2, 0.85, 0.4, 0.55],
    )

  # Articulated spring-loaded trigger button (slides inward along +X by 12 mm when pulled)
  trig = drill.add_body(name='dewalt_trigger', pos=TRIGGER_LOCAL)
  tj = trig.add_joint(
      name='dewalt_trigger_slide',
      type=mujoco.mjtJoint.mjJNT_SLIDE,
      axis=[+1.0, 0.0, 0.0],
      limited=True,
      range=[0.0, TRIGGER_STROKE],
      stiffness=18.0,
      damping=1.6,
      armature=1e-4,
  )
  tj.solref_limit = [0.003, 1.0]
  trig.add_geom(
      name='dewalt_trigger_vis', type=G.mjGEOM_MESH, meshname='dewalt_trigger',
      material='dewalt_trigger_mat', group=2, contype=0, conaffinity=0, mass=0.0,
  )
  trig.add_geom(
      name='dewalt_trigger_col', type=G.mjGEOM_BOX, size=[0.007, 0.008, 0.013],
      group=3, mass=0.010, condim=4, priority=1,
      friction=[1.1, 0.02, 0.002], solref=[0.004, 1.0],
      rgba=[0.95, 0.25, 0.15, 0.7],
  )
  trig.add_site(name='dewalt_trigger_site', pos=[-0.007, 0.0, 0.0], size=[0.003])

  add_drill_dock(spec)


def add_drill_dock(spec):
  """Add a 3D-printed battery dock: vertical lower pocket (0..12mm) + 42 deg angled upper funnel (12..28mm)."""
  spec.add_material(name='dock_body', rgba=[0.17, 0.19, 0.22, 1.0], metallic=0.12, roughness=0.48)
  spec.add_material(name='dock_rim', rgba=[0.96, 0.76, 0.05, 1.0], metallic=0.10, roughness=0.35)

  # Exact DeWalt DCD791 battery max bounds (58.85 x 38.00 mm half-dims) + 4.0 mm clearance per side
  # (gives ~4.5 deg free yaw clearance during lift so the battery never corner-wedges in the pocket!)
  batt_cx = -0.01055
  px = 0.05885 + 0.0040   # 62.85 mm half-length at vertical pocket
  py = 0.03800 + 0.0040   # 42.00 mm half-width at vertical pocket

  # 1) Vertical lower pocket walls (z = 0 .. h_vert)
  h_vert = 0.009          # 9 mm vertical straight-sided pocket
  hz_v = 0.5 * h_vert
  ht_v = 0.005            # 10 mm thick vertical base walls

  # 2) Thin 42 deg outward-flared upper funnel walls meeting the vertical pocket seam seamlessly
  theta = np.radians(42.0)
  ct, st = float(np.cos(theta)), float(np.sin(theta))
  ht_f = 0.0025           # 5 mm thin bevelled funnel wall (no flat top ledge to balance on!)
  hL = 0.0110             # 22 mm slant -> ~16.3 mm rise (top ~25 mm), ~14.7 mm flare per side

  # Exact center so inner bottom corner (-ht_f, -hL) lands exactly at (px/py, h_vert)
  dx_f = px + ht_f * ct + hL * st
  dy_f = py + ht_f * ct + hL * st
  zc_f = h_vert - ht_f * st + hL * ct
  top_z = h_vert + 2.0 * hL * ct
  len_y_f = py + 0.015
  len_x_f = px + 0.015

  yaw_rad = np.radians(DRILL_YAW_DEG)
  q_dock = [np.cos(0.5 * yaw_rad), 0.0, 0.0, np.sin(0.5 * yaw_rad)]
  dock_xy = DRILL_XY + np.array([batt_cx * np.cos(yaw_rad), batt_cx * np.sin(yaw_rad)])
  dock = spec.worldbody.add_body(name='dewalt_dock', pos=[*dock_xy, bench.T], quat=q_dock)

  # priority=2 so dock's smooth low-friction plastic (mu=0.08) wins over drill's rubber grip (priority=1, mu=1.2)
  wall_kw = dict(
      type=G.mjGEOM_BOX, material='dock_body',
      condim=3, priority=2, friction=[0.08, 0.003, 0.001], solref=[0.004, 1.0],
  )

  # Lower vertical pocket walls
  dock.add_geom(name='dock_vert_px', pos=[+(px + ht_v), 0.0, hz_v], size=[ht_v, py + 2 * ht_v, hz_v], **wall_kw)
  dock.add_geom(name='dock_vert_nx', pos=[-(px + ht_v), 0.0, hz_v], size=[ht_v, py + 2 * ht_v, hz_v], **wall_kw)
  dock.add_geom(name='dock_vert_py', pos=[0.0, +(py + ht_v), hz_v], size=[px + 2 * ht_v, ht_v, hz_v], **wall_kw)
  dock.add_geom(name='dock_vert_ny', pos=[0.0, -(py + ht_v), hz_v], size=[px + 2 * ht_v, ht_v, hz_v], **wall_kw)

  # Upper angled funnel guide walls
  qy_pos = [np.cos(0.5 * theta), 0.0, np.sin(0.5 * theta), 0.0]
  qy_neg = [np.cos(0.5 * theta), 0.0, -np.sin(0.5 * theta), 0.0]
  dock.add_geom(name='dock_wall_px', pos=[+dx_f, 0.0, zc_f], quat=qy_pos, size=[ht_f, len_y_f, hL], **wall_kw)
  dock.add_geom(name='dock_wall_nx', pos=[-dx_f, 0.0, zc_f], quat=qy_neg, size=[ht_f, len_y_f, hL], **wall_kw)

  qx_neg = [np.cos(0.5 * theta), -np.sin(0.5 * theta), 0.0, 0.0]
  qx_pos = [np.cos(0.5 * theta), np.sin(0.5 * theta), 0.0, 0.0]
  dock.add_geom(name='dock_wall_py', pos=[0.0, +dy_f, zc_f], quat=qx_neg, size=[len_x_f, ht_f, hL], **wall_kw)
  dock.add_geom(name='dock_wall_ny', pos=[0.0, -dy_f, zc_f], quat=qx_pos, size=[len_x_f, ht_f, hL], **wall_kw)

  # Visual-only outer mounting base flange & DeWalt-yellow top funnel lip accents
  flange_x = px + 0.022
  flange_y = py + 0.022
  rim_kw = dict(type=G.mjGEOM_BOX, contype=0, conaffinity=0, group=2)
  dock.add_geom(name='dock_base_px', pos=[+(px + 0.013), 0.0, 0.002], size=[0.009, flange_y, 0.002], material='dock_body', **rim_kw)
  dock.add_geom(name='dock_base_nx', pos=[-(px + 0.013), 0.0, 0.002], size=[0.009, flange_y, 0.002], material='dock_body', **rim_kw)
  dock.add_geom(name='dock_base_py', pos=[0.0, +(py + 0.013), 0.002], size=[flange_x, 0.009, 0.002], material='dock_body', **rim_kw)
  dock.add_geom(name='dock_base_ny', pos=[0.0, -(py + 0.013), 0.002], size=[flange_x, 0.009, 0.002], material='dock_body', **rim_kw)

  top_x = px + 2.0 * hL * st + ht_f * ct
  top_y = py + 2.0 * hL * st + ht_f * ct
  dock.add_geom(name='dock_rim_px', pos=[+top_x, 0.0, top_z], size=[0.0018, len_y_f, 0.0015], material='dock_rim', **rim_kw)
  dock.add_geom(name='dock_rim_nx', pos=[-top_x, 0.0, top_z], size=[0.0018, len_y_f, 0.0015], material='dock_rim', **rim_kw)
  dock.add_geom(name='dock_rim_py', pos=[0.0, +top_y, top_z], size=[len_x_f, 0.0018, 0.0015], material='dock_rim', **rim_kw)
  dock.add_geom(name='dock_rim_ny', pos=[0.0, -top_y, top_z], size=[len_x_f, 0.0018, 0.0015], material='dock_rim', **rim_kw)


def reset_workpiece(m, d):
  fj = m.joint('dewalt_drill_free')
  q, v = fj.qposadr[0], fj.dofadr[0]
  d.qpos[q:q + 7] = m.qpos0[q:q + 7]
  d.qvel[v:v + 6] = 0.0
  tj = m.joint('dewalt_trigger_slide')
  d.qpos[tj.qposadr[0]] = m.qpos0[tj.qposadr[0]]
  d.qvel[tj.dofadr[0]] = 0.0
  mujoco.mj_forward(m, d)


def closeup():
  return np.array([DRILL_XY[0] + 0.02, DRILL_XY[1], DRILL_Z + 0.14]), 0.48, 225.0, -14.0


class Cell(bw.Cell):
  """Unified 4-station workbench: Cable + Screwdriver + Bottle + Handheld DeWalt DCD791 Drill."""
  def __init__(self):
    super().__init__()
    add_drill(self.spec)
    self.model = self.spec.compile()
    names = [self.model.body(i).name for i in self.model.geom_bodyid]
    self.kind = [
        'drill' if n in ('dewalt_drill', 'dewalt_trigger') else
        'bottle' if n in ('canister_body', 'cap_body') else
        'arm' if n.startswith('ur5_') else 'hand' if n.startswith('orca_') else
        'object' if n in ('object', 'object_bit') else
        'switch' if n.startswith('sw_') else 'world'
        for n in names
    ]
