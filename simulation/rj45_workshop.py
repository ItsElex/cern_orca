"""Unified 5-station workbench: Cable Cutting + Screwdriver + 3D-Printed Bottle + DeWalt Drill + 1U 8-Port RJ45 Switch."""
from __future__ import annotations

from pathlib import Path
import mujoco
import numpy as np

from simulation import bench
from simulation import drill_workshop as dw

G = mujoco.mjtGeom
RJ45_CAD_DIR = Path(__file__).resolve().parents[1] / 'vendor' / 'rj45_cad'
RJ45_MESH_DIR = RJ45_CAD_DIR / 'meshes'
RJ45_TEX_DIR = RJ45_CAD_DIR / 'textures'

# Open front-left workbench spot, facing +X toward the UR5 base ([+495, -296] mm):
# Switch chassis spans X in [-110, +20] mm, Y in [+108, +332] mm:
# cleanly clear of bottle rotary table (Y <= +29 mm), drill dock (X >= +140 mm), screwdriver (X=+245 mm), and cable rig.
# Back-centre of the bench, ports facing -Y (toward the UR5 side), clear of drill dock (x >= 0.13 m)
RJ45_FACE_XY = np.array([-0.04, 0.27])
RJ45_YAW_DEG = -90.0       # switch local +X (port normal) -> world -Y
RJ45_PORT_Z_LOCAL = 0.145  # 145 mm above tabletop for clean ORCA forearm clearance
PORT_PITCH = 0.0205        # 20.5 mm between adjacent RJ45 ports
PLUG_SEATED_X = -0.0008    # seated plug X in switch local frame (ears sit cleanly behind lip_x_back=-3.45mm)

_YAW = np.radians(RJ45_YAW_DEG)
RJ45_QUAT = np.array([np.cos(0.5 * _YAW), 0.0, 0.0, np.sin(0.5 * _YAW)])
RJ45_ROT = np.array([[np.cos(_YAW), -np.sin(_YAW), 0.0], [np.sin(_YAW), np.cos(_YAW), 0.0], [0.0, 0.0, 1.0]])
RJ45_ORIGIN = np.array([RJ45_FACE_XY[0], RJ45_FACE_XY[1], bench.T])


def sw_to_world(p_local) -> np.ndarray:
  return RJ45_ORIGIN + RJ45_ROT @ np.asarray(p_local, float)


def world_to_sw(p_world) -> np.ndarray:
  return RJ45_ROT.T @ (np.asarray(p_world, float) - RJ45_ORIGIN)


RJ45_PORT_WORLD = sw_to_world([0.0, 0.0, RJ45_PORT_Z_LOCAL])


def add_rj45_station(spec: mujoco.MjSpec) -> None:
  """Mount the 1:1 IEC 60603-7 8-port Gigabit switch + latched Cat6 RJ45 plug on the workbench."""
  s = 1.0

  # 1. PBR textures & materials
  spec.add_texture(
      name='tex_rj45_switch_rgb', type=mujoco.mjtTexture.mjTEXTURE_2D,
      file=str(RJ45_TEX_DIR / 'switch_anodized_rgb.png'),
      colorspace=mujoco.mjtColorSpace.mjCOLORSPACE_SRGB,
  )
  spec.add_texture(
      name='tex_rj45_shield_rgb', type=mujoco.mjtTexture.mjTEXTURE_2D,
      file=str(RJ45_TEX_DIR / 'shield_nickel_rgb.png'),
      colorspace=mujoco.mjtColorSpace.mjCOLORSPACE_SRGB,
  )
  spec.add_texture(
      name='tex_rj45_cat6_rgb', type=mujoco.mjtTexture.mjTEXTURE_2D,
      file=str(RJ45_TEX_DIR / 'cat6_pvc_rgb.png'),
      colorspace=mujoco.mjtColorSpace.mjCOLORSPACE_SRGB,
  )

  def add_mat(name, rgba, metallic=0.0, roughness=0.45, tex=None):
    mat = spec.add_material(name=name, rgba=rgba, metallic=metallic, roughness=roughness)
    if tex:
      mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = tex

  add_mat('rj45_switch_chassis', [1.0, 1.0, 1.0, 1.0], metallic=0.35, roughness=0.42, tex='tex_rj45_switch_rgb')
  add_mat('rj45_port_shield', [1.0, 1.0, 1.0, 1.0], metallic=0.85, roughness=0.25, tex='tex_rj45_shield_rgb')
  add_mat('rj45_gold_pin', [0.95, 0.78, 0.22, 1.0], metallic=0.95, roughness=0.20)
  add_mat('rj45_rack_metal', [0.16, 0.18, 0.20, 1.0], metallic=0.55, roughness=0.45)
  add_mat('rj45_led_green', [0.10, 0.95, 0.25, 1.0], metallic=0.0, roughness=0.20)
  add_mat('rj45_led_amber', [0.98, 0.65, 0.08, 1.0], metallic=0.0, roughness=0.20)
  add_mat('rj45_led_off', [0.14, 0.16, 0.15, 1.0], metallic=0.0, roughness=0.50)
  add_mat('rj45_polycarb', [0.82, 0.88, 0.94, 0.62], metallic=0.05, roughness=0.18)
  add_mat('rj45_latch_tint', [0.90, 0.95, 1.00, 0.72], metallic=0.05, roughness=0.22)
  add_mat('rj45_boot_blue', [0.10, 0.44, 0.88, 1.0], metallic=0.05, roughness=0.42, tex='tex_rj45_cat6_rgb')
  add_mat('rj45_cable_blue', [0.12, 0.48, 0.92, 1.0], metallic=0.05, roughness=0.45, tex='tex_rj45_cat6_rgb')
  add_mat('rj45_deco_grey', [0.35, 0.38, 0.42, 1.0], metallic=0.05, roughness=0.50)

  # 2. Register CAD meshes
  vis_meshes = (
      ('rj45_mesh_housing_vis', 'rj45_plug_housing_vis.obj'),
      ('rj45_mesh_gold_vis', 'rj45_gold_contacts_vis.obj'),
      ('rj45_mesh_boot_vis', 'rj45_boot_vis.obj'),
      ('rj45_mesh_latch_vis', 'rj45_latch_vis.obj'),
      ('rj45_mesh_switch_chassis_vis', 'switch_chassis_vis.obj'),
      ('rj45_mesh_switch_shields_vis', 'switch_shields_vis.obj'),
      ('rj45_mesh_jack_pins_vis', 'jack_pins_vis.obj'),
  )
  for mname, fname in vis_meshes:
    m = spec.add_mesh(name=mname, file=str(RJ45_MESH_DIR / fname), scale=[s, s, s])
    m.inertia = mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL

  col_meshes = (
      ('rj45_mesh_housing_col', 'rj45_plug_housing_col.obj'),
      ('rj45_mesh_boot_col', 'rj45_boot_col.obj'),
      ('rj45_mesh_latch_neck_col', 'rj45_latch_neck_col.obj'),
      ('rj45_mesh_latch_ears_col', 'rj45_latch_ears_col.obj'),
      ('rj45_mesh_latch_paddle_col', 'rj45_latch_paddle_col.obj'),
  )
  for mname, fname in col_meshes:
    m = spec.add_mesh(name=mname, file=str(RJ45_MESH_DIR / fname), scale=[s, s, s])
    m.maxhullvert = 64

  # 3. Network Switch Body (mounted on tabletop at RJ45_FACE_XY, facing +X)
  sw = spec.worldbody.add_body(name='rj45_switch', pos=RJ45_ORIGIN.tolist(), quat=RJ45_QUAT.tolist())
  z0 = RJ45_PORT_Z_LOCAL
  sw_depth = 0.130
  sw_half_y = 0.112
  sw_z_min = z0 - 0.022
  sw_z_max = z0 + 0.022

  vis_kw = dict(group=2, contype=0, conaffinity=0, mass=0.0)
  sw.add_geom(name='rj45_switch_chassis_vis', type=G.mjGEOM_MESH, meshname='rj45_mesh_switch_chassis_vis', pos=[0.0, 0.0, z0], material='rj45_switch_chassis', **vis_kw)
  sw.add_geom(name='rj45_switch_shields_vis', type=G.mjGEOM_MESH, meshname='rj45_mesh_switch_shields_vis', pos=[0.0, 0.0, z0], material='rj45_port_shield', **vis_kw)
  sw.add_geom(name='rj45_jack_pins_vis', type=G.mjGEOM_MESH, meshname='rj45_mesh_jack_pins_vis', pos=[0.0, 0.0, z0], material='rj45_gold_pin', **vis_kw)

  # Status LEDs
  sw.add_geom(name='rj45_led_c0_green', type=G.mjGEOM_BOX, pos=[0.0008, 0.0052, z0 + 0.0115], size=[0.0005, 0.0016, 0.0011], material='rj45_led_green', **vis_kw)
  sw.add_geom(name='rj45_led_c0_amber', type=G.mjGEOM_BOX, pos=[0.0008, -0.0052, z0 + 0.0115], size=[0.0005, 0.0016, 0.0011], material='rj45_led_amber', **vis_kw)
  for idx in (-3, -2, -1, 1, 2, 3):
    py = idx * PORT_PITCH
    sw.add_geom(
        name=f'rj45_led_deco_{idx + 4}', type=G.mjGEOM_BOX,
        pos=[0.0008, py + 0.0050, z0 + 0.0115], size=[0.0005, 0.0014, 0.0010],
        material='rj45_led_green' if idx in (-2, -1, 2) else 'rj45_led_off', **vis_kw,
    )
  sw.add_geom(name='rj45_led_power', type=G.mjGEOM_CYLINDER, pos=[0.0008, -0.098, z0 + 0.009], quat=[0.7071068, 0.0, 0.7071068, 0.0], size=[0.0020, 0.0006], material='rj45_led_green', **vis_kw)

  # Desktop rack stand pillars
  for side, sy in (('left', 0.095), ('right', -0.095)):
    ph = sw_z_min / 2.0
    sw.add_geom(name=f'rj45_stand_{side}_vis', type=G.mjGEOM_BOX, pos=[-0.055, sy, ph], size=[0.048, 0.010, ph], material='rj45_rack_metal', **vis_kw)
    sw.add_geom(name=f'rj45_stand_{side}_col', type=G.mjGEOM_BOX, group=3, pos=[-0.055, sy, ph], size=[0.048, 0.010, ph], rgba=[0.2, 0.7, 0.3, 0.4])
    sw.add_geom(name=f'rj45_foot_{side}_vis', type=G.mjGEOM_BOX, pos=[-0.055, sy, 0.003], size=[0.068, 0.024, 0.003], material='rj45_rack_metal', **vis_kw)

  # Hollow T-keyway socket collision walls around Port C0 (y=0) and spare Port L1 (y=+20.5mm)
  # Snug inner socket (x in [-15.5, -1.8] mm) with recessed front EMI-shield lead-in so plugs glide cleanly in!
  cav_half_y = 0.00685
  cav_z_bot = z0 - 0.00345
  cav_z_top = z0 + 0.00920
  cav_x_back = -0.01550
  cav_x_front = -0.00180
  lip_x_back = -0.00260
  lip_z_bot = z0 + 0.00645
  port_fric = [0.42, 0.010, 0.002]
  port_sr = [0.008, 1.0]

  rear_len = sw_depth + cav_x_back
  sw.add_geom(
      name='rj45_switch_rear_col', type=G.mjGEOM_BOX, group=3,
      pos=[-sw_depth + rear_len / 2.0, 0.0, z0],
      size=[rear_len / 2.0, sw_half_y, (sw_z_max - sw_z_min) / 2.0],
      friction=port_fric, solref=port_sr, rgba=[0.2, 0.7, 0.3, 0.4],
  )
  front_hx = abs(cav_x_back - cav_x_front) / 2.0
  front_cx = (cav_x_back + cav_x_front) / 2.0
  active_ports = ((0, 'C0', 0.0), (1, 'L1', +PORT_PITCH))

  y_intervals = []
  cur_y = -sw_half_y
  for _, _, py in active_ports:
    lo, hi = py - cav_half_y, py + cav_half_y
    if lo > cur_y + 1e-5:
      y_intervals.append((cur_y, lo))
    cur_y = hi
  if sw_half_y > cur_y + 1e-5:
    y_intervals.append((cur_y, sw_half_y))

  for w_idx, (ya, yb) in enumerate(y_intervals):
    sw.add_geom(
        name=f'rj45_divider_{w_idx}_col', type=G.mjGEOM_BOX, group=3,
        pos=[front_cx, (ya + yb) / 2.0, z0],
        size=[front_hx, (yb - ya) / 2.0, (sw_z_max - sw_z_min) / 2.0],
        friction=port_fric, solref=port_sr, rgba=[0.25, 0.55, 0.9, 0.4],
    )

  pocket_half_y = 0.00365
  rail_z_bot = z0 + 0.00370
  rail_hz = (cav_z_top - rail_z_bot) / 2.0
  rail_cz = rail_z_bot + rail_hz
  rail_hy = (cav_half_y - pocket_half_y) / 2.0
  rail_cy = pocket_half_y + rail_hy
  rail_x_front = -0.0018
  rail_hx = abs(cav_x_back - rail_x_front) / 2.0
  rail_cx = (cav_x_back + rail_x_front) / 2.0

  for _, pname, py in active_ports:
    # Floor & roof
    flr_hz = (cav_z_bot - sw_z_min) / 2.0
    sw.add_geom(name=f'rj45_{pname}_floor_col', type=G.mjGEOM_BOX, group=3, pos=[front_cx, py, sw_z_min + flr_hz], size=[front_hx, cav_half_y, flr_hz], friction=port_fric, solref=port_sr, rgba=[0.25, 0.55, 0.9, 0.4])
    rf_hz = (sw_z_max - cav_z_top) / 2.0
    sw.add_geom(name=f'rj45_{pname}_roof_col', type=G.mjGEOM_BOX, group=3, pos=[front_cx, py, cav_z_top + rf_hz], size=[front_hx, cav_half_y, rf_hz], friction=port_fric, solref=port_sr, rgba=[0.25, 0.55, 0.9, 0.4])
    # Twin T-keyway upper rails
    for sgn, side in ((-1.0, 'R'), (+1.0, 'L')):
      sw.add_geom(name=f'rj45_{pname}_rail_{side}_col', type=G.mjGEOM_BOX, group=3, pos=[rail_cx, py + sgn * rail_cy, rail_cz], size=[rail_hx, rail_hy, rail_hz], friction=port_fric, solref=port_sr, rgba=[0.9, 0.6, 0.1, 0.4])
    # Front latch catch lip
    lip_hx = abs(lip_x_back) / 2.0
    lip_hz = (cav_z_top - lip_z_bot) / 2.0
    sw.add_geom(name=f'rj45_{pname}_lip_col', type=G.mjGEOM_BOX, group=3, pos=[lip_x_back / 2.0, py, lip_z_bot + lip_hz], size=[lip_hx, pocket_half_y, lip_hz], friction=[0.12, 0.003, 0.001], solref=port_sr, rgba=[0.95, 0.25, 0.15, 0.5])

  # 4. Active Blue Cat6 RJ45 Plug + Living-Hinge Latch + Flexible Cable Chain (seated in Port C0)
  plug_world = sw_to_world([PLUG_SEATED_X, 0.0, RJ45_PORT_Z_LOCAL])
  plug = spec.worldbody.add_body(name='rj45_plug', pos=plug_world.tolist(), quat=RJ45_QUAT.tolist())
  plug.add_freejoint(name='rj45_plug_free')

  plug.add_geom(name='rj45_housing_vis', type=G.mjGEOM_MESH, meshname='rj45_mesh_housing_vis', material='rj45_polycarb', **vis_kw)
  plug.add_geom(name='rj45_gold_vis', type=G.mjGEOM_MESH, meshname='rj45_mesh_gold_vis', material='rj45_gold_pin', **vis_kw)
  plug.add_geom(name='rj45_boot_vis', type=G.mjGEOM_MESH, meshname='rj45_mesh_boot_vis', material='rj45_boot_blue', **vis_kw)

  plug.add_geom(
      name='rj45_housing_col', type=G.mjGEOM_MESH, meshname='rj45_mesh_housing_col',
      group=3, mass=0.005, friction=[0.16, 0.004, 0.001], solref=[0.006, 1.0], rgba=[0.2, 0.75, 0.35, 0.5],
  )
  plug.add_geom(
      name='rj45_boot_col', type=G.mjGEOM_MESH, meshname='rj45_mesh_boot_col',
      group=3, mass=0.006, condim=4, priority=1, friction=[2.2, 0.05, 0.004], solref=[0.006, 1.0], rgba=[0.9, 0.8, 0.15, 0.5],
  )

  # Articulated living-hinge cantilever latch clip (note: bench.py uses angle="degree"!)
  latch = plug.add_body(name='rj45_latch', pos=[-0.01360, 0.0, 0.00330])
  latch.add_joint(
      name='rj45_latch_hinge', type=mujoco.mjtJoint.mjJNT_HINGE, axis=[0.0, 1.0, 0.0],
      limited=True, range=[0.0, 16.0], stiffness=0.040, springref=0.0,
      damping=0.0025, armature=0.001, frictionloss=0.0005,
  )
  latch.add_geom(name='rj45_latch_vis', type=G.mjGEOM_MESH, meshname='rj45_mesh_latch_vis', material='rj45_latch_tint', **vis_kw)
  latch.add_geom(name='rj45_latch_neck_col', type=G.mjGEOM_MESH, meshname='rj45_mesh_latch_neck_col', group=3, mass=0.002, friction=[0.18, 0.004, 0.001], solref=[0.006, 1.0], rgba=[0.95, 0.55, 0.15, 0.5])
  latch.add_geom(name='rj45_latch_ears_col', type=G.mjGEOM_MESH, meshname='rj45_mesh_latch_ears_col', group=3, mass=0.002, friction=[0.14, 0.002, 0.001], solref=[0.006, 1.0], rgba=[0.95, 0.25, 0.10, 0.6])
  latch.add_geom(name='rj45_latch_paddle_col', type=G.mjGEOM_MESH, meshname='rj45_mesh_latch_paddle_col', group=3, mass=0.003, condim=4, priority=1, friction=[1.6, 0.03, 0.003], solref=[0.006, 1.0], rgba=[0.95, 0.55, 0.15, 0.6])
  latch.add_site(name='rj45_latch_press_site', group=4, type=G.mjGEOM_BOX, pos=[0.0245, 0.0, 0.0044], size=[0.0040, 0.0021, 0.0009], rgba=[0.95, 0.55, 0.15, 0.45])
  spec.add_exclude(bodyname1='rj45_plug', bodyname2='rj45_latch')

  # Realistic 14-segment flexible 6.2 mm OD Cat6 Ethernet patch cable (28 cm, drapes naturally onto tabletop!)
  # Matches orca-hand-rj45-swap progressive PVC bend stiffness; ranges in DEGREES (bench.py angle="degree").
  parent = plug
  parent_name = 'rj45_plug'
  seg_len = 0.020
  cable_r = 0.0031
  for i in range(14):
    pos = [0.0375, 0.0, -0.0003] if i == 0 else [seg_len, 0.0, 0.0]
    seg_name = f'rj45_cable_{i}'
    # Route even a bare mj_resetData down and left. Match hinge references
    # to the body rotation while keeping the straight spring rest pose.
    pitch, yaw = (10., 0.) if i < 6 else (0., -12.)
    seg = parent.add_body(name=seg_name, pos=pos, euler=[0., pitch, yaw])
    pitch_k = 0.055 if i == 0 else (0.030 if i == 1 else (0.016 if i == 2 else 0.008))
    yaw_k = 0.018 if i == 0 else (0.010 if i == 1 else (0.005 if i == 2 else 0.0025))
    yaw_fl = 0.0020 if i <= 2 else 0.0012
    if i == 0:
      seg.add_joint(
          name='rj45_cab_roll_0', type=mujoco.mjtJoint.mjJNT_HINGE,
          axis=[np.cos(np.radians(pitch)), 0, np.sin(np.radians(pitch))],
          limited=True, range=[-65.0, 65.0], stiffness=0.065, damping=0.010, armature=0.001,
      )
    seg.add_joint(
        name=f'rj45_cab_y_{i}', ref=pitch, type=mujoco.mjtJoint.mjJNT_HINGE, axis=[0, 1, 0],
        limited=True, range=[-60.0, 60.0], stiffness=pitch_k, damping=0.006, armature=0.0008,
    )
    seg.add_joint(
        name=f'rj45_cab_z_{i}', ref=yaw, type=mujoco.mjtJoint.mjJNT_HINGE, axis=[0, 0, 1],
        limited=True, range=[-65.0, 65.0], stiffness=yaw_k, damping=0.007, frictionloss=yaw_fl, armature=0.0008,
    )
    seg.add_geom(
        name=f'rj45_cable_{i}_vis', type=G.mjGEOM_CAPSULE,
        fromto=[0.0, 0.0, 0.0, seg_len, 0.0, 0.0], size=[cable_r],
        material='rj45_cable_blue', **vis_kw,
    )
    seg.add_geom(
        name=f'rj45_cable_{i}_col', type=G.mjGEOM_CAPSULE, group=3,
        fromto=[0.0, 0.0, 0.0, seg_len, 0.0, 0.0], size=[cable_r],
        mass=0.0020, condim=4, priority=1 if i <= 2 else 0,
        friction=[1.8 if i <= 2 else 0.7, 0.03, 0.002], solref=[0.006, 1.0],
        rgba=[0.20, 0.60, 0.95, 0.45],
    )
    spec.add_exclude(bodyname1=parent_name, bodyname2=seg_name)
    if i == 0:
      spec.add_exclude(bodyname1='rj45_latch', bodyname2=seg_name)
    parent = seg
    parent_name = seg_name


def reset_workpiece(m: mujoco.MjModel, d: mujoco.MjData) -> None:
  fj = m.joint('rj45_plug_free')
  q, v = fj.qposadr[0], fj.dofadr[0]
  d.qpos[q:q + 7] = m.qpos0[q:q + 7]
  d.qvel[v:v + 6] = 0.0
  lj = m.joint('rj45_latch_hinge')
  d.qpos[lj.qposadr[0]] = 0.0
  d.qvel[lj.dofadr[0]] = 0.0
  rj = m.joint('rj45_cab_roll_0')
  d.qpos[rj.qposadr[0]] = 0.0
  d.qvel[rj.dofadr[0]] = 0.0
  for i in range(14):
    for ax in ('y', 'z'):
      j = m.joint(f'rj45_cab_{ax}_{i}')
      d.qpos[j.qposadr[0]] = m.qpos0[j.qposadr[0]]
      d.qvel[j.dofadr[0]] = 0.0
  # Bend the free tail farther left at reset to clear the rotary table.
  d.joint('rj45_cab_z_6').qpos[0] -= np.deg2rad(12.0)
  mujoco.mj_forward(m, d)


def rj45_metrics(m: mujoco.MjModel, d: mujoco.MjData) -> dict:
  """Return live RJ45 plug pullout (mm), latch angle (deg), and seated/unplugged flags."""
  p = world_to_sw(d.xpos[m.body('rj45_plug').id])
  pull_mm = (float(p[0]) - PLUG_SEATED_X) * 1000.0
  dy_mm = float(p[1]) * 1000.0
  latch_deg = float(np.degrees(d.joint('rj45_latch_hinge').qpos[0]))
  dz_mm = (float(p[2]) - RJ45_PORT_Z_LOCAL) * 1000.0
  rotation = RJ45_ROT.T @ d.body('rj45_plug').xmat.reshape(3, 3)
  angle_deg = float(np.degrees(np.arccos(np.clip((np.trace(rotation) - 1) / 2, -1, 1))))
  # Geometric seating estimate after the latch springs back.
  seated = abs(pull_mm) < 2 and abs(dz_mm) < 1.5 and angle_deg < 10 and abs(latch_deg) < 3
  return {
      'angle_deg': angle_deg,
      'dz_mm': dz_mm,
      'pull_mm': pull_mm,
      'dy_mm': dy_mm,
      'latch_deg': latch_deg,
      'unplugged': pull_mm > 18.0,
      'seated_c0': seated and abs(dy_mm) < 1.5,
      'seated_l1': seated and abs(dy_mm - PORT_PITCH * 1000.0) < 1.5,
  }


def closeup():
  return sw_to_world([0.03, 0.01, RJ45_PORT_Z_LOCAL - 0.01]), 0.42, 235.0, -16.0


class Cell(dw.Cell):
  """Unified 5-station workbench: Cable + Screwdriver + Bottle + DeWalt Drill + 8-Port RJ45 Switch."""
  def __init__(self):
    super().__init__()
    add_rj45_station(self.spec)
    self.model = self.spec.compile()
    names = [self.model.body(i).name for i in self.model.geom_bodyid]
    self.kind = [
        'rj45' if n.startswith('rj45_') else
        'drill' if n in ('dewalt_drill', 'dewalt_trigger', 'dewalt_dock') else
        'bottle' if n in ('canister_body', 'cap_body') else
        'arm' if n.startswith('ur5_') else 'hand' if n.startswith('orca_') else
        'object' if n in ('object', 'object_bit') else
        'switch' if n.startswith('sw_') else 'world'
        for n in names
    ]
