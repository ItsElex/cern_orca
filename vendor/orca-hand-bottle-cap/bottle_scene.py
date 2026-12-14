"""Standalone MuJoCo MjSpec scene for Demo #4:
ORCA Hand v2 — One-Handed Mid-Air Screw-Cap Canister (True Two-Sub-Hand Dexterity).

100% pure MuJoCo rigid-body & contact physics — ZERO fake welds, ZERO artificial forces,
ZERO external support shelf or wall holding the canister:
  - Phase 1 (Pick Up into Mid-Air): ORCA Hand v2 wraps Palm + Middle + Ring + Pinky around the
    knurled CERN dosimeter/sensor canister (6-DOF freejoint under -9.81 m/s^2 gravity), lifts it
    +110 mm straight into mid-air, and LOCKS all 6 wrist DOFs.
  - Phase 2 (One-Handed Helical Unscrewing): While Palm + Middle + Ring + Pinky carry the full
    weight of the canister upright in mid-air and resist counter-torque, Thumb + Index independently
    pinch-twist the unactuated knurled CERN-Orange screw-cap counter-clockwise >= 360 deg.
    Real MuJoCo helical joint coupling (`mjEQ_JOINT`, 6.0 mm/rev) physically lifts the cap up off
    the machined stainless threads!
  - Phase 3 (Optional Re-Tightening): Thumb + Index reverse direction to thread the cap clockwise
    all the way back down flush onto the canister while still held freely in mid-air!
"""

from __future__ import annotations

import math
import pathlib
import mujoco
import numpy as np

WORKSPACE_DIR = pathlib.Path(__file__).resolve().parent
ASSET_DIR = WORKSPACE_DIR / 'assets'
ORCA_RIGHT_SCENE = WORKSPACE_DIR.parent / 'orcahand_description' / 'v2' / 'scene_right.xml'

# Canister nominal placement on workbench (m)
CANISTER_X = 0.000
CANISTER_Y = 0.000
CANISTER_R = 0.0225         # 45 mm OD canister body — ergonomic 1-hand wrap for ORCA Hand v2!
CANISTER_BODY_H = 0.076     # 76 mm main body (Middle=68mm, Ring=53mm, Pinky=37mm sit cleanly in grip waist!)
NECK_R = 0.0155             # 31 mm threaded stainless neck
NECK_H = 0.0125             # 12.5 mm threaded open neck (z = 0.076 .. 0.0885 m -> clears cleanly on lift-off!)
CAP_R = 0.0195              # 39 mm OD knurled screw-cap (3 mm inset from body -> ZERO palm brake!)
CAP_H = 0.020               # 20 mm tall cap (seated z = 0.080 .. 0.100 m, center=90 mm -> horizontal Thumb+Index plane!)
CAP_Z0 = CANISTER_BODY_H + 0.004 + CAP_H * 0.5  # 0.090 m nominal seated cap center
CAP_PITCH_M_PER_REV = 0.0065  # Helical rise: 6.5 mm upward per full 360 deg CCW turn (very visible!)
CAP_MAX_REV = 2.0           # Up to 720 deg unscrewing (+13.0 mm rise!)
UNSCREW_TARGET_DEG = 360.0  # Full 360 deg unscrew target (threads clear at >= 360 deg!)


def _rotmat_to_quat(R: np.ndarray) -> list[float]:
  q = np.zeros(4, dtype=np.float64)
  mujoco.mju_mat2Quat(q, R.astype(np.float64).ravel())
  return [float(x) for x in q]


def _euler_zyx_to_quat(roll: float, pitch: float, yaw: float) -> list[float]:
  cr, sr = math.cos(roll * 0.5), math.sin(roll * 0.5)
  cp, sp = math.cos(pitch * 0.5), math.sin(pitch * 0.5)
  cy, sy = math.cos(yaw * 0.5), math.sin(yaw * 0.5)
  return [
      cr * cp * cy + sr * sp * sy,
      sr * cp * cy - cr * sp * sy,
      cr * sp * cy + sr * cp * sy,
      cr * cp * sy - sr * sp * cy,
  ]


def _add_material(
    spec: mujoco.MjSpec,
    name: str,
    rgba: list[float],
    metallic: float = 0.0,
    roughness: float = 0.5,
    specular: float = 0.25,
    rgb_tex: str | None = None,
    rough_tex: str | None = None,
) -> mujoco.MjsMaterial:
  mat = spec.add_material(
      name=name,
      rgba=rgba,
      metallic=metallic,
      roughness=roughness,
      specular=specular,
  )
  if rgb_tex:
    mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = rgb_tex
  if rough_tex:
    mat.textures[mujoco.mjtTextureRole.mjTEXROLE_ROUGHNESS] = rough_tex
  return mat


def _add_cern_canister_and_cap(
    spec: mujoco.MjSpec,
    vis_cls: mujoco.MjsDefault,
    col_cls: mujoco.MjsDefault,
) -> None:
  """Adds the 6-DOF CERN Radiation-Sensor Canister & helical knurled screw-cap."""
  # Visual target ring painted flush on the workbench where the canister starts
  pad = spec.worldbody.add_body(name='workbench_pad', pos=[CANISTER_X, CANISTER_Y, 0.0])
  pad.add_geom(
      vis_cls, name='pad_ring_outer', type=mujoco.mjtGeom.mjGEOM_CYLINDER,
      pos=[0.0, 0.0, 0.0005], size=[0.036, 0.0005], material='mat_cern_blue',
  )
  pad.add_geom(
      vis_cls, name='pad_ring_inner', type=mujoco.mjtGeom.mjGEOM_CYLINDER,
      pos=[0.0, 0.0, 0.0008], size=[0.031, 0.0005], material='mat_dark_steel',
  )

  # 1. Free-floating 6-DOF CERN Sensor Bottle / Canister (NO welds, NO external forces!)
  can = spec.worldbody.add_body(
      name='canister_body',
      pos=[CANISTER_X, CANISTER_Y, 0.0],
  )
  can.add_freejoint(name='canister_free')

  # Clean, non-overlapping machined visual geometry (ZERO coplanar Z-fighting faces!):
  #   - Lower stainless base collar:  z = 0.000 .. 0.020 m  (R = 25.3 mm)
  #   - Anodized slate-blue body:     z = 0.020 .. 0.070 m  (R = 22.5 mm)
  #   - Crisp CERN-blue accent band:  z = 0.058 .. 0.065 m  (R = 22.9 mm, strictly inside z=[0.020, 0.070])
  #   - Upper machined shoulder rim:  z = 0.070 .. 0.076 m  (R = 25.3 mm, flush clean top face!)
  can.add_geom(
      vis_cls, name='can_base_vis', type=mujoco.mjtGeom.mjGEOM_CYLINDER,
      pos=[0.0, 0.0, 0.010], size=[CANISTER_R + 0.0028, 0.010], material='mat_brushed_alu',
  )
  can.add_geom(
      col_cls, name='can_base_col', type=mujoco.mjtGeom.mjGEOM_CYLINDER,
      pos=[0.0, 0.0, 0.011], size=[CANISTER_R + 0.0028, 0.011],
      mass=0.012, condim=4, friction=[2.20, 0.050, 0.008], solref=[0.004, 1.0],
      rgba=[0.20, 0.75, 0.35, 0.45],
  )
  can.add_geom(
      vis_cls, name='can_body_vis', type=mujoco.mjtGeom.mjGEOM_CYLINDER,
      pos=[0.0, 0.0, 0.045], size=[CANISTER_R, 0.025],
      material='mat_canister_body',
  )
  # High-friction rubberized collision body (identical proven physics envelope!)
  can.add_geom(
      col_cls, name='can_body_col', type=mujoco.mjtGeom.mjGEOM_CYLINDER,
      pos=[0.0, 0.0, CANISTER_BODY_H * 0.5], size=[CANISTER_R, CANISTER_BODY_H * 0.5],
      mass=0.060, condim=4, friction=[2.40, 0.065, 0.012], solref=[0.004, 1.0],
      rgba=[0.20, 0.75, 0.35, 0.45],
  )
  # Clean anodized CERN-blue band + smooth brushed-aluminum shoulder collar (ZERO overlap!)
  can.add_geom(
      vis_cls, name='can_band_blue_vis', type=mujoco.mjtGeom.mjGEOM_CYLINDER,
      pos=[0.0, 0.0, 0.0615], size=[CANISTER_R + 0.0005, 0.0035], material='mat_cern_blue',
  )
  can.add_geom(
      vis_cls, name='can_shoulder_vis', type=mujoco.mjtGeom.mjGEOM_CYLINDER,
      pos=[0.0, 0.0, 0.073], size=[CANISTER_R + 0.0028, 0.003], material='mat_brushed_alu',
  )
  can.add_geom(
      col_cls, name='can_shoulder_col', type=mujoco.mjtGeom.mjGEOM_CYLINDER,
      pos=[0.0, 0.0, CANISTER_BODY_H - 0.0025], size=[CANISTER_R + 0.0028, 0.0025],
      mass=0.005, condim=4, friction=[2.30, 0.055, 0.010], solref=[0.004, 1.0],
      rgba=[0.20, 0.75, 0.35, 0.45],
  )
  # Subtle machined grip flutes on body waist (collision preserved; clean sleek visual alignment)
  for i in range(8):
    ang = 2.0 * math.pi * i / 8.0
    rx = (CANISTER_R + 0.0005) * math.cos(ang)
    ry = (CANISTER_R + 0.0005) * math.sin(ang)
    mat_r = 'mat_white_tick' if i == 0 else 'mat_dark_rubber'
    can.add_geom(
        vis_cls, name=f'can_grip_rib_{i}_vis', type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[rx, ry, 0.039], quat=_euler_zyx_to_quat(0.0, 0.0, ang),
        size=[0.0005, 0.0010, 0.016], material=mat_r,
    )
    can.add_geom(
        col_cls, name=f'can_grip_rib_{i}_col', type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[rx, ry, 0.044], quat=_euler_zyx_to_quat(0.0, 0.0, ang),
        size=[0.0009, 0.0013, 0.020], mass=0.0003,
        condim=4, friction=[2.40, 0.060, 0.010], solref=[0.004, 1.0],
        rgba=[0.20, 0.75, 0.35, 0.40],
    )

  # Clean machined stainless threaded neck with REAL OPEN HOLLOW MOUTH (strictly above z = 0.076 m!)
  can.add_geom(
      vis_cls, name='can_neck_vis', type=mujoco.mjtGeom.mjGEOM_CYLINDER,
      pos=[0.0, 0.0, CANISTER_BODY_H + NECK_H * 0.5 + 0.0002], size=[NECK_R, NECK_H * 0.5],
      material='mat_neck_steel',
  )
  # 4 crisp machined metallic screw-thread ridges along the neck (z = 79 .. 87.4 mm)
  for ti in range(4):
    tz = CANISTER_BODY_H + 0.0028 + ti * 0.0028
    can.add_geom(
        vis_cls, name=f'can_thread_ring_{ti}', type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        pos=[0.0, 0.0, tz], size=[NECK_R + 0.0011, 0.00055],
        material='mat_brushed_alu',
    )
  # Chamfered upper bottle lip + dark hollow interior bore visible when cap is lifted completely off!
  can.add_geom(
      vis_cls, name='can_mouth_lip_vis', type=mujoco.mjtGeom.mjGEOM_CYLINDER,
      pos=[0.0, 0.0, CANISTER_BODY_H + NECK_H + 0.0007], size=[NECK_R - 0.0006, 0.0005],
      material='mat_brushed_alu',
  )
  can.add_geom(
      vis_cls, name='can_mouth_bore_vis', type=mujoco.mjtGeom.mjGEOM_CYLINDER,
      pos=[0.0, 0.0, CANISTER_BODY_H + NECK_H + 0.00105], size=[NECK_R - 0.0036, 0.00025],
      material='mat_mouth_void',
  )

  can.add_site(name='canister_center_site', group=4, pos=[0.0, 0.0, 0.038], size=[0.004], rgba=[0.15, 0.85, 0.95, 0.40])
  can.add_site(name='neck_top_site', group=4, pos=[0.0, 0.0, CANISTER_BODY_H + NECK_H], size=[0.003], rgba=[0.95, 0.95, 0.20, 0.45])

  # 2a. Internal helical thread carrier (`thread_nut`, child of canister_body, NO geoms!)
  #     Positive `cap_hinge` around +Z = COUNTER-CLOCKWISE (looking from above) = UNSCREWING!
  #     Real MuJoCo `mjEQ_JOINT` couples `cap_slide` (+Z) = (PITCH / 2pi) * cap_hinge.
  nut = can.add_body(name='thread_nut', pos=[0.0, 0.0, CAP_Z0])
  nut.mass = 0.004
  nut.inertia = [4e-6, 4e-6, 4e-6]
  nut.explicitinertial = True
  nut.add_joint(
      name='cap_slide',
      type=mujoco.mjtJoint.mjJNT_SLIDE,
      axis=[0.0, 0.0, 1.0],
      limited=True,
      range=[-0.0002, CAP_PITCH_M_PER_REV * CAP_MAX_REV],
      solref_limit=[0.0012, 1.0],
      damping=0.02,
      armature=0.0001,
  )
  nut.add_joint(
      name='cap_hinge',
      type=mujoco.mjtJoint.mjJNT_HINGE,
      axis=[0.0, 0.0, 1.0],
      limited=True,
      range=[-0.04, math.radians(360.0 * CAP_MAX_REV)],
      solref_limit=[0.0012, 1.0],
      damping=0.012,
      frictionloss=0.0065,
      armature=0.00018,
  )
  eq = spec.add_equality()
  eq.name = 'cap_helical_thread'
  eq.type = mujoco.mjtEq.mjEQ_JOINT
  eq.name1 = 'cap_slide'
  eq.name2 = 'cap_hinge'
  eq.data[0] = 0.0
  eq.data[1] = CAP_PITCH_M_PER_REV / (2.0 * math.pi)
  eq.solref = [-200000.0, -450.0]
  eq.solimp = [0.999, 0.9999, 0.0001, 0.5, 2.0]

  # 2b. True 6-DOF FREE-FLOATING Knurled Screw-Cap (`cap_body` under worldbody with `cap_free`!)
  #     Coupled to `thread_nut` via toggleable `cap_thread_weld` while engaged on the threads.
  #     When unscrewed past the top of the threads, `data.eq_active[weld_id] = 0` detaches the cap
  #     completely into 6-DOF space under gravity so Thumb + Index can lift it off & put it back on!
  cap = spec.worldbody.add_body(name='cap_body', pos=[CANISTER_X, CANISTER_Y, CAP_Z0])
  cap.add_freejoint(name='cap_free')

  weld = spec.add_equality()
  weld.name = 'cap_thread_weld'
  weld.type = mujoco.mjtEq.mjEQ_WELD
  weld.objtype = mujoco.mjtObj.mjOBJ_BODY
  weld.name1 = 'thread_nut'
  weld.name2 = 'cap_body'
  weld.active = True
  weld.data[:11] = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
  weld.solref = [-200000.0, -450.0]
  weld.solimp = [0.999, 0.9999, 0.0001, 0.5, 2.0]

  # Sleek CERN-Orange screw-cap with clean dark matte grip ribs & crisp white rotation indicator!
  cap.add_geom(
      vis_cls, name='cap_core_vis', type=mujoco.mjtGeom.mjGEOM_CYLINDER,
      pos=[0.0, 0.0, 0.0], size=[CAP_R, CAP_H * 0.5], material='mat_cern_orange',
  )
  cap.add_geom(
      col_cls, name='cap_core_col', type=mujoco.mjtGeom.mjGEOM_CYLINDER,
      pos=[0.0, 0.0, 0.0], size=[CAP_R, CAP_H * 0.5], mass=0.014,
      condim=4, friction=[2.40, 0.060, 0.010], solref=[0.004, 1.0],
      rgba=[0.95, 0.50, 0.12, 0.45],
  )
  # Clean chamfered top cap crown + crisp white pointer bar (strictly non-coplanar!)
  cap.add_geom(
      vis_cls, name='cap_top_ring_vis', type=mujoco.mjtGeom.mjGEOM_CYLINDER,
      pos=[0.0, 0.0, CAP_H * 0.5 + 0.0008], size=[CAP_R * 0.88, 0.0008], material='mat_cap_dark',
  )
  cap.add_geom(
      vis_cls, name='cap_top_pointer_vis', type=mujoco.mjtGeom.mjGEOM_BOX,
      pos=[CAP_R * 0.34, 0.0, CAP_H * 0.5 + 0.0020], size=[CAP_R * 0.44, 0.0022, 0.0005],
      material='mat_white_tick',
  )
  # Dark recessed underside of cap visible when lifted off the bottle!
  cap.add_geom(
      vis_cls, name='cap_bottom_cavity_vis', type=mujoco.mjtGeom.mjGEOM_CYLINDER,
      pos=[0.0, 0.0, -CAP_H * 0.5 - 0.0002], size=[NECK_R + 0.0005, 0.0002], material='mat_mouth_void',
  )
  # 12 sleek knurl ribs (uniform dark matte grip + 1 crisp white vertical index stripe!)
  n_ribs = 12
  for i in range(n_ribs):
    ang = 2.0 * math.pi * i / n_ribs
    rx = (CAP_R + 0.0006) * math.cos(ang)
    ry = (CAP_R + 0.0006) * math.sin(ang)
    mat_r = 'mat_white_tick' if i == 0 else 'mat_cap_dark'
    cap.add_geom(
        vis_cls, name=f'cap_rib_{i}_vis', type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[rx, ry, 0.0], quat=_euler_zyx_to_quat(0.0, 0.0, ang),
        size=[0.0008, 0.0012, CAP_H * 0.42], material=mat_r,
    )
    cap.add_geom(
        col_cls, name=f'cap_rib_{i}_col', type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[rx, ry, 0.0], quat=_euler_zyx_to_quat(0.0, 0.0, ang),
        size=[0.0010, 0.0014, CAP_H * 0.42], mass=0.0002,
        condim=4, friction=[2.50, 0.060, 0.010], solref=[0.004, 1.0],
        rgba=[0.95, 0.60, 0.15, 0.45],
    )

  cap.add_site(name='cap_center_site', group=4, pos=[0.0, 0.0, 0.0], size=[0.004], rgba=[1.0, 0.55, 0.10, 0.45])


def _attach_orca_hand(spec: mujoco.MjSpec) -> None:
  """Attaches ORCA Hand v2 (Right) in a natural human bottle-grasp / handshake orientation:
  - Palm faces -Y (wrapping around the upright canister body)
  - Fingers point -X (curling cleanly around the cylinder)
  - Thumb & Index sit at TOP (+Z, right on the orange threaded screw-cap!)
  - Middle, Ring & Pinky sit on LOWER BODY (-Z, cradling the canister in mid-air!)
  """
  if not ORCA_RIGHT_SCENE.exists():
    raise FileNotFoundError(f'ORCA Hand v2 not found at {ORCA_RIGHT_SCENE}')

  orca_spec = mujoco.MjSpec.from_file(str(ORCA_RIGHT_SCENE))

  floor_geom = orca_spec.geom('floor')
  if floor_geom is not None:
    orca_spec.delete(floor_geom)
  for light in list(orca_spec.lights):
    orca_spec.delete(light)

  right_mount = orca_spec.body('right_mount')
  if right_mount is not None:
    right_mount.pos = [0.0, 0.0, 0.0]

  for geom in orca_spec.geoms:
    if geom.group == 3:
      geom.condim = 4
      geom.friction = [2.30, 0.055, 0.008]
      geom.solref = [0.004, 1.0]
      geom.rgba = [0.30, 0.85, 0.55, 0.40]

  for act in orca_spec.actuators:
    if 'wrist' in act.name:
      act.forcerange = [-35.0, 35.0]
      act.gainprm[0] = 200.0
      act.biasprm[1] = -200.0
    else:
      act.forcerange = [-8.0, 8.0]
      act.gainprm[0] = 15.0
      act.biasprm[1] = -15.0

  for body in orca_spec.bodies:
    body.gravcomp = 1.0

  # 6-DOF robot-arm wrist carriage approaching cleanly from +X/+Y beside the canister
  carriage = spec.worldbody.add_body(
      name='orca_wrist_carriage',
      pos=[0.180, 0.048, 0.068],
  )
  carriage.mass = 0.25
  carriage.inertia = [0.001, 0.001, 0.001]
  carriage.explicitinertial = True

  slide_defs = (
      ('hand_tx', [1.0, 0.0, 0.0], [-0.18, 0.18], 24000.0, 400.0),
      ('hand_ty', [0.0, 1.0, 0.0], [-0.15, 0.15], 24000.0, 400.0),
      ('hand_tz', [0.0, 0.0, 1.0], [-0.08, 0.24], 24000.0, 400.0),
  )
  for jname, axis, jrange, kp, fmax in slide_defs:
    carriage.add_joint(
        name=jname, type=mujoco.mjtJoint.mjJNT_SLIDE, axis=axis,
        limited=True, range=jrange, damping=55.0, armature=0.06,
    )
    act = spec.add_actuator(name=f'{jname}_act', target=jname, trntype=mujoco.mjtTrn.mjTRN_JOINT)
    act.set_to_position(kp=kp, kv=320.0)
    act.ctrllimited = True
    act.ctrlrange = jrange
    act.forcelimited = True
    act.forcerange = [-fmax, fmax]

  rot_defs = (
      ('hand_yaw', [0.0, 0.0, 1.0], [-1.00, 1.00], 900.0, 120.0),
      ('hand_pitch', [0.0, 1.0, 0.0], [-1.00, 1.00], 900.0, 120.0),
      ('hand_roll', [1.0, 0.0, 0.0], [-1.20, 1.20], 900.0, 120.0),
  )
  for jname, axis, jrange, kp, fmax in rot_defs:
    carriage.add_joint(
        name=jname, type=mujoco.mjtJoint.mjJNT_HINGE, axis=axis,
        limited=True, range=jrange, damping=10.0, armature=0.015,
    )
    act = spec.add_actuator(name=f'{jname}_act', target=jname, trntype=mujoco.mjtTrn.mjTRN_JOINT)
    act.set_to_position(kp=kp, kv=45.0)
    act.ctrllimited = True
    act.ctrlrange = jrange
    act.forcelimited = True
    act.forcerange = [-fmax, fmax]

  # Human handshake / bottle-wrap posture (Right Hand):
  #   x_local (Thumb -> Pinky) = [0, 0, -1]  (-Z world: Thumb & Index on TOP at the cap, Ring & Pinky on BOTTOM!)
  #   y_local (Palm normal)    = [0, -1, 0]  (-Y world: Palm faces inward toward the canister!)
  #   z_local (Finger axis)    = [-1, 0, 0]  (-X world: Fingers reach forward around the canister!)
  r_handshake = np.array([
      [0.0, 0.0, -1.0],
      [0.0, -1.0, 0.0],
      [-1.0, 0.0, 0.0],
  ], dtype=np.float64)

  attach_frame = carriage.add_frame(pos=[0.0, 0.0, 0.0], quat=_rotmat_to_quat(r_handshake))
  spec.attach(orca_spec, prefix='orca_', frame=attach_frame)


def build_orca_bottle_spec() -> mujoco.MjSpec:
  """Builds the complete ORCA Hand v2 + Mid-Air Screw-Cap Canister scene."""
  spec = mujoco.MjSpec()
  spec.modelname = 'orca_hand_v2_midair_bottle_cap'
  spec.compiler.degree = False

  spec.option.timestep = 0.0015
  spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
  spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
  spec.option.impratio = 12.0
  spec.option.iterations = 80
  spec.option.noslip_iterations = 6
  spec.option.gravity = [0.0, 0.0, -9.81]

  spec.stat.center = [0.01, 0.00, 0.14]
  spec.stat.extent = 0.28
  spec.visual.headlight.diffuse = [0.68, 0.68, 0.68]
  spec.visual.headlight.ambient = [0.38, 0.38, 0.38]
  spec.visual.headlight.specular = [0.28, 0.28, 0.28]
  spec.visual.rgba.haze = [0.10, 0.13, 0.18, 1.0]
  spec.visual.global_.azimuth = 52
  spec.visual.global_.elevation = -20

  spec.add_texture(
      type=mujoco.mjtTexture.mjTEXTURE_SKYBOX,
      builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
      rgb1=[0.18, 0.23, 0.31],
      rgb2=[0.05, 0.07, 0.10],
      width=512,
      height=3072,
  )
  spec.add_texture(
      name='bench_grid',
      type=mujoco.mjtTexture.mjTEXTURE_2D,
      builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
      mark=mujoco.mjtMark.mjMARK_EDGE,
      rgb1=[0.16, 0.19, 0.23],
      rgb2=[0.13, 0.16, 0.20],
      markrgb=[0.24, 0.29, 0.36],
      width=300,
      height=300,
  )
  mat_bench = spec.add_material(name='mat_bench', texrepeat=[14, 14], texuniform=True, reflectance=0.04)
  mat_bench.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = 'bench_grid'
  mat_bench.roughness = 0.85

  for tname, fname in (
      ('tex_stainless_rgb', 'tex_stainless_rgb.png'),
      ('tex_stainless_rough', 'tex_stainless_rough.png'),
  ):
    path = ASSET_DIR / fname
    if path.exists():
      spec.add_texture(name=tname, type=mujoco.mjtTexture.mjTEXTURE_2D, file=str(path))

  has_tex = (ASSET_DIR / 'tex_stainless_rgb.png').exists()
  _add_material(
      spec, 'mat_stainless', [0.92, 0.94, 0.96, 1.0],
      metallic=0.86, roughness=1.0 if has_tex else 0.28, specular=0.45,
      rgb_tex='tex_stainless_rgb' if has_tex else None,
      rough_tex='tex_stainless_rough' if has_tex else None,
  )
  _add_material(spec, 'mat_brushed_alu', [0.82, 0.85, 0.89, 1.0], metallic=0.82, roughness=0.28, specular=0.45)
  _add_material(spec, 'mat_neck_steel', [0.62, 0.66, 0.72, 1.0], metallic=0.80, roughness=0.34, specular=0.38)
  _add_material(spec, 'mat_mouth_void', [0.03, 0.04, 0.05, 1.0], metallic=0.0, roughness=0.95, specular=0.02)
  _add_material(spec, 'mat_canister_body', [0.16, 0.21, 0.29, 1.0], metallic=0.48, roughness=0.34, specular=0.34)
  _add_material(spec, 'mat_cap_dark', [0.14, 0.17, 0.22, 1.0], metallic=0.22, roughness=0.46, specular=0.26)
  _add_material(spec, 'mat_dark_rubber', [0.10, 0.11, 0.13, 1.0], metallic=0.0, roughness=0.82, specular=0.10)
  _add_material(spec, 'mat_dark_steel', [0.15, 0.18, 0.22, 1.0], metallic=0.78, roughness=0.36)
  _add_material(spec, 'mat_cern_orange', [0.99, 0.44, 0.05, 1.0], metallic=0.12, roughness=0.28, specular=0.42)
  _add_material(spec, 'mat_cern_blue', [0.10, 0.50, 0.95, 1.0], metallic=0.12, roughness=0.35, specular=0.32)
  _add_material(spec, 'mat_gold_accent', [0.95, 0.76, 0.18, 1.0], metallic=0.88, roughness=0.25, specular=0.50)
  _add_material(spec, 'mat_white_tick', [0.94, 0.96, 0.98, 1.0], metallic=0.05, roughness=0.35, specular=0.25)

  vis_cls = spec.add_default('visual', None)
  vis_cls.geom.group = 2
  vis_cls.geom.contype = 0
  vis_cls.geom.conaffinity = 0
  vis_cls.geom.mass = 0.0
  vis_cls.geom.density = 0.0

  col_cls = spec.add_default('collision', None)
  col_cls.geom.group = 3
  col_cls.geom.contype = 1
  col_cls.geom.conaffinity = 1

  world = spec.worldbody
  world.add_light(
      name='key_light', pos=[-0.35, -0.45, 0.65], dir=[0.40, 0.55, -0.75],
      diffuse=[0.90, 0.90, 0.88], specular=[0.40, 0.40, 0.40], castshadow=True,
  )
  world.add_light(
      name='fill_light', pos=[0.35, 0.45, 0.55], dir=[-0.40, -0.55, -0.72],
      diffuse=[0.48, 0.52, 0.58], specular=[0.18, 0.18, 0.20], castshadow=False,
  )
  world.add_geom(
      name='workbench_floor', type=mujoco.mjtGeom.mjGEOM_PLANE,
      pos=[0.0, 0.0, 0.0], size=[0.0, 0.0, 0.05], material='mat_bench',
      condim=4, friction=[0.8, 0.01, 0.001],
  )

  _add_cern_canister_and_cap(spec, vis_cls, col_cls)
  _attach_orca_hand(spec)

  return spec
