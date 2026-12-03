"""MuJoCo Studio preview of the CAD table with a fixed UR5 CB3 and an active ORCA hand."""

from dataclasses import dataclass
import math
from pathlib import Path

import mujoco
from mujoco.studio import messages, plugin
from mujoco.studio.app import plugins as app_plugins
import numpy as np


ROOT = Path(__file__).resolve().parent
ASSETS = ROOT / 'simulation_assets'
UR5 = ASSETS / 'ur5_cb3' / 'ur5_cb3.urdf'
_LOCAL_ORCA = ROOT.parent / 'orcahand_description' / 'v2' / 'scene_right.xml'
ORCA = _LOCAL_ORCA if _LOCAL_ORCA.exists() else (
    ROOT.parent / 'scratch' / 'orca-nova2-workbench' / 'assets'
    / 'orcahand_description' / 'v2' / 'scene_right.xml'
)
TABLE_Z = 0.960608887
UR5_BASE = (0.494728, -0.295777, TABLE_Z + 0.025)
KUKA_BASE = (-0.575272, -0.295777, TABLE_Z + 0.025)
KUKA_PARK_YAW_DEG = -100
# Visualization posture. Change these six angles to reposition the arm.
UR5_PREVIEW_ANGLES = np.deg2rad([145, -90, 90, -90, -90, 0])
imgui = app_plugins.imgui


def add_visual(body, spec, name, file, color):
    spec.add_mesh(name=name, file=str(file))
    body.add_geom(
        name=name, type=mujoco.mjtGeom.mjGEOM_MESH, meshname=name, rgba=color,
        contype=0, conaffinity=0,
    )


def build_spec() -> mujoco.MjSpec:
    spec = mujoco.MjSpec()
    spec.modelname = 'UR5 CB3 + ORCA hand preview'
    spec.compiler.fusestatic = False
    spec.option.timestep = 0.002
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.stat.center = [0.0, 0.0, 0.95]
    spec.stat.extent = 2.0
    world = spec.worldbody
    world.add_geom(
        name='floor', type=mujoco.mjtGeom.mjGEOM_PLANE, size=[3, 3, 0.1],
        rgba=[0.22, 0.25, 0.28, 1],
    )
    world.add_light(pos=[0, 0, 3], dir=[0, 0, -1], diffuse=[0.8, 0.8, 0.8])
    add_visual(world, spec, 'cobot_table', ASSETS / 'cobot_station_visual.obj', [0.65, 0.69, 0.74, 1])
    kuka_color = [0.85, 0.36, 0.13, 1]
    add_visual(world, spec, 'kuka_fixed_base', ASSETS / 'kuka_fixed_base.obj', kuka_color)
    half_yaw = math.radians(KUKA_PARK_YAW_DEG) / 2
    parked_kuka = world.add_body(
        name='kuka_parked', pos=KUKA_BASE,
        quat=[math.cos(half_yaw), 0, 0, math.sin(half_yaw)],
    )
    add_visual(parked_kuka, spec, 'kuka_upper_links', ASSETS / 'kuka_upper_links.obj', kuka_color)
    world.add_geom(
        name='tabletop_collision', type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[-0.09, 0.0, TABLE_Z - 0.02], size=[0.84, 0.405, 0.02],
        rgba=[0, 0, 0, 0],
    )

    arm = mujoco.MjSpec.from_file(str(UR5))
    for mesh in arm.meshes:
        mesh.file = str(UR5.parent / mesh.file)
    for joint, angle in zip(list(arm.joints), UR5_PREVIEW_ANGLES, strict=True):
        # All UR5 hinge anchors in this import coincide with their body origins.
        if np.any(joint.pos):
            raise ValueError(f'Unexpected hinge anchor for {joint.name}')
        turn = np.empty(4)
        orientation = np.empty(4)
        mujoco.mju_axisAngle2Quat(turn, joint.axis, angle)
        mujoco.mju_mulQuat(orientation, joint.parent.quat, turn)
        joint.parent.quat = orientation
        arm.delete(joint)
    for geom in arm.geoms:
        geom.rgba = [0.64, 0.71, 0.79, 1]
    spec.attach(arm, frame=world.add_frame(pos=UR5_BASE), prefix='ur5_')

    hand = mujoco.MjSpec.from_file(str(ORCA))
    for mesh in hand.meshes:
        mesh.file = str(ORCA.parent / mesh.file)
    floor = hand.geom('floor')
    if floor is not None:
        hand.delete(floor)
    for light in list(hand.lights):
        hand.delete(light)
    mount = hand.body('right_mount')
    mount.pos = [0, 0, 0]
    mount.alt.type = mujoco.mjtOrientation.mjORIENTATION_QUAT
    mount.quat = [1, 0, 0, 0]
    tool = spec.body('ur5_tool0')
    tool.add_geom(
        name='preview_adapter', type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        pos=[0, 0, 0.018], size=[0.042, 0.018], rgba=[0.16, 0.17, 0.19, 1],
        contype=0, conaffinity=0,
    )
    spec.attach(hand, frame=tool.add_frame(pos=[0, 0, 0.036]), prefix='orca_')
    spec.add_exclude(bodyname1='ur5_wrist_3_link', bodyname2='orca_right_forearm')
    return spec


@dataclass(frozen=True)
class HandControls(messages.Snapshot):
    values: tuple[tuple[str, float, float, float], ...] = ()


@dataclass(frozen=True)
class SetHandJoint(messages.Event):
    name: str
    angle: float


class SimPlugin(plugin.SimPlugin):
    latest = None
    ticks = 0

    @messages.handler
    def on_load(self, event: messages.LoadModelEvent) -> bool:
        if event.path:
            return False
        self.handle.set_model(build_spec(), watch=[str(UR5), str(ORCA), str(Path(__file__).resolve())])
        return True

    @messages.handler
    def on_hot_reload(self, event: messages.HotReloadEvent) -> None:
        if self in event.plugins:
            self.handle.reload()

    @messages.handler
    def on_joint(self, event: SetHandJoint) -> None:
        self.latest = event

    @messages.handler
    def on_step(self, event: messages.PreStepEvent) -> None:
        command, self.latest = self.latest, None
        if command is not None and math.isfinite(command.angle):
            actuator = event.model.actuator(command.name).id
            low, high = event.model.actuator_ctrlrange[actuator]
            event.data.ctrl[actuator] = np.clip(command.angle, low, high)
        self.ticks += 1
        if self.ticks % 16 == 0:
            values = tuple(
                (event.model.actuator(i).name, float(event.data.ctrl[i]), *map(float, bounds))
                for i, bounds in enumerate(event.model.actuator_ctrlrange)
            )
            self.handle.send_to_viewer(HandControls(values))


class ViewerPlugin(plugin.ViewerPlugin):
    controls = HandControls()

    @messages.handler
    def on_controls(self, snapshot: HandControls) -> None:
        self.controls = snapshot

    @messages.handler
    def on_build_gui(self, event: messages.BuildGuiEvent) -> None:
        imgui.SetNextWindowSize(imgui.Vec2(260, 475), int(imgui.Cond.Once))
        visible, _ = imgui.Begin('ORCA Hand Controls', True)
        try:
            if not visible:
                return
            for name, angle, low, high in reversed(self.controls.values):
                label = name.removeprefix('orca_right_').removesuffix('_actuator')
                imgui.SetNextItemWidth(124)
                changed, target = imgui.SliderFloat(label, angle, low, high)
                if changed:
                    self.viewer.send_to_sim(SetHandJoint(name, target))
        finally:
            imgui.End()
