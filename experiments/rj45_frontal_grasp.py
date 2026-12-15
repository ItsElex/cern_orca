"""Eleven-port frontal pinch experiment. Run with MUJOCO_GL=egl."""
import argparse
from unittest.mock import patch
from collections import Counter
import json
import os
from pathlib import Path
import sys

os.environ.setdefault('MUJOCO_GL', 'egl')
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from simulation import bench, rj45_workshop as rw
from vendor.skill.real import ROM_DEG, to_real
from workbench_dynamixel.test_sim2real_gauntlet import CASES
from workbench_dynamixel.test_dynamixel_5stations import _reset, OrcaDynamixelController

PORTS = {('R' if i < 0 else 'L')+str(abs(i)): i for i in range(-5,6) if i}
TASK = ROOT / 'trajectories/simulation/waypoints_rj45.json'
FRONTAL = TASK.with_name('waypoints_rj45_frontal.json')


def crowded():
    c = rw.Cell()
    spec = c.spec
    pitch = rw.PORT_PITCH
    # Shorten both end walls and repeat the C0-to-L1 socket spacing.
    for i, shift in [(0, -5), (2, 4)]:
        wall = spec.geom(f'rj45_divider_{i}_col')
        wall.pos[1] += shift*pitch/2
        wall.size[1] -= abs(shift)*pitch/2
    sw = wall.parent
    for g in list(sw.geoms):
        if g.name.startswith('rj45_L1_') or g.name == 'rj45_divider_1_col':
            offsets = (-6,-5,-4,-3,-2,1,2,3,4) if g.name.startswith('rj45_L1_') else (-5,-4,-3,-2,-1,1,2,3,4)
            for dy in offsets:
                sw.add_geom(name=f'{g.name}_{dy}', type=g.type, group=g.group,
                            pos=g.pos+[0,dy*pitch,0], size=g.size, friction=g.friction, solref=g.solref)

    # Continuous face with a cutout for the moving C0 plug.
    for side in (-1,1):
        sw.add_geom(name=f'rack_{side}', type=mj.mjtGeom.mjGEOM_BOX,
                    pos=[-.001,side*.060925,.145], size=[.001,.054075,.022],
                    material='rj45_switch_chassis')
    for z,h in ((.132275,.009275),(.1606,.0064)):
        sw.add_geom(name=f'rack_{z}', type=mj.mjtGeom.mjGEOM_BOX,
                    pos=[-.001,0,z], size=[.001,.00685,h], material='rj45_switch_chassis')
    for port, idx in PORTS.items():
        p = rw.sw_to_world([rw.PLUG_SEATED_X, idx*pitch, rw.RJ45_PORT_Z_LOCAL])
        plug = spec.worldbody.add_body(name=port, pos=p, quat=rw.RJ45_QUAT)
        for source, body in [('rj45_plug', plug), ('rj45_latch', plug.add_body(
                name=port+'_latch', pos=spec.body('rj45_latch').pos))]:
            for g in spec.body(source).geoms:
                body.add_geom(name=port+'_'+g.name, type=g.type, meshname=g.meshname,
                              group=g.group, material=g.material, contype=g.contype,
                              conaffinity=g.conaffinity, priority=g.priority,
                              condim=g.condim, friction=g.friction, solref=g.solref)
        # Two rounded bends joined by a vertical drop, then run back toward the switch on the bench.
        a = spec.body('rj45_cable_0').pos.copy()
        angles = np.deg2rad([10, 33, 56, 78])
        angles[0] = np.arcsin((rw.RJ45_PORT_Z_LOCAL+a[2]-.0031-.040)/.040
                              - np.sin(angles[1:]).sum())
        for i, angle in enumerate([*angles, np.pi/2, np.pi/2, *(np.pi-angles[::-1]), *([np.pi]*4)]):
            b = a + .020*np.array([np.cos(angle), 0, -np.sin(angle)])
            plug.add_geom(name=f'{port}_cable_{i}', type=mj.mjtGeom.mjGEOM_CAPSULE,
                          fromto=[*a,*b], size=[.0031], material='rj45_cable_blue',
                          friction=[1.8 if i <= 2 else .7,.03,.002], condim=4,
                          priority=int(i <= 2), solref=[.006,1])
            a = b
    spec.visual.global_.offwidth = 900
    spec.visual.global_.offheight = 720
    c.model = spec.compile()
    return c


def replay(c, seq, current, bias=0.):
    delta = np.deg2rad(bias)
    hand = list(c.uhand.values())
    m = c.model
    dxl = OrcaDynamixelController(c, default_finger_current_ma=current, wrist_pwm_frac=1., model=m)
    dxl.set_group_currents({j: 350 if current == 550 and j == 'index' else current
                            for j in ('thumb','index','middle','ring','pinky')})
    d = mj.MjData(m)
    _reset(c,m,d)
    c.pose(d,seq[0]['q_arm'],seq[0]['hand'])
    mj.mj_forward(m,d)
    controls = [*c.uarm,*c.uhand.values()]
    start = d.qpos[[*c.qarm,*c.qhand.values()]].copy()
    cable = [m.geom(f'rj45_cable_{i}_col').id for i in range(14)]
    radius, half = m.geom_size[cable,:2].T
    names = [m.geom(i).name for i in range(m.ngeom)]
    bodies = [m.body(i).name for i in m.geom_bodyid]
    neighbors = {i for i,n in enumerate(names) if bodies[i] == "rj45_switch" or n.partition("_")[0] in PORTS}
    closest = (np.inf, "")
    hits = Counter()
    passive = Counter()
    peak = latch = press = passive_depth = 0.
    gap = np.inf
    frame = None
    for wp in [*seq,dict(seq[-1],duration=500*m.opt.timestep)]:
        target = np.array([*wp['q_arm'],*(wp['hand'][j] for j in c.uhand)])
        n = max(1,round(wp['duration']/m.opt.timestep))
        for k in range(1,n+1):
            d.ctrl[controls] = start + bench.cell.smooth(k/n)*(target-start)
            if bias:
                d.ctrl[hand] += delta
            mj.mj_step(m,d)
            if bias:
                d.ctrl[hand] -= delta
            bench.update(m,d)
            xy = d.geom_xpos[cable,:2]-bench.cell.ROTARY_XY
            axis = d.geom_xmat[cable,2:6:3]
            t = -(xy*axis).sum(1)/np.maximum((axis*axis).sum(1),1e-12)
            nearest = xy+axis*np.clip(t,-half,half)[:,None]
            gap = min(gap,(np.linalg.norm(nearest,axis=1)-radius).min()-bench.cell.ROTARY_R)
            mt = rw.rj45_metrics(m,d)
            if frame is None or mt['pull_mm'] > peak:
                peak = mt['pull_mm']
                frame = d.qpos.copy()
            latch = max(latch,mt['latch_deg'])
            for con in d.contact:
                a,b = con.geom
                if b in neighbors:
                    a,b = b,a
                if a in neighbors and names[a][:2] in PORTS and b in cable:
                    passive[names[a][:2],bodies[b]] += 1
                    passive_depth = max(passive_depth,-con.dist)
                if a in neighbors and bodies[b].startswith(('orca_', 'ur5_')):
                    closest = min(closest, (con.dist, (names[a], bodies[b], wp["name"])))
                    hits[names[a],bodies[b]] += 1
            if wp["name"] == "Press latch":
                press = max(press, mt["latch_deg"])
        start = target
    mj.mj_forward(m,d)
    end = rw.rj45_metrics(m,d)
    brushes = sum(count for (name, _), count in hits.items() if "_cable_" in name)
    passed = (not d.warning.number.any() and np.isfinite(d.qpos).all()
              and sum(hits.values()) == brushes and peak >= 35 and latch > 10 and end["seated_c0"]
              and abs(end["pull_mm"]) < 1 and gap >= .085)
    print(current, "PASS" if passed else "FAIL", dict(robot=sum(hits.values()), rigid=sum(hits.values())-brushes, neighbor_cable=brushes,
          closest_contact_mm=closest[0]*1000 if hits else None, pair=closest[1], cable=sum(passive.values()),
          cable_depth_mm=passive_depth*1000, press_deg=press, peak_mm=peak, latch_deg=latch,
          end_mm=end["pull_mm"], seated=end["seated_c0"], rotary_mm=gap*1000),flush=True)
    d.qpos[:] = frame
    mj.mj_forward(m,d)
    axis = (d.body("orca_right_base").xpos-d.body("orca_right_carpals").xpos) @ rw.RJ45_ROT
    print("palm pitch and yaw (deg)",np.degrees([np.arctan2(axis[2],np.linalg.norm(axis[:2])),np.arctan2(axis[1],axis[0])]))
    for finger in ("thumb","index"):
        ids = [i for i,b in enumerate(bodies) if finger in b and m.geom_contype[i]]
        for group in (cable,[m.geom("rj45_latch_paddle_col" if finger=="thumb" else "rj45_boot_col").id],neighbors):
            print(finger,min((1000*mj.mj_geomDistance(m,d,i,j,.1,None),names[j]) for i in ids for j in group if m.geom_contype[j]))
    return frame, passed


def validate(c, seq):
    indices = c.model.actuator_trnid[[*c.uarm,*c.uhand.values()],0]
    lo, hi = c.model.jnt_range[indices].T
    for w in seq:
        q = np.array([*w['q_arm'], *(w['hand'][j] for j in c.qhand)])
        if not np.all((lo < q) & (q < hi)):
            raise ValueError(w['name'], 'MuJoCo joint range')
        for j,v in to_real(w['hand']).items():
            a,b = ROM_DEG[j]
            if not a < v < b:
                raise ValueError(w['name'], j, v)


def trial(c, seq, x=0., y=0., friction=1., mass=1., bias=0.):
    m = c.model
    fields = (m.body_pos, m.qpos0, m.geom_friction, m.body_mass, m.body_inertia)
    saved = [a.copy() for a in fields]
    try:
        if x or y:
            for name in ('rj45_switch', 'rj45_plug', *PORTS):
                m.body(name).pos[:2] += (x, y)
            q = m.joint('rj45_plug_free').qposadr[0]
            m.qpos0[q:q+2] += (x, y)
        m.geom_friction[:, 0] *= friction
        payload = m.body_rootid == m.body('rj45_plug').id
        m.body_mass[payload] *= mass
        m.body_inertia[payload] *= mass
        if x or y or mass != 1:
            mj.mj_setConst(m, mj.MjData(m))
        with patch.object(rw, 'RJ45_ORIGIN', rw.RJ45_ORIGIN + (x, y, 0.)):
            return replay(c, seq, 550, bias)[1]
    finally:
        for field, value in zip(fields, saved):
            field[:] = value
        if x or y or mass != 1:
            mj.mj_setConst(m, mj.MjData(m))


def render(m, frame):
    d = mj.MjData(m)
    d.qpos[:] = frame
    mj.mj_forward(m,d)
    cam = mj.MjvCamera()
    out = Image.new('RGB',(1808,792),'#101923')
    draw = ImageDraw.Draw(out)
    font = ImageFont.truetype('DejaVuSans-Bold.ttf',25)
    m.vis.headlight.ambient[:] = .52
    with mj.Renderer(m,720,900) as renderer:
        for i,(title,az,el) in enumerate([('C0   /   Peak unplug   ·   550 mA',148,-17),('Approach axis   /   Overhead',90,-89)]):
            cam.lookat[:] = rw.sw_to_world([.063 if not i else .12,0,.15])
            cam.distance,cam.azimuth,cam.elevation = (.21 if not i else .39),az,el
            renderer.update_scene(d,camera=cam)
            out.paste(Image.fromarray(renderer.render()),(908*i,72))
            draw.text((908*i+25,19),title,font=font,fill='white')
    (ROOT/"renders").mkdir(exist_ok=True)
    out.save(ROOT/'renders/rj45_frontal_comparison.png')

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gauntlet", action="store_true", help="Run the ten grip_550mA rack trials")
    args = parser.parse_args()
    cell = crowded()
    waypoints = json.loads(FRONTAL.read_text())
    validate(cell,waypoints)
    if args.gauntlet:
        score = 0
        for label, params in CASES.items():
            print(label, end=" ", flush=True)
            score += trial(cell, waypoints, **params)
        print(f"grip_550mA {score}/{len(CASES)}")
        sys.exit(int(score != len(CASES)))
    results = [replay(cell,waypoints,current) for current in (300,550,750)]
    render(cell.model,results[1][0])
    sys.exit(int(not all(ok for _,ok in results)))
