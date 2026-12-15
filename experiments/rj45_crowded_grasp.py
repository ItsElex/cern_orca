"""Offline crowded switch audit. Run with MUJOCO_GL=egl."""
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
from workbench_dynamixel.test_dynamixel_5stations import _reset, OrcaDynamixelController

PORTS = {'R3': -3, 'R2': -2, 'R1': -1, 'L1': 1, 'L2': 2, 'L3': 3}
TASK = ROOT / 'trajectories/simulation/waypoints_rj45.json'
VERTICAL = TASK.with_name('waypoints_rj45_vertical.json')


def crowded():
    c = rw.Cell()
    spec = c.spec
    pitch = rw.PORT_PITCH
    # Shorten both end walls and repeat the C0-to-L1 socket spacing.
    for i, shift in [(0, -3), (2, 2)]:
        wall = spec.geom(f'rj45_divider_{i}_col')
        wall.pos[1] += shift*pitch/2
        wall.size[1] -= abs(shift)*pitch/2
    sw = wall.parent
    for g in list(sw.geoms):
        if g.name.startswith('rj45_L1_') or g.name == 'rj45_divider_1_col':
            offsets = (-4, -3, -2, 1, 2) if g.name.startswith('rj45_L1_') else (-3, -2, -1, 1, 2)
            for dy in offsets:
                sw.add_geom(name=f'{g.name}_{dy}', type=g.type, group=g.group,
                            pos=g.pos+[0,dy*pitch,0], size=g.size, friction=g.friction, solref=g.solref)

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


def replay(c, seq, current):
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
    neighbors = {i for i,n in enumerate(names) if n.partition('_')[0] in PORTS}
    hits = Counter()
    passive = Counter()
    peak = latch = depth = passive_depth = 0.
    gap = np.inf
    frame = None
    for wp in [*seq,dict(seq[-1],duration=500*m.opt.timestep)]:
        target = np.array([*wp['q_arm'],*(wp['hand'][j] for j in c.uhand)])
        n = max(1,round(wp['duration']/m.opt.timestep))
        for k in range(1,n+1):
            d.ctrl[controls] = start + bench.cell.smooth(k/n)*(target-start)
            mj.mj_step(m,d)
            bench.update(m,d)
            xy = d.geom_xpos[cable,:2]-bench.cell.ROTARY_XY
            axis = d.geom_xmat[cable,2:6:3]
            t = -(xy*axis).sum(1)/np.maximum((axis*axis).sum(1),1e-12)
            nearest = xy+axis*np.clip(t,-half,half)[:,None]
            gap = min(gap,(np.linalg.norm(nearest,axis=1)-radius).min()-bench.cell.ROTARY_R)
            mt = rw.rj45_metrics(m,d)
            peak = max(peak,mt['pull_mm'])
            latch = max(latch,mt['latch_deg'])
            for con in d.contact:
                a,b = con.geom
                if b in neighbors:
                    a,b = b,a
                if a in neighbors and bodies[b].startswith("rj45_"):
                    passive[names[a][:2],bodies[b]] += 1
                    passive_depth = max(passive_depth,-con.dist)
                if a in neighbors and bodies[b].startswith(('orca_', 'ur5_')):
                    hits[names[a],bodies[b]] += 1
                    depth = max(depth,-con.dist)
            if wp["name"] == "Press latch" and k == n:
                frame = d.qpos.copy()
        start = target
    mj.mj_forward(m,d)
    end = rw.rj45_metrics(m,d)
    print(current,sum(hits.values()),depth*1000,peak,latch,end['pull_mm'],end['seated_c0'],gap*1000,sum(passive.values()),passive_depth*1000,hits,passive,flush=True)
    print({p: sum(v for (g, _), v in hits.items() if g.startswith(p)) for p in PORTS})
    return frame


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


def comparison(m, frames):
    cam = mj.MjvCamera()
    cam.lookat[:] = rw.sw_to_world([.031,0,.145])
    cam.distance, cam.azimuth, cam.elevation = .217, 69, -25
    d = mj.MjData(m)
    out = Image.new('RGB',(1808,820),'#101923')
    title = ImageFont.truetype('DejaVuSans-Bold.ttf',32)
    label = ImageFont.truetype('DejaVuSans.ttf',21)
    with mj.Renderer(m,720,900) as renderer:
        for i,(name,q) in enumerate(zip(('Current side pinch','Top-bottom vertical pinch'),frames)):
            d.qpos[:] = q
            mj.mj_forward(m,d)
            renderer.update_scene(d,camera=cam)
            panel = Image.fromarray(renderer.render())
            draw = ImageDraw.Draw(panel)
            # Project actual hand-neighbor contact locations, including occluded ones.
            left,right = renderer.scene.camera
            eye = (left.pos+right.pos)/2
            f = left.forward
            up = left.up
            scale = 720*left.frustum_near/(left.frustum_top-left.frustum_bottom)
            count = 0
            for con in d.contact:
                names = [m.body(m.geom_bodyid[g]).name for g in con.geom]
                if not (any(n.partition('_')[0] in PORTS for n in names)
                        and any(n.startswith(('orca_', 'ur5_')) for n in names)):
                    continue
                count += 1
                v = con.pos-eye
                x = 450+scale*(v@np.cross(f,up))/(v@f)
                y = 360-scale*(v@up)/(v@f)
                draw.ellipse((x-11,y-11,x+11,y+11),outline='#ff423d',width=5)
                draw.ellipse((x-6,y-6,x+6,y+6),outline='white',width=2)
            x = i*908
            out.paste(panel,(x,100))
            header = ImageDraw.Draw(out)
            header.text((x+26,12),name,font=title,fill='white')
            header.text((x+26,58),f'550 mA   /   End of latch press   /   {count} neighbor contacts in frame',
                        font=label,fill='#ff928a' if count else '#62e8c4')
    path = ROOT/'renders/rj45_crowded_comparison.png'
    path.parent.mkdir(exist_ok=True)
    out.save(path)


if __name__ == '__main__':
    cell = crowded()
    tasks = [json.loads(path.read_text()) for path in (TASK,VERTICAL)]
    validate(cell,tasks[1])
    print('mA contacts penetration_mm pk_pull_mm pk_latch_deg end_pull_mm seated_c0 '
          'clearance_mm C0_contacts C0_penetration_mm robot_pairs C0_pairs')
    for ma in (550,300,750):
        frames = []
        for name,seq in zip(('Current','Vertical'),tasks):
            print(name,end=' ')
            frames.append(replay(cell,seq,ma))
        if ma == 550:
            comparison(cell.model,frames)
