"""Local offline UR5 / ORCA trajectory editor. Run with the MuJoCo Python environment."""
import argparse
import copy
import hashlib
import json
import math
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import tempfile
import threading
import webbrowser

import mujoco as mj
import numpy as np

from simulation import bench
from simulation import rj45_workshop
from vendor.skill import real as orca_real
from workbench_dynamixel import dynamixel_model as dxl
from simulation.bottle_workshop import cap_transition

ROOT = Path(__file__).resolve().parent
UI = ROOT / 'motion_editor'
DRAFTS = ROOT / 'motion_drafts'
TASKS = {'cut': 'Cable cutting', 'screw': 'Screwdriver', 'bottle': 'Bottle cap',
         'drill': 'Drill', 'rj45': 'RJ45', 'rj45_frontal': 'RJ45 frontal', 'thumbs_up': 'Thumbs up'}
LOCK = threading.Lock()


def hardware_limits(hand):
    """UR5 +/-2*pi and ORCA v2 hardware ROM_DEG expressed in simulation sign (rad)."""
    lim = [[-2.0 * math.pi, 2.0 * math.pi] for _ in range(6)]
    for joint in hand:
        lo, hi = orca_real.limits(joint, margin_deg=0.0)
        lim.append([lo, hi])
    return lim


def build_scene(cell):
    """Export visual meshes and hinge axes at zero configuration, in world space."""
    m = cell.model
    d = mj.MjData(m)
    rj45_workshop.reset_workpiece(m, d)
    addresses = [*cell.qarm, *cell.qhand.values()]
    d.qpos[addresses] = 0
    mj.mj_forward(m, d)
    joints = []
    # Each body inherits the nearest upstream controlled hinge.
    owner = [-1] * m.nbody
    for b in range(1, m.nbody):
        owner[b] = owner[m.body_parentid[b]]
        for j in range(m.body_jntadr[b], m.body_jntadr[b] + m.body_jntnum[b]):
            if m.jnt_qposadr[j] not in addresses:
                continue
            index = addresses.index(m.jnt_qposadr[j])
            assert index == len(joints) and m.jnt_type[j] == mj.mjtJoint.mjJNT_HINGE
            joints.append(dict(parent=owner[b], axis=d.xaxis[j].tolist(),
                               pivot=d.xanchor[j].tolist(), limits=m.jnt_range[j].tolist()))
            owner[b] = index

    data = bytearray()
    shapes = []
    bodies = {}
    for i in range(m.ngeom):
        g = m.geom(i)
        b = int(g.bodyid[0])
        if g.group[0] not in (0, 2) or g.name in ('floor', 'kuka_fixed_base') or m.body(b).name == 'kuka_parked':
            continue
        mat = g.matid[0]
        color = m.mat_rgba[mat] if mat >= 0 else g.rgba
        if color[3] < .01:
            continue
        shape = dict(parent=owner[b], color=color[:3].tolist(), size=g.size.tolist(),
                     type=int(g.type[0]), xyz=d.geom_xpos[i].tolist(),
                     rotation=d.geom_xmat[i].tolist(), name=g.name)
        if owner[b] == -1 and m.body_weldid[b] and not m.body(b).name.startswith('ur5_'):
            bodies[b] = dict(xyz=d.xpos[b].tolist(), quat=d.xquat[b].tolist())
            shape['body'] = b
        if g.type[0] == mj.mjtGeom.mjGEOM_MESH:
            k = g.dataid[0]
            a, n = int(m.mesh_vertadr[k]), int(m.mesh_vertnum[k])
            f, count = int(m.mesh_faceadr[k]), int(m.mesh_facenum[k])
            shape.update(offset=len(data), vertices=n, indices=count*3)
            data.extend(m.mesh_vert[a:a+n].astype('<f4').tobytes())
            data.extend(m.mesh_face[f:f+count].astype('<u4').tobytes())
        shapes.append(shape)
    hand_names = list(cell.qhand)
    return dict(joints=joints, hw_limits=hardware_limits(hand_names), bodies=bodies,
                hand=hand_names, shapes=shapes, table=bench.T), bytes(data)


def validate(points, hand):
    def number(x):
        return type(x) in (float, int) and math.isfinite(x)

    if not isinstance(points, list) or not points:
        raise ValueError('A task needs at least one waypoint.')
    for i, p in enumerate(points, 1):
        if not (isinstance(p, dict) and isinstance(p.get('name'), str) and p['name'].strip()
                and number(p.get('duration')) and 0 < p['duration'] <= 3600
                and isinstance(p.get('q_arm'), list) and len(p['q_arm']) == 6
                and isinstance(p.get('hand'), dict) and set(p['hand']) == set(hand)
                and all(number(x) for x in [*p['q_arm'], *p['hand'].values()])):
            raise ValueError(f'Check waypoint {i} for a missing name, invalid time or joint value.')


def read_task(key):
    filename = f'waypoints_{key}.json'
    # The tuned simulation profile never replaces the physical robot's command file.
    source = bench.cfg.waypoint_folder(key)
    original = (ROOT / 'trajectories' / source / filename).read_bytes()
    path = DRAFTS / filename
    draft = path.read_bytes() if path.exists() else b''
    return dict(label=TASKS[key], source=source, original=json.loads(original), saved=bool(draft),
                points=json.loads(draft or original), version=hashlib.sha256(original + draft).hexdigest())


def save(key, body, hand):
    validate(body['points'], hand)
    with LOCK:
        if read_task(key)['version'] != body['version']:
            raise ValueError('File changed elsewhere. Export your edits before reloading.')
        DRAFTS.mkdir(exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=DRAFTS, delete=False, mode='w') as f:
            json.dump(body['points'], f, indent=2, allow_nan=False)
            f.write('\n')
        os.replace(f.name, DRAFTS / f'waypoints_{key}.json')
        return read_task(key)['version']


def motor_specs(key):
    limits = dxl.task_group_currents('rj45' if key == 'rj45_frontal' else key)
    return [dict(joint=j, id=dxl.JOINT_TO_MOTOR_ID[j],
                 limit=dxl.XC430_STALL_CURRENT_MA if j == 'wrist' else limits[j.split('_')[0]])
            for j in dxl.ALL_JOINTS_ORDERED]


def simulate(cell, bodies, key, points):
    """Run the edited joint sequence on an independent MuJoCo data instance."""
    # The controller changes torque limits and inertia. Keep concurrent runs isolated.
    m = copy.copy(cell.model)
    motors = dxl.OrcaDynamixelController(cell, model=m)
    motors.set_group_currents(dxl.task_group_currents('rj45' if key == 'rj45_frontal' else key))
    force_ids = [motors.act_id[j] for j in motors.joints]
    peak_torque = np.zeros(len(force_ids))
    d = mj.MjData(m)
    rj45_workshop.reset_workpiece(m, d)
    cell.pose(d, points[0]['q_arm'], points[0]['hand'])
    mj.mj_forward(m, d)
    controls = [*cell.uarm, *cell.uhand.values()]
    positions = [*cell.qarm, *cell.qhand.values()]
    start = d.qpos[positions].copy()
    ids = list(bodies)
    elapsed = 0.
    z0 = d.body('dewalt_drill').xpos[2]
    peak_lift = peak_trigger = peak_pull = 0.
    thread = 'Thread engaged'
    for p in points:
        if key == 'bottle' and p.get('cap_event'):
            thread = cap_transition(m, d, p['cap_event']) or thread
        target = np.array([*p['q_arm'], *(p['hand'][name] for name in cell.uhand)])
        steps = max(1, round(p['duration'] / m.opt.timestep))
        for step in range(1, steps + 1):
            u = step / steps
            d.ctrl[controls] = start + bench.cell.smooth(u) * (target - start)
            mj.mj_step(m, d)
            cut = bench.update(m, d)
            # Capture peaks even when a load spike falls between display frames.
            np.maximum(peak_torque, np.abs(d.actuator_force[force_ids]), out=peak_torque)
            if step % 40 and step != steps:
                continue
            if any(d.warning.number):
                raise ValueError('MuJoCo reported an unstable run. Check targets and timing.')
            mj.mj_kinematics(m, d)
            metrics = {}
            if key == 'cut':
                info = 'Wire cut' if cut else f'Wire intact · {d.userdata[0]:.1f} N'
            elif key == 'screw':
                info = f"Bolt turn {math.degrees(d.joint('sw_screw').qpos[0]):.1f}°"
            elif key == 'drill':
                peak_lift = max(peak_lift, (d.body('dewalt_drill').xpos[2]-z0)*1000)
                peak_trigger = max(peak_trigger, d.joint('dewalt_trigger_slide').qpos[0]*1000)
                info = f'Peak lift {peak_lift:.0f} mm · Trigger {peak_trigger:.1f} mm'
            elif key in ('rj45', 'rj45_frontal'):
                metrics = rj45_workshop.rj45_metrics(m, d)
                peak_pull = max(peak_pull, metrics['pull_mm'])
                metrics.update(peak_pull_mm=peak_pull, reseated=peak_pull > 18 and metrics['seated_c0'])
                if metrics['seated_c0']:
                    state = 'Replugged' if metrics['reseated'] else 'Seated'
                else:
                    state = 'Unplugged' if metrics['unplugged'] else 'Unseated'
                info = f"{state} · {metrics['pull_mm']:.1f} mm · Latch {metrics['latch_deg']:.1f}°"
            elif key == 'bottle':
                turn = math.degrees(d.joint('cap_hinge').qpos[0])
                gap = float(np.linalg.norm(d.body('cap_body').xpos - d.site('neck_top_site').xpos))*1000
                metrics = dict(turn_deg=turn, cap_to_neck_mm=gap, thread=thread)
                info = f'Cap {turn:.1f}° · {thread}'
                if thread == 'Detached':
                    info += f' · {gap:.1f} mm from neck'
            else:
                info = f'{d.ncon} contacts'
            telemetry = motors.get_telemetry(d)
            peaks = [dxl.current_ma_from_joint_torque(row.joint, tau, row.goal_current_ma)
                     for row, tau in zip(telemetry, peak_torque)]
            yield dict(**metrics, currents=[round(row.present_current_ma, 1) for row in telemetry],
                       peaks=np.round(peaks, 1).tolist(),
                       saturated=[row.motor_id for row in telemetry if row.saturated],
                       t=elapsed + u*p['duration'], q=d.qpos[positions].tolist(), info=info,
                       bodies=np.column_stack((d.xpos[ids], d.xquat[ids])).round(7).tolist())
        start = target
        elapsed += p['duration']


def _mat_to_rpy_deg(mat: np.ndarray) -> list[float]:
    R = mat.reshape(3, 3)
    sp = float(np.clip(-R[2, 0], -1.0, 1.0))
    pitch = math.asin(sp)
    if abs(sp) < 0.999999:
        roll = math.atan2(float(R[2, 1]), float(R[2, 2]))
        yaw = math.atan2(float(R[1, 0]), float(R[0, 0]))
    else:
        roll = math.atan2(float(-R[1, 2]), float(R[1, 1]))
        yaw = 0.0
    return [math.degrees(roll), math.degrees(pitch), math.degrees(yaw)]


def _rpy_deg_to_quat(rpy_deg) -> np.ndarray:
    r, p, y = (math.radians(float(v)) for v in rpy_deg)
    cr, sr = math.cos(r), math.sin(r)
    cp, sp = math.cos(p), math.sin(p)
    cy, sy = math.cos(y), math.sin(y)
    R = np.array([
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp, cp * sr, cp * cr],
    ], dtype=float)
    q = np.zeros(4)
    mj.mju_mat2Quat(q, R.ravel())
    return q


def tcp_fk(cell, q_arm) -> dict:
    q = np.asarray(q_arm, dtype=float)
    if q.shape != (6,) or not np.all(np.isfinite(q)):
        raise ValueError('q_arm must contain six finite numbers.')
    d = mj.MjData(cell.model)
    cell.pose(d, q, {})
    mj.mj_kinematics(cell.model, d)
    pos, quat = cell.mount_pose(d)
    mat = np.zeros(9)
    mj.mju_quat2Mat(mat, quat)
    rpy = _mat_to_rpy_deg(mat)
    return dict(xyz_mm=[round(float(v * 1000.0), 2) for v in pos],
                rpy_deg=[round(float(v), 2) for v in rpy])


def tcp_ik(cell, q_seed, xyz_mm, rpy_deg) -> dict:
    seed = np.asarray(q_seed, dtype=float)
    xyz = np.asarray(xyz_mm, dtype=float)
    rpy = np.asarray(rpy_deg, dtype=float)
    if seed.shape != (6,) or xyz.shape != (3,) or rpy.shape != (3,):
        raise ValueError('Expected 6-element q_arm, 3-element xyz_mm, and 3-element rpy_deg.')
    if not (np.all(np.isfinite(seed)) and np.all(np.isfinite(xyz)) and np.all(np.isfinite(rpy))):
        raise ValueError('Non-finite TCP IK input.')
    d = mj.MjData(cell.model)
    sol = cell.ik(d, xyz / 1000.0, _rpy_deg_to_quat(rpy), seed)
    if sol is None:
        return dict(error='Target TCP is unreachable or outside UR5 joint limits.')
    return dict(q_arm=[float(v) for v in sol], tcp=tcp_fk(cell, sol))


class Editor(BaseHTTPRequestHandler):
    def respond(self, obj, content='application/json', status=200):
        raw = obj if isinstance(obj, bytes) else json.dumps(obj, allow_nan=False).encode()
        self.send_response(status)
        self.send_header('Content-Type', content)
        self.send_header('Content-Length', str(len(raw)))
        self.send_header('Cache-Control', 'no-store')
        self.send_header('Content-Security-Policy', "default-src 'self'; style-src 'self' 'unsafe-inline'; frame-ancestors 'none'")
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        if self.path == '/data':
            return self.respond(dict(scene=self.server.scene, motors={k: motor_specs(k) for k in TASKS}, tasks={k: read_task(k) for k in TASKS}))
        if self.path == '/geometry':
            return self.respond(self.server.geometry, 'application/octet-stream')
        files = {'/': 'index.html', '/style.css': 'style.css', '/app.js': 'app.js',
                 '/scene.js': 'scene.js', '/lib/three.js': 'lib/three.js',
                 '/lib/OrbitControls.js': 'lib/OrbitControls.js'}
        if self.path not in files:
            return self.send_error(404)
        path = UI / files[self.path]
        self.respond(path.read_bytes(), {'.html': 'text/html', '.css': 'text/css',
                                         '.js': 'text/javascript'}[path.suffix] + '; charset=utf-8')

    def do_POST(self):
        is_tcp = self.path in ('/tcp/fk', '/tcp/ik')
        run = self.path.startswith('/simulate/')
        key = self.path.split('/')[-1]
        if ((not is_tcp and (self.path not in ('/save/' + key, '/simulate/' + key) or key not in TASKS))
                or self.headers.get('Origin') != self.server.url
                or self.headers.get('Content-Type') != 'application/json'):
            return self.send_error(403)
        try:
            size = int(self.headers['Content-Length'])
            if not 0 < size <= 4_000_000:
                raise ValueError('Invalid draft size.')
            body = json.loads(self.rfile.read(size))
            if self.path == '/tcp/fk':
                return self.respond(tcp_fk(self.server.cell, body['q_arm']))
            if self.path == '/tcp/ik':
                res = tcp_ik(self.server.cell, body['q_arm'], body['xyz_mm'], body['rpy_deg'])
                return self.respond(res, status=200 if 'q_arm' in res else 422)
            if run:
                points = body['points']
                validate(points, self.server.scene['hand'])
                if sum(p['duration'] for p in points) > 180:
                    raise ValueError('Physics runs are limited to three minutes.')
                self.send_response(200)
                self.send_header('Content-Type', 'application/x-ndjson')
                self.end_headers()
                try:
                    for frame in simulate(self.server.cell, self.server.scene['bodies'], key, points):
                        self.wfile.write(json.dumps(frame, allow_nan=False).encode() + b'\n')
                except (BrokenPipeError, ConnectionResetError):
                    return
                except Exception as exc:
                    self.wfile.write(json.dumps(dict(error=str(exc))).encode() + b'\n')
                return
            self.respond(dict(version=save(key, body, self.server.scene['hand'])))
        except (OSError, ValueError, TypeError, KeyError, OverflowError) as exc:
            self.respond(dict(error=str(exc)), status=400)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=8808)
    parser.add_argument('--no-browser', action='store_true')
    args = parser.parse_args()
    with ThreadingHTTPServer(('127.0.0.1', args.port), Editor) as server:
        server.cell = rj45_workshop.Cell()
        server.scene, server.geometry = build_scene(server.cell)
        server.url = f'http://127.0.0.1:{server.server_port}'
        print(f'ORCA motion editor — {server.url}', flush=True)
        if not args.no_browser:
            webbrowser.open(server.url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == '__main__':
    main()
