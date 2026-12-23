"""Passive UR5 station capture and offline translation of nominal waypoint files."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import config as cfg
from hardware.ur5_slow_move import read_rt_state, check_safety, JOINT_LIMIT_RAD
from simulation import bench, bottle_workshop as bottle, drill_workshop as drill, rj45_workshop as rj
from vendor.skill.real import ROM_DEG, to_real

# First and last fully local poses, touch reference, expected length.
# Both tools travel between fixtures on a common plate.
TASKS = {
    'cut': ('approach', 'clear', 'there', 21),
    'screw': ('approach', 'clear', 'there', 54),
    'bottle': ('Ready', 'Open palm', 'Position palm', 116),
    'drill': ('Pre-Grasp', 'Retreat', 'Approach', 15),
    'rj45': ('Approach', 'Clear', 'Grasp', 34),
}
BASE = np.array(bench.cell.preview.UR5_BASE)


def source(task):
    path = ROOT / 'trajectories' / cfg.waypoint_folder(task) / f'waypoints_{task}.json'
    return json.loads(path.read_text())


def offset(xyz, allow=False):
    v = np.asarray(xyz, float)
    if v.shape != (3,) or not np.isfinite(v).all():
        raise ValueError('Expected three finite offsets in m')
    if np.linalg.norm(v) > .030 and not allow:
        raise ValueError('Offset exceeds 30 mm')
    return v


def pose(c, d, q):
    q = np.asarray(q, float)
    lo, hi = c.model.jnt_range[c.model.dof_jntid[c.varm]].T
    if q.shape != (6,) or not np.all((lo <= q) & (q <= hi) & (abs(q) <= JOINT_LIMIT_RAD)):
        raise ValueError('Invalid UR5 joints')
    d.qpos[c.qarm] = q
    mujoco.mj_kinematics(c.model, d)
    return c.mount_pose(d)


def capture(c, ref, ip, probe):
    d = mujoco.MjData(c.model)

    def point(q):
        p, _ = pose(c, d, q)
        if probe is None:
            return p
        flange = d.body('ur5_tool0')
        return flange.xpos + flange.xmat.reshape(3, 3) @ np.asarray(probe) / 1000

    nominal = point(ref)
    samples = []
    for _ in range(3):
        state = read_rt_state(ip)
        check_safety(state)
        if np.shape(state['qd']) != (6,) or not np.all(np.abs(state['qd']) < .005):
            raise ValueError('Hold the arm still')
        samples.append(point(state['q']))
    if np.max(np.ptp(samples, axis=0)) > .0005:
        raise ValueError('Unstable capture')
    return np.mean(samples, axis=0) - nominal


def retarget(c, task, delta, allow=False):
    delta = offset(delta, allow)
    points = source(task)
    first, last, ref, count = TASKS[task]
    names = [p['name'] for p in points]
    if len(points) != count or any(names.count(n) != 1 for n in (first, last, ref)):
        raise ValueError('Unexpected waypoint layout')
    a, b = names.index(first), names.index(last)
    d = mujoco.MjData(c.model)
    prev = np.zeros(6)
    for i, p in enumerate(points):
        label = f"{task}[{i}] {p['name']}"
        hand = p['hand']
        if set(hand) != set(ROM_DEG) or not 0 < p['duration'] < np.inf:
            raise ValueError(f'{label} invalid hand or duration')
        for j, deg in to_real(hand).items():
            low, high = ROM_DEG[j]
            if not low <= deg <= high:
                raise ValueError(f'{label} {j} {deg:.4f} outside ROM_DEG {low}..{high}')
            lo, hi = c.model.actuator_ctrlrange[c.uhand[j]]
            if not lo <= hand[j] <= hi:
                raise ValueError(f'{label} {j} outside simulation range')
        q = np.array(p['q_arm'], float)
        pos, quat = pose(c, d, q)
        if (i == 0 or i == count - 1 or names[i] == 'Home') and not np.allclose(q, c.home, atol=1e-4):
            raise ValueError(f'{label} unexpected Home')
        # The player smooth-interpolates from fixed transit to the first local pose.
        weight = float(a <= i <= b)
        if names[i] in ('reach', 'retreat', 'Reach', 'Clear', 'Approach stand', 'Retract') and not weight:
            weight = .5
        correction = np.zeros(6)
        if weight and delta.any():
            target = pos + weight * delta
            result = c.ik(d, target, quat, q + prev)
            if result is None:
                raise ValueError(f'{label} IK failed')
            actual, rotation = pose(c, d, result)
            if np.linalg.norm(actual - target) > .0005 or abs(rotation @ quat) < np.cos(.0001 / 2):
                raise ValueError(f'{label} IK residual')
            correction = result - q
            p['q_arm'] = result.tolist()
        # Difference of corrections equals actual step minus nominal step.
        if max(abs(correction).max(), abs(correction - prev).max()) > np.pi / 4:
            raise ValueError(f'{label} branch or relative jump exceeds 45 degrees')
        prev = correction
    return points


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(data, allow_nan=False, indent=2)
    with NamedTemporaryFile('w', dir=path.parent, delete=False) as f:
        f.write(payload + '\n')
    Path(f.name).replace(path)


def main(argv=None, root=ROOT, cell=None):
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument('--mounting-sheet', action='store_true')
    action.add_argument('--touch-off', choices=TASKS)
    action.add_argument('--retarget', choices=TASKS)
    action.add_argument('--all', action='store_true')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--ip')
    mode.add_argument('--offset-mm', nargs=3, type=float)
    parser.add_argument('--probe-offset-mm', nargs=3, type=float)
    parser.add_argument('--allow-large-offset', action='store_true')
    args = parser.parse_args(argv)
    task = args.touch_off
    if bool(task) != bool(args.ip or args.offset_mm) or (args.probe_offset_mm and not args.ip):
        parser.error('Touch-off requires --ip or --offset-mm. Probe requires --ip.')
    if args.mounting_sheet:
        sheet = mounting_sheet()
        (root / 'hardware/MOUNTING_SHEET.md').write_text(sheet)
        print(sheet)
        return
    path = root / '.bench_calibration.json'
    records = json.loads(path.read_text()) if path.exists() else {}
    if task:
        ref = TASKS[task][2]
        q = next(p['q_arm'] for p in source(task) if p['name'] == ref)
        delta = (capture(cell or rj.Cell(), q, args.ip, args.probe_offset_mm)
                 if args.ip else np.array(args.offset_mm) / 1000)
        records[task] = dict(offset_m=offset(delta, args.allow_large_offset).tolist(),
                             reference=ref, q_ref=q, mode='live' if args.ip else 'offline',
                             probe_mm=args.probe_offset_mm, captured=datetime.now(timezone.utc).isoformat())
        save(path, records)
        print(task, ref, 'offset mm', delta * 1000)
        return
    tasks = list(TASKS) if args.all else [args.retarget]
    missing = set(tasks) - records.keys()
    if missing:
        raise ValueError(f'Missing calibration for {sorted(missing)}')
    if len({records[t]['mode'] for t in tasks}) != 1:
        raise ValueError('Cannot mix live and offline calibration')
    cell = cell or rj.Cell()
    outputs = {}
    for t in tasks:
        record = records[t]
        ref = TASKS[t][2]
        if record['reference'] != ref or record['q_ref'] != next(
                p['q_arm'] for p in source(t) if p['name'] == ref):
            raise ValueError(f'{t} stale calibration')
        outputs[t] = retarget(cell, t, record['offset_m'], args.allow_large_offset)
    for t, points in outputs.items():
        dest = root / 'trajectories/calibrated' / f'waypoints_{t}.json'
        save(dest, points)
        print(records[t]['mode'], dest)


def mounting_sheet():
    m = rj.Cell().model
    lines = [
        '# Bench mounting guide · mm',
        '',
        'Origin at the UR5 base mounting centre, axes parallel to the simulation world. '
        'Z points up. Tabletop Z = %.3f mm.' % ((bench.T - BASE[2]) * 1000),
        'Check axis directions and the first groove against the physical bench before fastening.',
        '',
        '| Station datum | X | Y | Z | Grid Y | ΔY | Touch waypoint |',
        '|---|---:|---:|---:|---:|---:|---|',
    ]
    rows = [
        ('cut', 'Cable · wire axis', [*cfg.WIRE_XY, bench.T + cfg.PIVOT_Z - cfg.WIRE_BELOW]),
        ('cut', 'Cutter cradle foot', [*cfg.CRADLE_XY, bench.PLATE]),
        ('screw', 'Screw · block top', [*cfg.BOLT_XY, bench.T + cfg.BLOCK_TOP]),
        ('screw', 'Driver rack foot', [*cfg.RACK_XY, bench.PLATE]),
        ('bottle', 'Bottle · guide axis at support', bottle.CENTER),
        ('drill', 'Drill · dock centre', m.body('dewalt_dock').pos),
        ('rj45', 'RJ45 · centre port face', rj.RJ45_PORT_WORLD),
    ]
    for task, label, point in rows:
        x, y, z = (point - BASE) * 1000
        grid = 54.2 - BASE[1] * 1000
        slot = grid + 50 * round((y - grid) / 50)
        guide = 'rotary | —' if task == 'bottle' else f'{slot:.3f} | {y-slot:+.3f}'
        lines.append(f'| {label} | {x:.3f} | {y:.3f} | {z:.3f} | {guide} | {TASKS[task][2]} |')
    lines.extend([
        '',
        'Grid Y is the nearest theoretical T-slot centre (50 mm pitch, world Y = 54.2 mm anchor). '
        'Add ΔY to locate the datum. Verify groove availability. These are fixture references, not bolt holes.',
        '',
        f'Wire yaw {cfg.WIRE_YAW_DEG:g}°, cradle {cfg.CRADLE_YAW_DEG:g}°, '
        f'drill {drill.DRILL_YAW_DEG:g}° (chuck toward −X), switch face toward −Y. '
        'Keep each tool and target on its common plate. Lock the rotary position.',
        '',
        'RJ45 · Route the loose cable left. The shifted replay required extra bend '
        '(12° farther left at segment 6 than the default reset). Verify ≥85 mm clearance '
        'from the rotary throughout the cycle.',
        '',
        '## Passive touch-off',
        '',
        'Use manual Freedrive to reproduce the listed waypoint relative to the shifted fixture. '
        'Match orientation and hand posture. Hold still for capture. '
        'The script reads joints only. It cannot detect contact or correct fixture rotation.',
        '',
        'The table gives fixture coordinates. Capture compares the mount at the live and nominal poses. '
        'For a rigid probe, use the same tool0-local tip vector at both poses. '
        'Do not touch a listed datum unless it coincides with the nominal tip.',
        '',
        'Recheck after remounting. Validate the generated path in the displaced scene before hardware use.',
    ])
    return '\n'.join(lines) + '\n'


if __name__ == '__main__':
    try:
        main()
    except (ValueError, RuntimeError, OSError, KeyError) as exc:
        sys.exit(str(exc))
