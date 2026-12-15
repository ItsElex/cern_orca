"""Deterministic grip_550mA sweep. Run directly with the project interpreter."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from pathlib import Path
import random
import sys
from unittest.mock import patch

# Station, runner suffix, translated roots, payload roots (including descendants).
STATIONS = [
    ('Cable Cut', 'cut', 'cradle sw_cutter wire', 'sw_cutter'),
    ('Screw', 'screw', 'fixture rack object bolt_block sw_bolt', 'object'),
    ('Bottle Cap', 'bottle', 'workbench_pad canister_body cap_body', 'canister_body cap_body'),
    ('DeWalt Drill', 'drill', 'dewalt_dock dewalt_drill', 'dewalt_drill'),
    ('RJ45 Switch', 'rj45', 'rj45_switch rj45_plug', 'rj45_plug'),
]
CASES = {
    'T0': {},
    'T1a +X 2mm': dict(x=.002),
    'T1a -Y 2mm': dict(y=-.002),
    'T1b 0.85x': dict(friction=.85),
    'T1b 1.25x': dict(friction=1.25),
    'T1c 0.70x': dict(mass=.70),
    'T1c 1.20x': dict(mass=1.20),
    'T1d +1.5°': dict(bias=1.5),
    'T1d -1.5°': dict(bias=-1.5),
    'T2': dict(x=.0035, y=-.0035, friction=.75, mass=.70),
}


def init_worker():
    global r, c, m, d, dxl
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import test_dynamixel_5stations as r
    c = r.rw.Cell()
    m = c.model
    d = r.mujoco.MjData(m)
    dxl = r.OrcaDynamixelController(c, default_finger_current_ma=300, wrist_pwm_frac=1, model=m)
    dxl.set_group_currents(dict(thumb=550, index=350, middle=550, ring=550, pinky=550))
    dxl.set_wrist_pwm_limit(1.0)


@contextmanager
def perturb(station, x=0., y=0., friction=1., mass=1., bias=0.):
    _, task, roots, payload = station
    fields = (m.body_pos, m.qpos0, m.geom_friction, m.body_mass, m.body_inertia)
    saved = [a.copy() for a in fields]
    ids = list(c.uhand.values())
    delta = r.np.deg2rad(bias)

    # Same physics and cut logic as _step_track, omitting unused telemetry.
    def step(model, data, controller, stats):
        if bias:
            command = data.ctrl[ids]
            data.ctrl[ids] = command + delta
        try:
            r.mujoco.mj_step(model, data)
        finally:
            if bias:
                data.ctrl[ids] = command
        r.bench.update(model, data)

    origin = r.rw.RJ45_ORIGIN
    try:
        if x or y:
            for name in roots.split():
                b = m.body(name)
                b.pos[:2] += (x, y)
                j = b.jntadr[0]
                if j >= 0 and m.jnt_type[j] == r.mujoco.mjtJoint.mjJNT_FREE:
                    q = m.jnt_qposadr[j]
                    m.qpos0[q:q+2] += (x, y)
            if task == 'rj45':
                origin = r.np.asarray(origin) + (x, y, 0.)
        m.geom_friction[:, 0] *= friction
        if mass != 1:
            for name in payload.split():
                i = m.body(name).id
                subtree = m.body_rootid == i
                m.body_mass[subtree] *= mass
                m.body_inertia[subtree] *= mass
        if mass != 1 or x or y:
            r.mujoco.mj_setConst(m, d)
        with patch.object(r, '_step_track', step), patch.object(r.rw, 'RJ45_ORIGIN', origin):
            yield
    finally:
        for field, value in zip(fields, saved):
            field[:] = value
        if mass != 1 or x or y:
            r.mujoco.mj_setConst(m, d)


def trial(job):
    i, case = job
    random.seed(550 + i)
    r.np.random.seed(550 + i)
    with perturb(STATIONS[i], **CASES[case]):
        ok, detail, _ = getattr(r, '_run_' + STATIONS[i][1])(c, m, d, dxl)
        if d.warning.number.any() or not r.np.isfinite(d.qpos).all():
            raise RuntimeError((job, d.warning.number))
    return job, (bool(ok), detail)


def main():
    jobs = [(i, case) for case in CASES for i in (4, 2, 1, 0, 3)]
    with ProcessPoolExecutor(max_workers=3, initializer=init_worker) as pool:
        results = dict(pool.map(trial, jobs))
    report(results)


def failure(i, detail):
    if i == 0:
        return 'Wire intact (cut threshold never reached)'
    if i == 1:
        return f'{detail} (need ≥120°)'
    if i == 2:
        state, metrics = detail.split(' peak_cap=')
        if state.startswith('detached=False'):
            return state.removeprefix('detached=False ')
        sep = float(metrics.split('peak_sep=')[1].split('mm')[0])
        final = float(metrics.split('final_cap=')[1].split('deg')[0])
        reasons = []
        if 'Reseated' not in state:
            reasons.append('Cap missed seat')
        if sep < 25:
            reasons.append(f'Lift {sep:.2f} mm <25 mm')
        if abs(final) > 35:
            reasons.append(f'Final {final:.2f}° outside ±35°')
        return ', '.join(reasons) or detail
    values = dict(token.split('=') for token in detail.split())
    if i == 3:
        checks = [('lift', 55, 'mm'), ('trig', 4, 'mm')]
    else:
        checks = [('pk_pull', 35, 'mm'), ('clearance', 85, 'mm')]
    reasons = [f'{key} {values[key]} <{limit}{unit}' for key, limit, unit in checks
               if float(values[key].removesuffix(unit)) < limit]
    if i == 4:
        if float(values['pk_latch'].removesuffix('deg')) <= 10:
            reasons.append(f"Latch {values['pk_latch']} ≤10°")
        if values['seated'] == 'False':
            reasons.append(f"Missed C0 (end pull {values['end_pull']})")
    return ', '.join(reasons) or detail


def report(results):
    print('## grip_550mA (index 350 mA)\n')
    print('| Station | T0 | T1 | T2 | Overall |')
    print('|---|---:|---:|---:|---:|')
    failures = []
    for i, (name, *_) in enumerate(STATIONS):
        passed = [results[i, case][0] for case in CASES]
        print(f'| {i+1}. {name} | {int(passed[0])}/1 | {sum(passed[1:-1])}/8 | '
              f'{int(passed[-1])}/1 | {sum(passed)}/10 |')
        for case in CASES:
            ok, detail = results[i, case]
            if not ok:
                failures.append((name, case, failure(i, detail)))
    if failures:
        print('\n| Station | Trial | Failed check |\n|---|---|---|')
        for name, case, reason in failures:
            print(f'| {name} | {case} | {reason} |')
        actions = {
            'Bottle Cap': 'Check rotation before release and after reseating. Regrip if short.',
            'RJ45 Switch': 'Align to the measured port, increase cable clearance and verify C0.',
            'Cable Cut': 'Check blade centering and sustained shear force before retreat.',
            'Screw': 'Check bit engagement and bolt progress between ratchet strokes.',
            'DeWalt Drill': 'Verify grip height and trigger contact before lifting.',
        }
        print('\n### Hardening priorities by failed trials\n')
        counts = Counter(name for name, _, _ in failures)
        for rank, (name, count) in enumerate(counts.most_common(3), 1):
            print(f'{rank}. **{name}** ({count} failures) — {actions[name]}')


if __name__ == '__main__':
    main()
