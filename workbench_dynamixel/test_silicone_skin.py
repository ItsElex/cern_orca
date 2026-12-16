"""Offline paired ORCA skin study. Run directly with the repository Python."""
from concurrent.futures import ProcessPoolExecutor
from types import SimpleNamespace
from unittest.mock import patch

if __package__:
  from . import test_dynamixel_5stations as base
else:
  import test_dynamixel_5stations as base

mj, np = base.mujoco, base.np
DIGITS = ('thumb', 'index', 'middle', 'ring', 'pinky')
TASKS = ('cut', 'screw', 'bottle', 'drill', 'rj45')
LIMITS = (300, 450, 550)
SKIN = .0012


def trial(job, factor=None):
  task, limit, skin, tuned = job
  c = base.rw.Cell()
  meshes = {f'orca_right_{finger}_dp_collision_{i}' for finger in DIGITS for i in range(4)}
  pads = [g for g in c.spec.geoms if g.meshname in meshes and g.group == 3]
  if len(pads) != 20 or {g.meshname for g in pads} != meshes:
    raise ValueError('Unexpected ORCA pad layout')
  if skin:
    for g in pads:
      g.margin += SKIN
      g.friction[0] *= 1.3
      g.solref = [.006, 1.]
      g.solimp = [.85, .95, SKIN, .5, 2.]
    if factor is not None:
      # Matched explicit-pair control and sensitivity. Never override the cup.
      body = 'cap_body' if task == 'bottle' else 'object'
      for i, obj in enumerate(c.spec.body(body).geoms):
        if not obj.contype:
          continue
        if not obj.name:
          obj.name = f'study_target_{i}'
        for pad in pads:
          pad.name = 'study_' + pad.meshname
          mu, twist, roll = obj.friction
          sr, si = obj.solref, obj.solimp
          if not obj.priority:
            sr = (sr + pad.solref) / 2
            si = (si + pad.solimp) / 2
            twist, roll = np.maximum(obj.friction, pad.friction)[1:]
          c.spec.add_pair(geomname1=pad.name, geomname2=obj.name, condim=obj.condim,
                          margin=pad.margin + obj.margin, solref=sr, solimp=si,
                          friction=[factor*mu, factor*mu, twist, roll, roll])
    c.model = c.spec.compile()
  m = c.model
  d = mj.MjData(m)
  dxl = base.OrcaDynamixelController(c, default_finger_current_ma=300., wrist_pwm_frac=1., model=m)
  dxl.set_group_currents({j: min(350, limit) if j == 'index' else limit for j in DIGITS})
  dxl.set_wrist_pwm_limit(1.)
  hand = {i for i, k in enumerate(c.kind) if k == 'hand' and m.geom_contype[i]}
  fingers = sorted(i for i in hand if any(f'_{j}_' in m.body(m.geom_bodyid[i]).name for j in DIGITS))
  tips = {i for i in fingers if m.geom_dataid[i] >= 0 and m.mesh(m.geom_dataid[i]).name in meshes}
  if len(tips) != 20 or not np.allclose(m.geom_margin[list(tips)], .0005 + skin * SKIN):
    raise ValueError('Unexpected compiled pad margin')
  walls = []
  if task in ('bottle', 'rj45'):
    prefixes = ('cup_col_flare_', 'cup_col_wall_') if task == 'bottle' else (
        'rj45_switch_rear_', 'rj45_divider_', 'rj45_C0_', 'rj45_L1_')
    walls = [i for i in range(m.ngeom) if m.geom(i).name.startswith(prefixes) and m.geom_contype[i]]
    if not walls or (task == 'bottle' and (len(walls) != 48 or any(m.geom_priority[i] != 1 for i in walls))):
      raise ValueError('Unexpected fixture layout')
  offsets = np.array([SKIN if skin and i in tips else 0. for i in fingers])
  bounds = (m.geom_rbound[fingers] + offsets)[:, None] + m.geom_rbound[walls]
  def self_count():
    return sum(int(a in hand and b in hand) for a, b in d.contact.geom)

  base._reset(c, m, d)
  opened = self_count()
  for j, adr in c.qhand.items():
    if j.endswith(('_mcp', '_pip', '_dip')):
      d.qpos[adr] = .85 * m.actuator_ctrlrange[c.uhand[j], 1]
  mj.mj_forward(m, d)
  closed = self_count()
  steps = self_steps = hits = 0
  square = np.zeros(16)
  gap, worst, force = np.inf, '', 0.
  grip = set()

  def track(m, d, controller, stats):
    nonlocal steps, self_steps, gap, worst, force, hits
    mj.mj_step(m, d)
    base.bench.update(m, d)
    rows = [t for t in dxl.get_telemetry(d) if t.model == 'XC330']
    currents = np.array([t.present_current_ma for t in rows])
    square[:] += currents ** 2
    stats['peak_ma'] = max(stats['peak_ma'], abs(currents).max())
    stats['sat_steps'] += sum(t.saturated for t in rows)
    steps += 1
    self_steps += self_count() > 0
    touch = False
    for k, (a, b) in enumerate(d.contact.geom):
      if b in hand:
        a, b = b, a
      if a in tips and m.geom_bodyid[b] in targets:
        grip.add(round(float(d.contact[k].friction[0]), 3))
      if a in fingers and b in walls and d.contact[k].efc_address >= 0:
        touch = True
        wrench = np.zeros(6)
        mj.mj_contactForce(m, d, k, wrench)
        force = max(force, wrench[0])
    hits += touch
    if walls:
      delta = d.geom_xpos[fingers, None] - d.geom_xpos[walls]
      lower = np.sqrt(np.einsum('ijk,ijk->ij', delta, delta)) - bounds
      for x, y in zip(*np.where(lower < gap)):
        if lower[x, y] >= gap:
          continue
        a, b = fingers[x], walls[y]
        dist = mj.mj_geomDistance(m, d, a, b, 2., None) - offsets[x]
        if dist < gap:
          gap = dist
          worst = f'{m.body(m.geom_bodyid[a]).name}/{m.geom(b).name}@{d.time:.3f}s'

  targets = {m.body(n).id for n in ('cap_body', 'object')}
  # The bottle runner reads goal_current_ma only to select its special trajectory.
  # Keep the real controller in track and select stock waypoints for all paired runs.
  selector = SimpleNamespace(goal_current_ma={'thumb_mcp': 300}) if task == 'bottle' and not tuned else dxl
  with patch.object(base, '_step_track', track):
    ok, detail, stats = getattr(base, '_run_' + task)(c, m, d, selector)
  if any(d.warning.number) or not np.isfinite(square).all():
    raise RuntimeError(f'Invalid simulation {job}')
  rms = np.sqrt(square / steps)
  return dict(ok=ok, detail=detail, rms=rms.max(), i2t=square.max()*m.opt.timestep/1e6,
              peak=stats['peak_ma'], sat=stats['sat_steps'], pct=100*stats['sat_steps']/(16*steps),
              opened=opened, closed=closed, self_steps=self_steps, gap=gap, worst=worst,
              hits=hits, force=force, grip=sorted(grip))


def sensitivity():
  jobs = [(t, l, True, False) for t in ('screw', 'bottle') for l in LIMITS]
  with ProcessPoolExecutor(max_workers=3) as pool:
    runs = [(job, f, pool.submit(trial, job, f)) for job in jobs for f in (1., 1.3)]
    for job, f, future in runs:
      r = future.result()
      print(job[0], job[1], f, r['ok'], r['detail'], r['grip'],
            f"RMS={r['rms']:.1f}mA I²t={r['i2t']:.3f}A²s sat={r['pct']:.2f}%", flush=True)


def main():
  jobs = [(t, l, s, False) for t in TASKS for l in LIMITS for s in (False, True)]
  jobs += [('bottle', 550, s, True) for s in (False, True)]
  with ProcessPoolExecutor(max_workers=3) as pool:
    results = dict(zip(jobs, pool.map(trial, jobs)))
  print('Station mA skin result peak RMS(mA) I²t(A²s) sat motor-steps (%) self(open/closed/moving steps) details')
  for (task, limit, skin, tuned), r in results.items():
    print(f"{'tuned' if tuned else task:7} {limit} {'skin' if skin else 'bare'} "
          f"{'PASS' if r['ok'] else 'FAIL'} {r['peak']:3.0f} {r['rms']:5.1f} {r['i2t']:6.3f} "
          f"{r['sat']:6} {r['pct']:5.2f}% {r['opened']}/{r['closed']}/{r['self_steps']} "
          f"{r['detail']} mu={r['grip']}")
    if r['worst']:
      print(f"  gap={1000*r['gap']:.3f}mm {r['worst']} contact_steps={r['hits']} peak={r['force']:.2f}N")
  print('Lowest simulated pass with no fixture interference or increased self-contact steps (not hardware clearance)')
  for task in TASKS:
    candidates = []
    for limit in LIMITS:
      b, s = (results[task, limit, skin, False] for skin in (False, True))
      if s['ok'] and s['gap'] > 0 and not s['hits'] and all(
          s[k] <= b[k] for k in ('opened', 'closed', 'self_steps')):
        candidates.append(limit)
    print(task, candidates[0] if candidates else 'review')
  sensitivity()


if __name__ == '__main__':
  main()
