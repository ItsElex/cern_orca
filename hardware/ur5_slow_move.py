#!/usr/bin/env python3
"""Safety-first UR5 CB3 slow waypoint mover (direct TCP, stdlib-only, no CRF server needed).

Reads live joint angles & safety status passively from UR5 Real-Time port 30003
and sends native URScript `movej(...)` / `stopj(...)` commands over port 30002.

Usage:
  # 1. Read-only dry run (DEFAULT — zero motion, compares live arm vs waypoints)
  python3 hardware/ur5_slow_move.py --task 5 --dry-run

  # 2. Move slowly to Home only (default: vel=0.15 rad/s ~ 8.6 deg/s, acc=0.30 rad/s^2)
  python3 hardware/ur5_slow_move.py --home-only --step-by-step

  # 3. Step-by-step through a task (press Enter before every waypoint)
  python3 hardware/ur5_slow_move.py --task 5 --step-by-step
  python3 hardware/ur5_slow_move.py --task 1 --step-by-step --vel 0.12 --acc 0.25
  python3 hardware/ur5_slow_move.py --task all --step-by-step

  # 4. Run continuously through a task (still asks for 'YES' confirmation first)
  python3 hardware/ur5_slow_move.py --task 5 --run --vel 0.15 --acc 0.30

  # 5. Any custom waypoint JSON (either trajectories/ur5/*.json or waypoints_*.json)
  python3 hardware/ur5_slow_move.py --file trajectories/combined/waypoints_thumbs_up.json --step-by-step

Tasks:
  1 = trajectories/ur5/01_cable_cut.json    (11 waypoints)
  2 = trajectories/ur5/02_screwdriver.json  (12 waypoints)
  3 = trajectories/ur5/03_bottle_cap.json   (10 waypoints)
  4 = trajectories/ur5/04_dewalt_drill.json (11 waypoints)
  5 = trajectories/ur5/05_thumbs_up.json    ( 3 waypoints)
  all = tasks 1..5 in sequence
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import socket
import struct
import sys
import time
from typing import Any

HERE = Path(__file__).resolve().parents[1]
WP_DIR = HERE / 'trajectories' / 'ur5'

DEFAULT_UR5_IP = '172.31.1.148'
PORT_SECONDARY = 30002  # URScript command interface
PORT_REALTIME = 30003   # 125 Hz read-only telemetry stream (1220 B on PolyScope 3.15)

# Hard safety caps for bringup (rad/s and rad/s^2)
MIN_VEL_RAD_S, MAX_VEL_RAD_S = 0.03, 0.80
MIN_ACC_RAD_S2, MAX_ACC_RAD_S2 = 0.05, 1.50
JOINT_LIMIT_RAD = 2.0 * math.pi  # UR5 +/- 360 deg

TASK_MAP = {
    '1': '01_cable_cut.json',
    '2': '02_screwdriver.json',
    '3': '03_bottle_cap.json',
    '4': '04_dewalt_drill.json',
    '5': '05_thumbs_up.json',
}

ROBOT_MODES = {
    -1: 'NO_CONTROLLER',
    0: 'DISCONNECTED',
    1: 'CONFIRM_SAFETY',
    2: 'BOOTING',
    3: 'POWER_OFF',
    4: 'POWER_ON',
    5: 'IDLE',
    6: 'BACKDRIVE',
    7: 'RUNNING',
    8: 'UPDATING_FIRMWARE',
}

SAFETY_MODES = {
    1: 'NORMAL',
    2: 'REDUCED',
    3: 'PROTECTIVE_STOP',
    4: 'RECOVERY',
    5: 'SAFEGUARD_STOP',
    6: 'SYSTEM_EMERGENCY_STOP',
    7: 'ROBOT_EMERGENCY_STOP',
    8: 'VIOLATION',
    9: 'FAULT',
}


def _recv_exact(sock: socket.socket, n: int) -> bytes:
  buf = bytearray()
  while len(buf) < n:
    chunk = sock.recv(n - len(buf))
    if not chunk:
      raise ConnectionError('UR5 socket closed unexpectedly')
    buf.extend(chunk)
  return bytes(buf)


def read_rt_state(ip: str, timeout_s: float = 3.0) -> dict[str, Any]:
  """Read a single fresh telemetry packet from UR5 RT port 30003 (100% passive, zero motion)."""
  with socket.create_connection((ip, PORT_REALTIME), timeout=timeout_s) as sock:
    sock.settimeout(timeout_s)
    hdr = _recv_exact(sock, 4)
    plen = struct.unpack('!I', hdr)[0]
    if plen < 820:
      raise RuntimeError(f'Unexpected UR5 RT packet length: {plen} bytes')
    body = _recv_exact(sock, plen - 4)
    buf = hdr + body

  q_actual = list(struct.unpack('!6d', buf[252:300]))
  qd_actual = list(struct.unpack('!6d', buf[300:348]))
  robot_mode = int(round(struct.unpack('!d', buf[756:764])[0]))
  safety_mode = int(round(struct.unpack('!d', buf[812:820])[0]))
  return {
      'packet_len': plen,
      'q': q_actual,
      'qd': qd_actual,
      'robot_mode': robot_mode,
      'robot_mode_name': ROBOT_MODES.get(robot_mode, str(robot_mode)),
      'safety_mode': safety_mode,
      'safety_mode_name': SAFETY_MODES.get(safety_mode, str(safety_mode)),
  }


def send_urscript(ip: str, script: str, timeout_s: float = 3.0) -> None:
  """Send a single URScript line to port 30002."""
  payload = (script.rstrip('\n') + '\n').encode('ascii')
  with socket.create_connection((ip, PORT_SECONDARY), timeout=timeout_s) as sock:
    sock.settimeout(timeout_s)
    sock.sendall(payload)


def stop_ur5(ip: str, decel_rad_s2: float = 2.0) -> None:
  """Send immediate controlled joint deceleration stop (`stopj`)."""
  try:
    send_urscript(ip, f'stopj({decel_rad_s2:.2f})')
  except Exception:
    pass


def check_safety(st: dict[str, Any]) -> None:
  if st['robot_mode'] != 7:
    raise RuntimeError(f"UR5 not RUNNING (robot_mode={st['robot_mode_name']})")
  if st['safety_mode'] not in (1, 2):
    raise RuntimeError(f"UR5 safety halt (safety_mode={st['safety_mode_name']})")


def movej_blocking(
    ip: str,
    q_target: list[float],
    vel: float,
    acc: float,
    pos_tol_rad: float = 0.005,
    vel_tol_rad_s: float = 0.01,
    timeout_s: float = 60.0,
) -> float:
  """Send native URScript movej and block until settled at q_target."""
  if len(q_target) != 6:
    raise ValueError(f'Expected 6 joint angles, got {len(q_target)}')
  for idx, val in enumerate(q_target):
    if not math.isfinite(val) or abs(val) > JOINT_LIMIT_RAD:
      raise ValueError(f'Joint {idx+1} target {val:.4f} rad out of +/-2*pi bounds')

  st0 = read_rt_state(ip)
  check_safety(st0)
  init_err = max(abs(a - b) for a, b in zip(st0['q'], q_target))
  if init_err <= pos_tol_rad:
    return init_err

  q_str = ', '.join(f'{x:.6f}' for x in q_target)
  cmd = f'movej([{q_str}], a={acc:.4f}, v={vel:.4f})'
  send_urscript(ip, cmd)

  t0 = time.monotonic()
  settled_since: float | None = None
  err = init_err
  while time.monotonic() - t0 < timeout_s:
    time.sleep(0.05)
    st = read_rt_state(ip)
    check_safety(st)
    err = max(abs(a - b) for a, b in zip(st['q'], q_target))
    max_qd = max(abs(v) for v in st['qd'])
    if sys.stdout.isatty():
      print(
          f'\r    moving... max_err={math.degrees(err):5.2f} deg | '
          f'max_qd={math.degrees(max_qd):5.1f} deg/s   ',
          end='',
          flush=True,
      )
    if err <= pos_tol_rad and max_qd <= vel_tol_rad_s:
      if settled_since is None:
        settled_since = time.monotonic()
      elif time.monotonic() - settled_since >= 0.15:
        print()
        return err
    else:
      settled_since = None

  print()
  stop_ur5(ip)
  raise TimeoutError(f'Move timed out after {timeout_s:.1f}s (max_err={math.degrees(err):.2f} deg) — sent stopj!')


def load_tasks(task_arg: str | None, file_arg: str | None, home_only: bool) -> list[tuple[str, list[dict[str, Any]]]]:
  if home_only:
    data = json.loads((WP_DIR / TASK_MAP['5']).read_text(encoding='utf-8'))
    return [('Home Only', [data['waypoints'][0]])]
  if file_arg:
    p = Path(file_arg)
    data = json.loads(p.read_text(encoding='utf-8'))
    wps = data['waypoints'] if isinstance(data, dict) else data
    title = data.get('task', p.stem) if isinstance(data, dict) else p.stem
    return [(title, wps)]
  keys = ['1', '2', '3', '4', '5'] if task_arg == 'all' else [task_arg or '5']
  out: list[tuple[str, list[dict[str, Any]]]] = []
  for k in keys:
    if k not in TASK_MAP:
      raise ValueError(f'Unknown --task "{k}". Use 1, 2, 3, 4, 5, or all.')
    data = json.loads((WP_DIR / TASK_MAP[k]).read_text(encoding='utf-8'))
    out.append((data['task'], data['waypoints']))
  return out


def fmt_deg(q_rad: list[float]) -> str:
  return '[' + ', '.join(f'{math.degrees(x):6.1f}' for x in q_rad) + ']'


def main() -> int:
  ap = argparse.ArgumentParser(description='Slow, safety-first UR5 CB3 waypoint mover (direct TCP 30002/30003)')
  ap.add_argument('--ip', default=DEFAULT_UR5_IP, help=f'UR5 IP address (default: {DEFAULT_UR5_IP})')
  ap.add_argument('--task', default='5', help='1=Cut, 2=Screw, 3=Bottle, 4=Drill, 5=ThumbsUp, or all')
  ap.add_argument('--file', default=None, help='Direct path to any waypoint JSON file')
  ap.add_argument('--home-only', action='store_true', help='Only move to the Home waypoint')
  ap.add_argument('--start', type=int, default=1, help='1-based waypoint index to start from (default: 1)')
  ap.add_argument('--vel', type=float, default=0.15, help='Joint speed rad/s (default: 0.15 ~ 8.6 deg/s, max 0.80)')
  ap.add_argument('--acc', type=float, default=0.30, help='Joint accel rad/s^2 (default: 0.30, max 1.50)')
  ap.add_argument('--pause', type=float, default=0.5, help='Pause (s) at each waypoint in --run mode (default: 0.5)')
  ap.add_argument('--yes', action='store_true', help='Skip interactive YES prompt in --run mode (for GUI/scripts)')
  mode = ap.add_mutually_exclusive_group()
  mode.add_argument('--dry-run', action='store_true', help='Read-only check, ZERO motion (default)')
  mode.add_argument('--step-by-step', action='store_true', help='Prompt before every waypoint')
  mode.add_argument('--run', action='store_true', help='Run continuously after one YES confirmation')
  args = ap.parse_args()

  if not (args.dry_run or args.step_by_step or args.run):
    args.dry_run = True

  vel = max(MIN_VEL_RAD_S, min(float(args.vel), MAX_VEL_RAD_S))
  acc = max(MIN_ACC_RAD_S2, min(float(args.acc), MAX_ACC_RAD_S2))
  tasks = load_tasks(args.task, args.file, args.home_only)

  st = read_rt_state(args.ip)
  mode_lbl = 'DRY-RUN' if args.dry_run else ('STEP-BY-STEP' if args.step_by_step else 'RUN')
  print(f'UR5 CB3 @ {args.ip} | mode={st["robot_mode_name"]} | safety={st["safety_mode_name"]}')
  print(f'Script mode: {mode_lbl} | vel={vel:.2f} rad/s ({math.degrees(vel):.1f} deg/s) | acc={acc:.2f} rad/s^2')
  print(f'Live q_arm (deg): {fmt_deg(st["q"])}')

  if args.dry_run:
    q_prev = st['q']
    for title, wps in tasks:
      print(f'\n=== {title} ({len(wps)} waypoints) ===')
      for i, w in enumerate(wps, 1):
        q = [float(x) for x in w['q_arm']]
        delta_deg = math.degrees(max(abs(a - b) for a, b in zip(q_prev, q)))
        flag = '  <-- LARGE JUMP' if delta_deg > 90.0 else ''
        print(f'  [{i:2d}/{len(wps)}] {w["name"]:24s} | q_deg={fmt_deg(q)} | max_d={delta_deg:5.1f} deg{flag}')
        q_prev = q
    print('\n[DRY-RUN COMPLETE] Zero motion commanded.')
    return 0

  check_safety(st)

  if args.run and not args.yes:
    print('\nMake sure the workspace is clear and E-Stop is in hand.')
    confirm = input('Type YES to start continuous slow motion: ').strip()
    if confirm != 'YES':
      print('Aborted.')
      return 0

  try:
    for title, wps in tasks:
      print(f'\n================ {title} ({len(wps)} waypoints) ================')
      for i, w in enumerate(wps, 1):
        if i < args.start:
          continue
        nm = w['name']
        q_arm = [float(x) for x in w['q_arm']]
        st_now = read_rt_state(args.ip)
        check_safety(st_now)
        delta_deg = math.degrees(max(abs(a - b) for a, b in zip(st_now['q'], q_arm)))
        warn = '  [WARNING: >90 deg jump!]' if delta_deg > 90.0 else ''

        print(f'\n[{i}/{len(wps)}] {nm}  (max_delta={delta_deg:.1f} deg){warn}')
        print(f'  current (deg): {fmt_deg(st_now["q"])}')
        print(f'  target  (deg): {fmt_deg(q_arm)}')

        if args.step_by_step:
          ans = input('  -> [Enter]=move, [k]=skip, [s]=stopj, [q]=quit: ').strip().lower()
          if ans == 'k':
            print('  Skipped.')
            continue
          if ans == 's':
            stop_ur5(args.ip)
            print('  Sent stopj.')
            continue
          if ans == 'q':
            print('  Stopped by user.')
            return 0

        err_rad = movej_blocking(args.ip, q_arm, vel=vel, acc=acc)
        print(f'  REACHED (max_err={math.degrees(err_rad):.2f} deg)')
        if args.run and args.pause > 0:
          time.sleep(args.pause)

    print('\nAll waypoints reached cleanly!')
    return 0
  except KeyboardInterrupt:
    print('\n[Ctrl+C] Sending immediate stopj(2.0) to UR5!')
    stop_ur5(args.ip, decel_rad_s2=2.0)
    return 130
  except Exception as exc:
    print(f'\n[ABORTED] {exc}')
    stop_ur5(args.ip, decel_rad_s2=2.0)
    return 1


if __name__ == '__main__':
  sys.exit(main())
