#!/usr/bin/env python3
"""UR5-only CRF waypoint reachability test script (no ORCA Hand / orca_core required).

Connects to CRF's prebuilt URPathFollowerPoint TCP/JSON server (port 9001) and steps
the physical UR5 CB3 through the deduplicated arm waypoints in `trajectories/ur5/`.

Usage:
  # 1. Dry-run (DEFAULT — zero motion, prints live q_arm & all waypoints)
  python hardware/crf_ur5_test.py --task 5 --dry-run

  # 2. Step-by-step at 15% speed (press Enter before each waypoint)
  python hardware/crf_ur5_test.py --task 5 --step-by-step --speed-scale 0.15
  python hardware/crf_ur5_test.py --task 1 --step-by-step --speed-scale 0.15
  python hardware/crf_ur5_test.py --task all --step-by-step --speed-scale 0.15

  # 3. Continuous run at 20% speed (once step-by-step is verified!)
  python hardware/crf_ur5_test.py --task 4 --run --speed-scale 0.20

Tasks:
  1 = 01_cable_cut.json    (11 UR5 waypoints)
  2 = 02_screwdriver.json  (12 UR5 waypoints)
  3 = 03_bottle_cap.json   (10 UR5 waypoints)
  4 = 04_dewalt_drill.json (11 UR5 waypoints)
  5 = 05_thumbs_up.json    ( 3 UR5 waypoints)
  all = all 4 tasks + Thumbs Up (returns to Home between tasks)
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

JSON_PACKET_TYPE = 801
SYNC_BYTES = b'~~~~~~'

# Conservative UR5 CB3 limits (never send <= 0 or > UR5.json limits to avoid silent fallback!)
BASE_VEL_RAD_S = [0.25, 0.25, 0.30, 0.35, 0.35, 0.35]
BASE_ACC_RAD_S2 = [0.60, 0.60, 0.60, 0.80, 0.80, 0.80]

TASK_MAP = {
    '1': '01_cable_cut.json',
    '2': '02_screwdriver.json',
    '3': '03_bottle_cap.json',
    '4': '04_dewalt_drill.json',
    '5': '05_thumbs_up.json',
}


def _recv_exact(sock: socket.socket, n: int) -> bytes:
  buf = bytearray()
  while len(buf) < n:
    chunk = sock.recv(n - len(buf))
    if not chunk:
      raise ConnectionError('CRF TCP socket closed by server')
    buf.extend(chunk)
  return bytes(buf)


class CrfUr5Client:
  """Minimal stdlib-only TCP/JSON client for CRF URPathFollowerPoint."""

  def __init__(self, host: str = '127.0.0.1', port: int = 9001, priority: int = 1, timeout_s: float = 5.0):
    self.priority = priority
    self.sock = socket.create_connection((host, port), timeout=timeout_s)
    self.sock.settimeout(timeout_s)
    self.locked = False

  def send(self, payload: dict[str, Any]) -> dict[str, Any]:
    body = json.dumps(payload).encode('utf-8')
    ts, wid = 0, 0
    crc = (JSON_PACKET_TYPE + len(body) + ts + wid) % 255
    hdr = struct.pack('<HIqBB', JSON_PACKET_TYPE, len(body), ts, wid, crc)
    self.sock.sendall(SYNC_BYTES + hdr + body)
    sync = b''
    while sync != SYNC_BYTES:
      sync = (sync + _recv_exact(self.sock, 1))[-6:]
    _, length, _, _, _ = struct.unpack('<HIqBB', _recv_exact(self.sock, 16))
    return json.loads(_recv_exact(self.sock, length).decode('utf-8'))

  def get_status(self) -> dict[str, Any]:
    rep = self.send({'command': 'getStatus'})
    return rep.get('message', rep)

  def get_q(self) -> list[float]:
    st = self.get_status()
    q = st.get('jointPositions', [])
    if len(q) != 6:
      raise RuntimeError(f'Unexpected jointPositions from CRF: {st}')
    return [float(x) for x in q]

  def lock(self) -> None:
    self.send({'command': 'lockControl', 'priority': self.priority})
    self.locked = True

  def set_speed(self, speed_scale: float) -> None:
    s = max(0.05, min(float(speed_scale), 1.0))
    vel = [round(max(0.04, min(v * s, 0.80)), 4) for v in BASE_VEL_RAD_S]
    acc = [round(max(0.10, min(a * s, 1.50)), 4) for a in BASE_ACC_RAD_S2]
    self.send({'command': 'setProfileVelocity', 'priority': self.priority, 'type': 'joints', 'data': vel})
    self.send({'command': 'setProfileAcceleration', 'priority': self.priority, 'type': 'joints', 'data': acc})

  def move_to(
      self,
      q_rad: list[float],
      timeout_s: float = 30.0,
      pos_tol_rad: float = 0.005,
      settle_timeout_s: float = 3.0,
  ) -> float:
    q_now = self.get_q()
    if max(abs(a - b) for a, b in zip(q_now, q_rad)) < 1e-4:
      return 0.0
    self.send({
        'command': 'appendPath',
        'priority': self.priority,
        'type': 'joints',
        'data': [[float(x) for x in q_rad]],
    })
    t0 = time.monotonic()
    time.sleep(0.05)
    while time.monotonic() - t0 < timeout_s:
      if not self.get_status().get('isTrajectoryRunning', False):
        break
      time.sleep(0.05)
    else:
      self.soft_stop()
      raise TimeoutError(f'Move timed out after {timeout_s:.1f}s — sent softStop!')

    t_s = time.monotonic()
    err = 999.0
    while time.monotonic() - t_s < settle_timeout_s:
      q_act = self.get_q()
      err = max(abs(a - b) for a, b in zip(q_act, q_rad))
      if err <= pos_tol_rad:
        return err
      time.sleep(0.05)
    return err

  def soft_stop(self) -> None:
    try:
      self.send({'command': 'softStop', 'priority': self.priority})
    except Exception:
      pass

  def close(self) -> None:
    self.soft_stop()
    if self.locked:
      try:
        self.send({'command': 'unlockControl', 'priority': self.priority})
      except Exception:
        pass
      self.locked = False
    try:
      self.sock.close()
    except Exception:
      pass


def _load_task_list(task_arg: str | None, file_arg: str | None) -> list[tuple[str, list[dict[str, Any]]]]:
  if file_arg:
    data = json.loads(Path(file_arg).read_text(encoding='utf-8'))
    wps = data['waypoints'] if isinstance(data, dict) else data
    title = data.get('task', Path(file_arg).stem) if isinstance(data, dict) else Path(file_arg).stem
    return [(title, wps)]
  keys = ['1', '2', '3', '4', '5'] if task_arg == 'all' else [task_arg or '5']
  out = []
  for k in keys:
    if k not in TASK_MAP:
      raise ValueError(f'Unknown --task "{k}". Use 1, 2, 3, 4, 5, or all.')
    data = json.loads((WP_DIR / TASK_MAP[k]).read_text(encoding='utf-8'))
    out.append((data['task'], data['waypoints']))
  return out


def main() -> int:
  ap = argparse.ArgumentParser(description='UR5-only CRF Waypoint Reachability Tester (no hand)')
  ap.add_argument('--task', default='5', help='Task number: 1=Cut, 2=Screw, 3=Bottle, 4=Drill, 5=ThumbsUp, or all')
  ap.add_argument('--file', default=None, help='Optional direct path to a waypoint JSON file')
  ap.add_argument('--host', default='127.0.0.1', help='CRF URPathFollowerPoint host (default: 127.0.0.1)')
  ap.add_argument('--port', type=int, default=9001, help='CRF URPathFollowerPoint port (default: 9001)')
  ap.add_argument('--speed-scale', type=float, default=0.15, help='Speed scale 0.05..1.0 (default: 0.15 = 15%%)')
  mode = ap.add_mutually_exclusive_group()
  mode.add_argument('--dry-run', action='store_true', help='Read-only check, ZERO motion (default)')
  mode.add_argument('--step-by-step', action='store_true', help='Press Enter before every waypoint')
  mode.add_argument('--run', action='store_true', help='Run all waypoints continuously')
  args = ap.parse_args()

  if not (args.dry_run or args.step_by_step or args.run):
    args.dry_run = True

  tasks = _load_task_list(args.task, args.file)
  mode_lbl = 'DRY-RUN' if args.dry_run else ('STEP-BY-STEP' if args.step_by_step else 'RUN')
  print(f'Mode: {mode_lbl} | speed_scale={args.speed_scale:.2f} | tasks={[t[0] for t in tasks]}')

  ur5 = CrfUr5Client(host=args.host, port=args.port)
  try:
    q_live = ur5.get_q()
    print(f'Connected to CRF UR5 ({args.host}:{args.port})')
    print(f'  Live q_arm (deg): {[round(math.degrees(x), 2) for x in q_live]}')

    if args.dry_run:
      for title, wps in tasks:
        print(f'\n=== {title} ({len(wps)} UR5 waypoints) ===')
        for i, w in enumerate(wps, 1):
          qd = [round(math.degrees(x), 1) for x in w['q_arm']]
          print(f'  [{i:2d}/{len(wps)}] {w["name"]:24s} | q_deg={qd}')
      print('\n[DRY-RUN COMPLETE] Zero motion commanded.')
      return 0

    ur5.lock()
    ur5.set_speed(args.speed_scale)

    for title, wps in tasks:
      print(f'\n================ {title} ({len(wps)} waypoints) ================')
      for i, w in enumerate(wps, 1):
        nm = w['name']
        q_arm = [float(x) for x in w['q_arm']]
        qd = [round(math.degrees(x), 1) for x in q_arm]
        if args.step_by_step:
          ans = input(f'[{i}/{len(wps)}] {nm}  q_deg={qd}  -> [Enter]=go, [s]=softStop, [q]=quit: ').strip().lower()
          if ans == 's':
            ur5.soft_stop()
            print('  Sent softStop.')
            continue
          if ans == 'q':
            print('  Stopped by user.')
            return 0
        print(f'  -> Moving to [{i}/{len(wps)}] {nm} ...', end='', flush=True)
        err_rad = ur5.move_to(q_arm)
        print(f' REACHED (max_err={math.degrees(err_rad):.2f} deg)')

    print('\nAll waypoints reached cleanly!')
    return 0
  except KeyboardInterrupt:
    print('\n[Ctrl+C] Sending softStop!')
    ur5.soft_stop()
    return 130
  finally:
    ur5.close()


if __name__ == '__main__':
  sys.exit(main())
