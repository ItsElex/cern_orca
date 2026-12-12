#!/usr/bin/env python3
"""Unified Web Control GUI for BOTH MuJoCo-only Simulation AND Physical UR5 CB3 + Digital Twin.

Features:
  - Target Switch: [ SIM ONLY (MuJoCo) ] <-> [ REAL UR5 + TWIN ]
    * Automatically defaults to SIM ONLY if --sim-only is passed or the physical UR5 is offline.
    * In SIM ONLY mode: drive full Arm + 17-DOF ORCA Hand tasks in MuJoCo with zero hardware,
      adjust sim speed, switch cameras, and click "Reload Sim" after editing waypoints/scenes.
    * In REAL UR5 mode: safety-first ARM MOTION lock, live 125 Hz UR5 CB3 joint angles,
      vel/acc/pause sliders, and always-active RED STOP (stopj(2.0) + kill script).
  - Embedded dark-mode 3D MuJoCo Digital Twin viewport right alongside the controls.

Usage:
  python3 ur5_gui.py                             # Auto-detect UR5; works offline in MuJoCo Sim too
  python3 ur5_gui.py --sim-only                  # Force MuJoCo-only simulation mode (no UR5 polling)
  python3 ur5_gui.py --ip 172.31.1.148           # Custom UR5 CB3 IP
"""
from __future__ import annotations

import argparse
from collections import deque
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import os
from pathlib import Path
import signal
import socket
import struct
import subprocess
import sys
import threading
import time
from typing import Any
import urllib.request

HERE = Path(__file__).resolve().parent
DEFAULT_UR5_IP = '172.31.1.148'
PORT_SECONDARY = 30002
PORT_REALTIME = 30003

ROBOT_MODES = {
    -1: 'NO_CONTROLLER', 0: 'DISCONNECTED', 1: 'CONFIRM_SAFETY', 2: 'BOOTING',
    3: 'POWER_OFF', 4: 'POWER_ON', 5: 'IDLE', 6: 'BACKDRIVE',
    7: 'RUNNING', 8: 'UPDATING_FIRMWARE',
}
SAFETY_MODES = {
    1: 'NORMAL', 2: 'REDUCED', 3: 'PROTECTIVE_STOP', 4: 'RECOVERY',
    5: 'SAFEGUARD_STOP', 6: 'SYSTEM_ESTOP', 7: 'ROBOT_ESTOP', 8: 'VIOLATION', 9: 'FAULT',
}

CAM_PRESETS = ['Wide', 'Cut', 'Screw', 'Bottle', 'Drill', 'Thumbs Up']

# Unified task buttons: work in BOTH Real UR5 mode (via ur5_slow_move.py) AND MuJoCo Sim mode!
PRESETS: list[dict[str, Any]] = [
    {'id': 'home',    'label': 'Move to Home',    'desc': 'Return to Home pose',           'motion': True,  'sim_key': 'home',      'real_args': ['--home-only', '--run', '--yes']},
    {'id': 'task1',   'label': '1. Cable Cut',    'desc': 'Cut station waypoints',         'motion': True,  'sim_key': 'cut',       'real_args': ['--task', '1', '--run', '--yes']},
    {'id': 'task2',   'label': '2. Screwdriver',  'desc': 'Screwdriver + bolt station',    'motion': True,  'sim_key': 'screw',     'real_args': ['--task', '2', '--run', '--yes']},
    {'id': 'task3',   'label': '3. Bottle Cap',   'desc': 'Bottle cap (~130° W3 jump)',    'motion': True,  'sim_key': 'bottle',    'real_args': ['--task', '3', '--run', '--yes']},
    {'id': 'task4',   'label': '4. DeWalt Drill', 'desc': 'DeWalt drill + trigger pull',   'motion': True,  'sim_key': 'drill',     'real_args': ['--task', '4', '--run', '--yes']},
    {'id': 'task5',   'label': '5. Thumbs Up',    'desc': 'Finale pose (~129° W3 jump)',   'motion': True,  'sim_key': 'thumbs_up', 'real_args': ['--task', '5', '--run', '--yes']},
    {'id': 'rj45',    'label': 'RJ45 Switch',     'desc': 'Sim-only crowded switch grasp', 'motion': True,  'sim_key': 'rj45',      'real_args': None},
    {'id': 'all',     'label': 'Run All Tasks',   'desc': 'Full sequential showcase',      'motion': True,  'sim_key': '__all__',   'real_args': ['--task', 'all', '--run', '--yes']},
    {'id': 'dry_all', 'label': 'Dry-Run Check',   'desc': 'Zero motion — check UR5 deltas','motion': False, 'sim_key': None,        'real_args': ['--task', 'all', '--dry-run']},
]


class TwinApiClient:
  """Talks to digital_twin_plugin.py's localhost JSON API (:8799)."""

  def __init__(self, base_url: str) -> None:
    self.base_url = base_url.rstrip('/')

  def get_state(self) -> dict[str, Any]:
    try:
      with urllib.request.urlopen(f'{self.base_url}/state', timeout=0.35) as r:
        data = json.loads(r.read().decode('utf-8'))
        data['connected'] = True
        return data
    except Exception:
      return {
          'connected': False,
          'mode': 'sim',
          'sim_running': False,
          'sim_task': '',
          'sim_status': 'MuJoCo Twin connecting...',
          'sim_speed': 1.0,
          'q_rad': [0.0] * 6,
          'q_deg': [0.0] * 6,
          'qd_deg_s': [0.0] * 6,
      }

  def send_cmd(self, action: str, arg: Any = '') -> tuple[bool, str]:
    try:
      body = json.dumps({'action': action, 'arg': arg}).encode('utf-8')
      req = urllib.request.Request(
          f'{self.base_url}/cmd',
          data=body,
          headers={'Content-Type': 'application/json'},
          method='POST',
      )
      with urllib.request.urlopen(req, timeout=1.0) as r:
        res = json.loads(r.read().decode('utf-8'))
        return bool(res.get('ok', True)), str(res.get('error', 'OK'))
    except Exception as exc:
      return False, f'MuJoCo Twin API unreachable ({exc})'


class Ur5Telemetry:
  """Persistent read-only 125 Hz UR5 RT port 30003 reader."""

  def __init__(self, ip: str, enabled: bool = True) -> None:
    self.ip = ip
    self.enabled = enabled
    self._lock = threading.Lock()
    self._stop = threading.Event()
    self.state: dict[str, Any] = {
        'ip': ip,
        'connected': False,
        'q_rad': [0.0] * 6,
        'q_deg': [0.0] * 6,
        'qd_deg_s': [0.0] * 6,
        'max_qd_deg_s': 0.0,
        'robot_mode': 'SIM_ONLY' if not enabled else 'OFFLINE',
        'safety_mode': 'SIM' if not enabled else 'UNKNOWN',
        'hz': 0.0,
        'error': '' if not enabled else 'connecting...',
    }
    if enabled:
      threading.Thread(target=self._loop, daemon=True, name='ur5-gui-rt').start()

  @staticmethod
  def _recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
      chunk = sock.recv(n - len(buf))
      if not chunk:
        raise ConnectionError('UR5 RT socket closed')
      buf.extend(chunk)
    return bytes(buf)

  def _loop(self) -> None:
    while not self._stop.is_set():
      sock: socket.socket | None = None
      try:
        sock = socket.create_connection((self.ip, PORT_REALTIME), timeout=1.5)
        sock.settimeout(2.0)
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        count, t0 = 0, time.monotonic()
        hz = 0.0
        while not self._stop.is_set():
          hdr = self._recv_exact(sock, 4)
          plen = struct.unpack('!I', hdr)[0]
          if plen < 820 or plen > 4096:
            raise RuntimeError(f'Bad packet len {plen}')
          buf = hdr + self._recv_exact(sock, plen - 4)
          q = list(struct.unpack('!6d', buf[252:300]))
          qd = list(struct.unpack('!6d', buf[300:348]))
          rm = int(round(struct.unpack('!d', buf[756:764])[0]))
          sm = int(round(struct.unpack('!d', buf[812:820])[0]))
          count += 1
          now = time.monotonic()
          if now - t0 >= 0.5:
            hz = count / (now - t0)
            count, t0 = 0, now
          qd_deg = [round(math.degrees(v), 1) for v in qd]
          with self._lock:
            self.state.update({
                'connected': True,
                'q_rad': [round(x, 5) for x in q],
                'q_deg': [round(math.degrees(x), 2) for x in q],
                'qd_deg_s': qd_deg,
                'max_qd_deg_s': round(max(abs(v) for v in qd_deg), 1),
                'robot_mode': ROBOT_MODES.get(rm, str(rm)),
                'safety_mode': SAFETY_MODES.get(sm, str(sm)),
                'hz': round(hz, 1),
                'error': '',
            })
      except Exception as exc:
        with self._lock:
          self.state.update({
              'connected': False,
              'robot_mode': 'OFFLINE',
              'hz': 0.0,
              'error': str(exc),
          })
        time.sleep(1.5)
      finally:
        if sock:
          try:
            sock.close()
          except Exception:
            pass

  def snapshot(self) -> dict[str, Any]:
    with self._lock:
      return dict(self.state)


def send_stopj(ip: str, decel: float = 2.0) -> tuple[bool, str]:
  try:
    with socket.create_connection((ip, PORT_SECONDARY), timeout=1.5) as s:
      s.sendall(f'stopj({decel:.2f})\n'.encode('ascii'))
    return True, f'Sent stopj({decel:.2f}) to {ip}:{PORT_SECONDARY}'
  except Exception as exc:
    return False, f'stopj skipped/failed: {exc}'


class ScriptRunner:
  """Coordinates both MuJoCo Sim commands and physical UR5 subprocesses."""

  def __init__(self, ip: str, twin_api: TwinApiClient, sim_only_default: bool = False) -> None:
    self.ip = ip
    self.twin_api = twin_api
    self.sim_only_default = sim_only_default
    self._lock = threading.Lock()
    self._proc: subprocess.Popen[str] | None = None
    self._active_id: str | None = None
    self._active_label: str = ''
    self._last_exit: int | None = None
    self._logs: deque[dict[str, Any]] = deque(maxlen=400)
    self._seq = 0
    self.log('GUI ready. Use [SIM ONLY (MuJoCo)] offline or [REAL UR5 + TWIN] at the bench.')

  def log(self, text: str) -> None:
    with self._lock:
      self._seq += 1
      ts = time.strftime('%H:%M:%S')
      self._logs.append({'seq': self._seq, 'ts': ts, 'line': text})

  def run_preset(self, target: str, preset_id: str, vel: float, acc: float, pause: float, sim_speed: float) -> tuple[bool, str]:
    preset = next((p for p in PRESETS if p['id'] == preset_id), None)
    if preset is None:
      return False, f'Unknown preset: {preset_id}'

    # --- MuJoCo Simulation Mode (no hardware touched!) ---
    if target == 'sim':
      sim_key = preset.get('sim_key')
      if not sim_key:
        return False, f'"{preset["label"]}" is only for Real UR5 mode.'
      self.twin_api.send_cmd('speed', max(0.2, min(4.0, float(sim_speed))))
      if sim_key == '__all__':
        ok, msg = self.twin_api.send_cmd('play_all')
      else:
        ok, msg = self.twin_api.send_cmd('play_task', sim_key)
      if ok:
        self.log(f'>>> [SIM] Playing "{preset["label"]}" at {sim_speed:.2f}x in MuJoCo')
      else:
        self.log(f'!!! [SIM ERROR] {msg}')
      return ok, msg

    # --- Real UR5 CB3 Mode ---
    real_args = preset.get('real_args')
    if not real_args:
      return False, f'"{preset["label"]}" is Sim-only (no UR5 hardware waypoints configured).'

    # Ensure 3D twin mirrors the real UR5 while moving
    self.twin_api.send_cmd('mode_live')

    vel = max(0.03, min(float(vel), 0.80))
    acc = max(0.05, min(float(acc), 1.50))
    pause = max(0.0, min(float(pause), 5.0))

    cmd = [
        sys.executable, '-u', str(HERE / 'ur5_slow_move.py'),
        '--ip', self.ip,
        '--vel', f'{vel:.3f}',
        '--acc', f'{acc:.3f}',
        '--pause', f'{pause:.2f}',
        *real_args,
    ]

    with self._lock:
      if self._proc is not None and self._proc.poll() is None:
        return False, f'Already running: {self._active_label}. Stop it first.'
      self._active_id = preset_id
      self._active_label = preset['label']
      self._last_exit = None
      self._proc = subprocess.Popen(
          cmd,
          cwd=str(HERE),
          stdout=subprocess.PIPE,
          stderr=subprocess.STDOUT,
          text=True,
          bufsize=1,
      )
      proc = self._proc

    self.log(f'>>> [REAL UR5] START [{preset["label"]}]: {" ".join(cmd[2:])}')
    threading.Thread(target=self._reader, args=(proc, preset['label']), daemon=True).start()
    return True, f'Started {preset["label"]}'

  def _reader(self, proc: subprocess.Popen[str], label: str) -> None:
    assert proc.stdout is not None
    try:
      for raw in proc.stdout:
        line = raw.rstrip('\r\n')
        if line:
          self.log(line)
    finally:
      rc = proc.wait()
      with self._lock:
        if self._proc is proc:
          self._proc = None
          self._active_id = None
          self._active_label = ''
          self._last_exit = rc
      self.log(f'<<< FINISHED [{label}] (exit={rc})')

  def emergency_stop(self, target: str, ur5_connected: bool) -> dict[str, Any]:
    # Always stop MuJoCo sim replay too
    self.twin_api.send_cmd('stop_sim')
    self.log('!!! STOP triggered (stopped MuJoCo sim replay)')

    ok, msg = True, 'Stopped MuJoCo simulation'
    if target == 'real' or ur5_connected:
      ok, msg = send_stopj(self.ip, decel=2.0)
      self.log(f'!!! UR5 EMERGENCY STOP: {msg}')

    killed = False
    with self._lock:
      proc = self._proc
    if proc is not None and proc.poll() is None:
      try:
        if os.name == 'nt':
          proc.terminate()
        else:
          proc.send_signal(signal.SIGINT)
        proc.wait(timeout=1.5)
      except Exception:
        try:
          proc.kill()
        except Exception:
          pass
      killed = True
      self.log('!!! Terminated active UR5 script process.')
    return {'ok': ok, 'message': msg, 'killed_script': killed}

  def status(self, since_seq: int = 0) -> dict[str, Any]:
    with self._lock:
      running = self._proc is not None and self._proc.poll() is None
      lines = [entry for entry in self._logs if entry['seq'] > since_seq]
      return {
          'running': running,
          'active_id': self._active_id if running else None,
          'active_label': self._active_label if running else '',
          'last_exit': self._last_exit,
          'seq': self._seq,
          'logs': lines,
      }


HTML_PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>UR5 + ORCA Control Panel</title>
<style>
  :root {
    --bg: #0f131a; --panel: #171c26; --card: #1e2533; --border: #2c3547;
    --text: #e6ecf5; --muted: #8b98b0; --green: #38d97c; --amber: #f5b041;
    --red: #ef4444; --red-dark: #b91c1c; --blue: #3b82f6; --cyan: #22d3ee;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    font-family: -apple-system, BlinkMacSystemFont, "Inter", "Segoe UI", Roboto, sans-serif;
    background: var(--bg); color: var(--text); height: 100vh; overflow: hidden;
    display: flex;
  }
  .sidebar {
    width: 445px; min-width: 395px; height: 100vh; overflow-y: auto;
    background: var(--panel); border-right: 1px solid var(--border);
    padding: 13px; display: flex; flex-direction: column; gap: 10px;
  }
  .twin-pane { flex: 1; height: 100vh; display: flex; flex-direction: column; background: #090c10; }
  .twin-bar {
    height: 38px; background: var(--panel); border-bottom: 1px solid var(--border);
    display: flex; align-items: center; justify-content: space-between; padding: 0 12px; gap: 8px;
    font-size: 12px; color: var(--muted);
  }
  .cam-group { display: flex; align-items: center; gap: 5px; flex-wrap: wrap; }
  .twin-frame { flex: 1; border: none; width: 100%; height: 100%; }

  .header { display: flex; align-items: center; justify-content: space-between; gap: 8px; }
  .title { font-size: 16px; font-weight: 700; }
  .badge {
    font-size: 11px; font-weight: 700; padding: 4px 9px; border-radius: 999px;
    background: #2b3242; color: var(--amber); white-space: nowrap;
  }
  .badge.live { background: rgba(56,217,124,0.16); color: var(--green); border: 1px solid rgba(56,217,124,0.4); }
  .badge.sim  { background: rgba(34,211,238,0.15); color: var(--cyan); border: 1px solid rgba(34,211,238,0.45); }
  .badge.fault { background: rgba(239,68,68,0.18); color: #fca5a5; border: 1px solid rgba(239,68,68,0.5); }

  .mode-tabs { display: grid; grid-template-columns: 1fr 1fr; gap: 6px; }
  .tab-btn {
    padding: 9px 10px; border-radius: 8px; border: 1px solid var(--border);
    background: #131823; color: var(--muted); font-size: 12px; font-weight: 700;
    cursor: pointer; transition: 0.12s;
  }
  .tab-btn.active-sim {
    background: rgba(34,211,238,0.16); color: var(--cyan); border-color: rgba(34,211,238,0.65);
  }
  .tab-btn.active-real {
    background: rgba(56,217,124,0.16); color: var(--green); border-color: rgba(56,217,124,0.65);
  }

  .estop-btn {
    width: 100%; padding: 12px; border: none; border-radius: 10px; cursor: pointer;
    background: linear-gradient(180deg, var(--red), var(--red-dark));
    color: #fff; font-size: 14px; font-weight: 800; letter-spacing: 0.6px;
    box-shadow: 0 4px 16px rgba(239,68,68,0.32);
  }
  .estop-btn:hover { filter: brightness(1.08); }
  .estop-btn:active { transform: scale(0.985); }

  .card {
    background: var(--card); border: 1px solid var(--border);
    border-radius: 10px; padding: 10px 12px;
  }
  .card-title {
    font-size: 11px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.7px;
    color: var(--muted); margin-bottom: 8px; display: flex; justify-content: space-between; align-items: center;
  }
  .joints-grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 6px; }
  .jbox {
    background: #131823; border: 1px solid #263042; border-radius: 7px; padding: 6px 8px;
  }
  .jname { font-size: 10px; color: var(--muted); font-weight: 600; }
  .jdeg { font-family: ui-monospace, "JetBrains Mono", monospace; font-size: 15px; font-weight: 700; color: #f8fafc; margin-top: 1px; }
  .jrad { font-family: ui-monospace, monospace; font-size: 10px; color: var(--muted); }
  .jvel { font-family: ui-monospace, monospace; font-size: 10px; color: var(--cyan); }

  .arm-row {
    display: flex; align-items: center; justify-content: space-between; gap: 10px;
    padding: 8px 10px; border-radius: 8px; border: 1px solid var(--border); background: #131823;
  }
  .arm-row.armed { border-color: rgba(245,176,65,0.65); background: rgba(245,176,65,0.09); }
  .switch { position: relative; width: 44px; height: 22px; cursor: pointer; }
  .switch input { display: none; }
  .slider { position: absolute; inset: 0; background: #334155; border-radius: 999px; transition: 0.18s; }
  .slider:before {
    content: ""; position: absolute; width: 16px; height: 16px; left: 3px; top: 3px;
    background: #fff; border-radius: 50%; transition: 0.18s;
  }
  input:checked + .slider { background: var(--amber); }
  input:checked + .slider:before { transform: translateX(22px); }

  .ctrl-row { display: flex; align-items: center; gap: 8px; margin-top: 6px; font-size: 12px; }
  .ctrl-row label { width: 92px; color: var(--muted); }
  .ctrl-row input[type=range] { flex: 1; accent-color: var(--blue); }
  .ctrl-val { width: 94px; text-align: right; font-family: ui-monospace, monospace; font-size: 12px; }

  .btn-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 6px; }
  .run-btn {
    padding: 8px 9px; border-radius: 8px; border: 1px solid #324159;
    background: #232d40; color: var(--text); text-align: left; cursor: pointer;
    transition: background 0.12s, border-color 0.12s;
  }
  .run-btn:hover:not(:disabled) { background: #2c3a54; border-color: var(--blue); }
  .run-btn:disabled { opacity: 0.38; cursor: not-allowed; }
  .run-btn.active { border-color: var(--green); background: rgba(56,217,124,0.16); }
  .run-btn.primary { border-color: rgba(59,130,246,0.6); background: rgba(59,130,246,0.18); }
  .run-btn .blabel { font-size: 12.5px; font-weight: 700; display: block; }
  .run-btn .bdesc { font-size: 10px; color: var(--muted); display: block; margin-top: 1px; }

  .small-btn {
    padding: 4px 8px; font-size: 11px; border-radius: 6px; border: 1px solid var(--border);
    background: #131823; color: var(--cyan); cursor: pointer;
  }
  .small-btn:hover { border-color: var(--cyan); background: #1a2333; }
  .hidden { display: none !important; }

  .logbox {
    background: #0b0e14; border: 1px solid #242d3d; border-radius: 8px;
    padding: 8px; height: 155px; overflow-y: auto;
    font-family: ui-monospace, "JetBrains Mono", monospace; font-size: 11px; line-height: 1.4;
    color: #cbd5e1; white-space: pre-wrap; word-break: break-word;
  }
  .log-ts { color: #64748b; }
  .log-err { color: #fca5a5; font-weight: 700; }
  .log-ok { color: var(--green); }
</style>
</head>
<body>
  <div class="sidebar">
    <div class="header">
      <div class="title">UR5 + ORCA Control</div>
      <div id="conn-badge" class="badge">CONNECTING...</div>
    </div>

    <div class="mode-tabs">
      <button id="tab-sim"  class="tab-btn" onclick="setTarget('sim')">SIM ONLY (MuJoCo)</button>
      <button id="tab-real" class="tab-btn" onclick="setTarget('real')">REAL UR5 + TWIN</button>
    </div>

    <button id="stop-btn" class="estop-btn" onclick="triggerStop()">
      STOP (stopj / Stop Sim) &nbsp;[Esc]
    </button>

    <div class="card">
      <div class="card-title">
        <span id="ur5-meta">Joint Angles</span>
        <button class="small-btn" onclick="copyPose()">Copy q_arm JSON</button>
      </div>
      <div class="joints-grid" id="joints-grid"></div>
    </div>

    <div class="card">
      <div class="card-title">
        <span id="ctrl-title">Controls</span>
        <span id="run-state" style="color:var(--muted)">Idle</span>
      </div>

      <!-- Real UR5 controls -->
      <div id="real-controls">
        <div class="arm-row" id="arm-row">
          <div>
            <div style="font-size:12.5px;font-weight:700;" id="arm-label">MOTION DISARMED (Safe)</div>
            <div style="font-size:10.5px;color:var(--muted);">Flip with E-Stop in hand to enable UR5 moves</div>
          </div>
          <label class="switch">
            <input type="checkbox" id="arm-toggle" onchange="updateUI()">
            <span class="slider"></span>
          </label>
        </div>
        <div class="ctrl-row">
          <label>UR5 Speed</label>
          <input type="range" id="vel" min="0.05" max="0.80" step="0.05" value="0.15" oninput="updateSliders()">
          <span class="ctrl-val" id="vel-val">0.15 (8.6°/s)</span>
        </div>
        <div class="ctrl-row">
          <label>UR5 Accel</label>
          <input type="range" id="acc" min="0.10" max="1.50" step="0.05" value="0.30" oninput="updateSliders()">
          <span class="ctrl-val" id="acc-val">0.30 rad/s²</span>
        </div>
        <div class="ctrl-row">
          <label>WP Pause</label>
          <input type="range" id="pause" min="0.0" max="1.5" step="0.1" value="0.3" oninput="updateSliders()">
          <span class="ctrl-val" id="pause-val">0.3 s</span>
        </div>
      </div>

      <!-- MuJoCo Sim-Only controls -->
      <div id="sim-controls" class="hidden">
        <div class="ctrl-row" style="margin-top:0;">
          <label>Sim Speed</label>
          <input type="range" id="sim-speed" min="0.25" max="3.0" step="0.25" value="1.0" oninput="updateSliders(); sendTwin('speed', parseFloat(this.value))">
          <span class="ctrl-val" id="sim-speed-val">1.00x</span>
        </div>
        <div style="display:flex;gap:6px;margin-top:8px;">
          <button class="small-btn" style="flex:1;" onclick="reloadSimModel()">Reload Sim &amp; Waypoints</button>
          <button class="small-btn" onclick="sendTwin('hand_preset','open')">Hand Open</button>
          <button class="small-btn" onclick="sendTwin('hand_preset','thumbs_up')">Thumbs Up</button>
        </div>
      </div>

      <div class="btn-grid" id="btn-grid" style="margin-top:10px;"></div>
    </div>

    <div class="card" style="flex:1;display:flex;flex-direction:column;">
      <div class="card-title">
        <span>Output Log</span>
        <button class="small-btn" onclick="document.getElementById('logbox').innerHTML=''">Clear</button>
      </div>
      <div class="logbox" id="logbox"></div>
    </div>
  </div>

  <div class="twin-pane">
    <div class="twin-bar">
      <div class="cam-group">
        <span style="margin-right:4px;">Camera:</span>
        __CAM_BUTTONS__
      </div>
      <div class="cam-group">
        <button class="small-btn" onclick="reloadSimModel()">Reload Scene</button>
        <button class="small-btn" onclick="reloadTwin()">Reload Frame</button>
        <a href="__TWIN_URL__" target="_blank" style="color:var(--cyan);text-decoration:none;margin-left:4px;">Full ↗</a>
      </div>
    </div>
    <iframe id="twin-frame" class="twin-frame" src="__TWIN_URL__"></iframe>
  </div>

<script>
const JOINT_NAMES = ['J1 Base', 'J2 Shoulder', 'J3 Elbow', 'J4 Wrist1', 'J5 Wrist2', 'J6 Wrist3'];
const PRESETS = __PRESETS_JSON__;
const INITIAL_TARGET = '__INITIAL_TARGET__';
let target = INITIAL_TARGET; // 'sim' | 'real'
let userChoseTarget = (INITIAL_TARGET === 'sim');
let lastSeq = 0;
let lastState = null;
let scriptRunning = false;
let activeId = null;

function initUI() {
  const jg = document.getElementById('joints-grid');
  jg.innerHTML = JOINT_NAMES.map((n, i) => `
    <div class="jbox">
      <div class="jname">${n}</div>
      <div class="jdeg" id="jdeg-${i}">  0.0°</div>
      <div class="jrad" id="jrad-${i}">0.000 rad</div>
      <div class="jvel" id="jvel-${i}">0.0°/s</div>
    </div>`).join('');

  const bg = document.getElementById('btn-grid');
  bg.innerHTML = PRESETS.map(p => `
    <button class="run-btn ${p.id === 'all' ? 'primary' : ''}" id="btn-${p.id}" onclick="runPreset('${p.id}')">
      <span class="blabel">${p.label}</span>
      <span class="bdesc">${p.desc}</span>
    </button>`).join('');
  updateSliders();
  updateUI();
}

function updateSliders() {
  const v = parseFloat(document.getElementById('vel').value);
  const a = parseFloat(document.getElementById('acc').value);
  const p = parseFloat(document.getElementById('pause').value);
  const s = parseFloat(document.getElementById('sim-speed').value);
  document.getElementById('vel-val').textContent = `${v.toFixed(2)} (${(v*180/Math.PI).toFixed(1)}°/s)`;
  document.getElementById('acc-val').textContent = `${a.toFixed(2)} rad/s²`;
  document.getElementById('pause-val').textContent = `${p.toFixed(1)} s`;
  document.getElementById('sim-speed-val').textContent = `${s.toFixed(2)}x`;
}

async function setTarget(mode) {
  userChoseTarget = true;
  target = mode;
  document.getElementById('arm-toggle').checked = false;
  await sendTwin(mode === 'sim' ? 'mode_sim' : 'mode_live');
  updateUI();
}

function updateUI() {
  const isSim = (target === 'sim');
  document.getElementById('tab-sim').className = 'tab-btn ' + (isSim ? 'active-sim' : '');
  document.getElementById('tab-real').className = 'tab-btn ' + (!isSim ? 'active-real' : '');
  document.getElementById('real-controls').classList.toggle('hidden', isSim);
  document.getElementById('sim-controls').classList.toggle('hidden', !isSim);
  document.getElementById('ctrl-title').textContent = isSim ? 'MuJoCo Simulation (Arm + 17-DOF Hand)' : 'Real UR5 CB3 Controls';
  document.getElementById('stop-btn').textContent = isSim ? 'STOP SIMULATION  [Esc]' : 'STOP UR5 & KILL SCRIPT (stopj)  [Esc]';

  const armed = document.getElementById('arm-toggle').checked;
  const row = document.getElementById('arm-row');
  const lbl = document.getElementById('arm-label');
  row.classList.toggle('armed', armed);
  lbl.textContent = armed ? 'MOTION ARMED (Live UR5!)' : 'MOTION DISARMED (Safe)';
  lbl.style.color = armed ? 'var(--amber)' : 'var(--text)';

  for (const p of PRESETS) {
    const btn = document.getElementById('btn-' + p.id);
    if (!btn) continue;
    if (isSim) {
      const supported = Boolean(p.sim_key);
      btn.classList.toggle('hidden', !supported);
      btn.classList.remove('active');
      btn.disabled = !supported;
    } else {
      const supported = Boolean(p.real_args);
      btn.classList.toggle('hidden', !supported);
      btn.classList.toggle('active', scriptRunning && activeId === p.id);
      btn.disabled = !supported || scriptRunning || (p.motion && !armed);
    }
  }
}

async function sendTwin(action, arg='') {
  try {
    await fetch('/api/twin', {
      method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({action, arg}),
    });
  } catch (e) {}
}

async function reloadSimModel() {
  appendLog('>>> Reloading MuJoCo scene & waypoint JSONs...');
  await sendTwin('reload_model');
  setTimeout(reloadTwin, 450);
}

async function runPreset(id) {
  const vel = parseFloat(document.getElementById('vel').value);
  const acc = parseFloat(document.getElementById('acc').value);
  const pause = parseFloat(document.getElementById('pause').value);
  const sim_speed = parseFloat(document.getElementById('sim-speed').value);
  const res = await fetch('/api/run', {
    method: 'POST', headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({target, id, vel, acc, pause, sim_speed}),
  });
  const data = await res.json();
  if (!data.ok) alert(data.message);
  poll();
}

async function triggerStop() {
  await fetch('/api/stop', {
    method: 'POST', headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({target}),
  });
  document.getElementById('arm-toggle').checked = false;
  updateUI();
  poll();
}

function copyPose() {
  if (!lastState) return;
  const src = (target === 'sim') ? lastState.twin : lastState.ur5;
  const txt = JSON.stringify({q_arm: src.q_rad, q_arm_deg: src.q_deg});
  navigator.clipboard.writeText(txt).catch(() => {});
  appendLog(`Copied ${target.toUpperCase()} pose: ` + txt);
}

function reloadTwin() {
  const f = document.getElementById('twin-frame');
  f.src = f.src;
}

function appendLog(line, ts='') {
  const box = document.getElementById('logbox');
  const div = document.createElement('div');
  const cls = line.includes('!!!') || line.includes('ABORTED') || line.includes('ERROR') ? 'log-err'
            : line.includes('REACHED') || line.includes('cleanly') || line.includes('[SIM]') ? 'log-ok' : '';
  div.innerHTML = (ts ? `<span class="log-ts">[${ts}]</span> ` : '') + `<span class="${cls}"></span>`;
  div.querySelector('span:last-child').textContent = line;
  box.appendChild(div);
  box.scrollTop = box.scrollHeight;
}

async function poll() {
  try {
    const res = await fetch('/api/state?since=' + lastSeq);
    const data = await res.json();
    lastState = data;
    const u = data.ur5;
    const t = data.twin;

    // Auto-select SIM ONLY if user hasn't picked and UR5 is offline
    if (!userChoseTarget && !u.connected && t.connected) {
      target = 'sim';
      sendTwin('mode_sim');
    } else if (!userChoseTarget && u.connected) {
      target = 'real';
    }

    const badge = document.getElementById('conn-badge');
    if (target === 'sim') {
      badge.className = 'badge ' + (t.connected ? 'sim' : '');
      badge.textContent = t.connected ? 'MUJOCO SIM ONLY' : 'MUJOCO CONNECTING...';
      document.getElementById('ur5-meta').textContent = 'Simulated UR5 Joints (MuJoCo)';
    } else if (u.connected) {
      const ok = u.robot_mode === 'RUNNING' && (u.safety_mode === 'NORMAL' || u.safety_mode === 'REDUCED');
      badge.className = 'badge ' + (ok ? 'live' : 'fault');
      badge.textContent = `${u.robot_mode} · ${u.safety_mode} (${u.hz.toFixed(0)} Hz)`;
      document.getElementById('ur5-meta').textContent = `Live UR5 (${u.ip}) · Peak ${u.max_qd_deg_s.toFixed(1)}°/s`;
    } else {
      badge.className = 'badge';
      badge.textContent = 'UR5 OFFLINE';
      document.getElementById('ur5-meta').textContent = `UR5 Offline (${u.ip}) — switch to SIM ONLY`;
    }

    const src = (target === 'sim') ? t : u;
    for (let i = 0; i < 6; i++) {
      document.getElementById('jdeg-' + i).textContent = (src.q_deg[i] || 0).toFixed(1) + '°';
      document.getElementById('jrad-' + i).textContent = (src.q_rad[i] || 0).toFixed(4) + ' rad';
      document.getElementById('jvel-' + i).textContent = (src.qd_deg_s[i] || 0).toFixed(1) + '°/s';
    }

    const r = data.runner;
    scriptRunning = r.running;
    activeId = r.active_id;
    const rs = document.getElementById('run-state');
    if (target === 'sim') {
      rs.textContent = t.sim_status || 'Sim Idle';
      rs.style.color = t.sim_running ? 'var(--cyan)' : 'var(--muted)';
    } else {
      rs.textContent = r.running ? `RUNNING: ${r.active_label}` : 'Idle';
      rs.style.color = r.running ? 'var(--green)' : 'var(--muted)';
    }

    for (const entry of r.logs) {
      appendLog(entry.line, entry.ts);
      lastSeq = Math.max(lastSeq, entry.seq);
    }
    updateUI();
  } catch (e) {}
}

document.addEventListener('keydown', (e) => {
  if (e.key === 'Escape') triggerStop();
});

initUI();
poll();
setInterval(poll, 120);
</script>
</body>
</html>
"""


def make_handler(telemetry: Ur5Telemetry, twin_api: TwinApiClient, runner: ScriptRunner, twin_url: str, sim_only: bool):
  cam_html = ''.join(
      f'<button class="small-btn" onclick="sendTwin(\'camera\',\'{c}\')">{c}</button>'
      for c in CAM_PRESETS
  )
  rendered_html = (
      HTML_PAGE
      .replace('__TWIN_URL__', twin_url)
      .replace('__PRESETS_JSON__', json.dumps(PRESETS))
      .replace('__CAM_BUTTONS__', cam_html)
      .replace('__INITIAL_TARGET__', 'sim' if sim_only else 'real')
      .encode('utf-8')
  )

  class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt: str, *args: Any) -> None:
      return

    def _send_json(self, obj: dict[str, Any], code: int = 200) -> None:
      body = json.dumps(obj).encode('utf-8')
      self.send_response(code)
      self.send_header('Content-Type', 'application/json')
      self.send_header('Content-Length', str(len(body)))
      self.end_headers()
      self.wfile.write(body)

    def do_GET(self) -> None:
      if self.path == '/' or self.path.startswith('/?'):
        self.send_response(HTTPStatus.OK)
        self.send_header('Content-Type', 'text/html; charset=utf-8')
        self.send_header('Content-Length', str(len(rendered_html)))
        self.end_headers()
        self.wfile.write(rendered_html)
        return
      if self.path.startswith('/api/state'):
        since = 0
        if 'since=' in self.path:
          try:
            since = int(self.path.split('since=', 1)[1].split('&', 1)[0])
          except ValueError:
            since = 0
        self._send_json({
            'ur5': telemetry.snapshot(),
            'twin': twin_api.get_state(),
            'runner': runner.status(since),
        })
        return
      self.send_error(HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:
      length = int(self.headers.get('Content-Length', '0'))
      raw = self.rfile.read(length) if length > 0 else b'{}'
      if self.path == '/api/stop':
        try:
          req = json.loads(raw.decode('utf-8'))
        except Exception:
          req = {}
        u = telemetry.snapshot()
        self._send_json(runner.emergency_stop(str(req.get('target', 'real')), bool(u['connected'])))
        return
      if self.path == '/api/twin':
        try:
          req = json.loads(raw.decode('utf-8'))
          ok, msg = twin_api.send_cmd(str(req.get('action', '')), req.get('arg', ''))
          self._send_json({'ok': ok, 'message': msg}, 200 if ok else 502)
        except Exception as exc:
          self._send_json({'ok': False, 'message': str(exc)}, 400)
        return
      if self.path == '/api/run':
        try:
          req = json.loads(raw.decode('utf-8'))
          ok, msg = runner.run_preset(
              str(req.get('target', 'sim')),
              str(req.get('id', '')),
              float(req.get('vel', 0.15)),
              float(req.get('acc', 0.30)),
              float(req.get('pause', 0.3)),
              float(req.get('sim_speed', 1.0)),
          )
          self._send_json({'ok': ok, 'message': msg}, 200 if ok else 409)
        except Exception as exc:
          self._send_json({'ok': False, 'message': str(exc)}, 400)
        return
      self.send_error(HTTPStatus.NOT_FOUND)

  return Handler


def main() -> int:
  ap = argparse.ArgumentParser(description='UR5 CB3 + MuJoCo Simulation Web Control Panel')
  ap.add_argument('--ip', default=DEFAULT_UR5_IP, help=f'UR5 CB3 IP (default: {DEFAULT_UR5_IP})')
  ap.add_argument('--port', type=int, default=8798, help='Control panel port (default: 8798)')
  ap.add_argument('--twin-url', default='http://localhost:8797/', help='Embedded MuJoCo Digital Twin URL')
  ap.add_argument('--twin-api', default='http://127.0.0.1:8799', help='MuJoCo Digital Twin control API URL')
  ap.add_argument('--sim-only', action='store_true', help='Start in offline MuJoCo-only simulation mode (no UR5)')
  args = ap.parse_args()

  telemetry = Ur5Telemetry(args.ip, enabled=not args.sim_only)
  twin_api = TwinApiClient(args.twin_api)
  runner = ScriptRunner(args.ip, twin_api, sim_only_default=args.sim_only)
  server = ThreadingHTTPServer(
      ('127.0.0.1', args.port),
      make_handler(telemetry, twin_api, runner, args.twin_url, args.sim_only),
  )
  mode_str = 'SIM-ONLY' if args.sim_only else f'AUTO (UR5={args.ip} + MuJoCo Sim)'
  print(f'UR5 + ORCA Control Panel running at: http://localhost:{args.port}/  [{mode_str}]', flush=True)
  try:
    server.serve_forever()
  except KeyboardInterrupt:
    print('\nShutting down GUI...', flush=True)
    server.shutdown()
  return 0


if __name__ == '__main__':
  sys.exit(main())
