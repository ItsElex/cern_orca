#!/usr/bin/env python3
"""Lightweight Web Control GUI for UR5 CB3 + MuJoCo Digital Twin.

Features:
  - Live 125 Hz UR5 CB3 joint angles (deg + rad), velocities, and robot/safety mode (port 30003)
  - Always-active RED STOP button (`stopj(2.0)` to port 30002 + kills active script; hotkey: Esc)
  - Safety-first ARM MOTION toggle (starts DISARMED; dry-run & pose capture work while disarmed)
  - One-click buttons for Home, Tasks 1..5, Run All, and Dry-Run with live vel/acc/pause sliders
  - Live streaming terminal output from running scripts
  - Embedded MuJoCo Digital Twin viewport (http://localhost:8797/) right alongside the controls

Usage:
  python3 ur5_gui.py [--ip 172.31.1.148] [--port 8798] [--twin-url http://localhost:8797/]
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

# Easy-to-edit script presets shown as buttons in the GUI
PRESETS: list[dict[str, Any]] = [
    {'id': 'home',      'label': 'Move to Home',     'desc': 'Slow move to Home pose only',         'motion': True,  'args': ['--home-only', '--run', '--yes']},
    {'id': 'task1',     'label': '1. Cable Cut',     'desc': '11 UR5 waypoints',                    'motion': True,  'args': ['--task', '1', '--run', '--yes']},
    {'id': 'task2',     'label': '2. Screwdriver',   'desc': '12 UR5 waypoints',                    'motion': True,  'args': ['--task', '2', '--run', '--yes']},
    {'id': 'task3',     'label': '3. Bottle Cap',    'desc': '10 UR5 waypoints (~130° W3 jump)',    'motion': True,  'args': ['--task', '3', '--run', '--yes']},
    {'id': 'task4',     'label': '4. DeWalt Drill',  'desc': '11 UR5 waypoints',                    'motion': True,  'args': ['--task', '4', '--run', '--yes']},
    {'id': 'task5',     'label': '5. Thumbs Up',     'desc': '3 UR5 waypoints (~129° W3 jump)',     'motion': True,  'args': ['--task', '5', '--run', '--yes']},
    {'id': 'all',       'label': 'Run All 5 Tasks',  'desc': 'All 47 waypoints in sequence',        'motion': True,  'args': ['--task', 'all', '--run', '--yes']},
    {'id': 'dry_all',   'label': 'Dry-Run Check',    'desc': 'Zero motion — print all deltas',      'motion': False, 'args': ['--task', 'all', '--dry-run']},
]


class Ur5Telemetry:
  """Persistent read-only 125 Hz UR5 RT port 30003 reader."""

  def __init__(self, ip: str) -> None:
    self.ip = ip
    self._lock = threading.Lock()
    self._stop = threading.Event()
    self.state: dict[str, Any] = {
        'ip': ip,
        'connected': False,
        'q_rad': [0.0] * 6,
        'q_deg': [0.0] * 6,
        'qd_deg_s': [0.0] * 6,
        'max_qd_deg_s': 0.0,
        'robot_mode': 'OFFLINE',
        'safety_mode': 'UNKNOWN',
        'hz': 0.0,
        'error': 'connecting...',
    }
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
        sock = socket.create_connection((self.ip, PORT_REALTIME), timeout=2.0)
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
        time.sleep(1.0)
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
    with socket.create_connection((ip, PORT_SECONDARY), timeout=2.0) as s:
      s.sendall(f'stopj({decel:.2f})\n'.encode('ascii'))
    return True, f'Sent stopj({decel:.2f}) to {ip}:{PORT_SECONDARY}'
  except Exception as exc:
    return False, f'stopj failed: {exc}'


class ScriptRunner:
  """Manages at most one active script subprocess with streaming logs."""

  def __init__(self, ip: str) -> None:
    self.ip = ip
    self._lock = threading.Lock()
    self._proc: subprocess.Popen[str] | None = None
    self._active_id: str | None = None
    self._active_label: str = ''
    self._last_exit: int | None = None
    self._logs: deque[dict[str, Any]] = deque(maxlen=400)
    self._seq = 0
    self.log('GUI ready (DISARMED). Toggle ARM MOTION before running motion scripts.')

  def log(self, text: str) -> None:
    with self._lock:
      self._seq += 1
      ts = time.strftime('%H:%M:%S')
      self._logs.append({'seq': self._seq, 'ts': ts, 'line': text})

  def start_preset(self, preset_id: str, vel: float, acc: float, pause: float) -> tuple[bool, str]:
    preset = next((p for p in PRESETS if p['id'] == preset_id), None)
    if preset is None:
      return False, f'Unknown preset: {preset_id}'

    vel = max(0.03, min(float(vel), 0.80))
    acc = max(0.05, min(float(acc), 1.50))
    pause = max(0.0, min(float(pause), 5.0))

    cmd = [
        sys.executable, '-u', str(HERE / 'hardware' / 'ur5_slow_move.py'),
        '--ip', self.ip,
        '--vel', f'{vel:.3f}',
        '--acc', f'{acc:.3f}',
        '--pause', f'{pause:.2f}',
        *preset['args'],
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

    self.log(f'>>> START [{preset["label"]}]: {" ".join(cmd[2:])}')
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

  def emergency_stop(self) -> dict[str, Any]:
    ok, msg = send_stopj(self.ip, decel=2.0)
    self.log(f'!!! EMERGENCY STOP: {msg}')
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
      self.log('!!! Terminated active script process.')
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
<title>UR5 CB3 + ORCA Control Panel</title>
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
    width: 440px; min-width: 390px; height: 100vh; overflow-y: auto;
    background: var(--panel); border-right: 1px solid var(--border);
    padding: 14px; display: flex; flex-direction: column; gap: 12px;
  }
  .twin-pane { flex: 1; height: 100vh; display: flex; flex-direction: column; background: #090c10; }
  .twin-bar {
    height: 36px; background: var(--panel); border-bottom: 1px solid var(--border);
    display: flex; align-items: center; justify-content: space-between; padding: 0 12px;
    font-size: 12px; color: var(--muted);
  }
  .twin-bar a { color: var(--cyan); text-decoration: none; }
  .twin-frame { flex: 1; border: none; width: 100%; height: 100%; }

  .header { display: flex; align-items: center; justify-content: space-between; }
  .title { font-size: 16px; font-weight: 700; letter-spacing: 0.2px; }
  .badge {
    font-size: 11px; font-weight: 700; padding: 4px 9px; border-radius: 999px;
    background: #2b3242; color: var(--amber);
  }
  .badge.live { background: rgba(56,217,124,0.16); color: var(--green); border: 1px solid rgba(56,217,124,0.4); }
  .badge.fault { background: rgba(239,68,68,0.18); color: #fca5a5; border: 1px solid rgba(239,68,68,0.5); }

  .estop-btn {
    position: sticky; top: 0; z-index: 20;
    width: 100%; padding: 14px; border: 1.5px solid #f87171; border-radius: 8px; cursor: pointer;
    background: #dc2626;
    color: #fff; font-size: 14px; font-weight: 800; letter-spacing: 0.7px;
    box-shadow: 0 2px 0 #7f1d1d; transition: background 0.1s, transform 0.06s;
  }
  .estop-btn:hover { background: #ef4444; }
  .estop-btn:active { transform: translateY(1px); box-shadow: none; }
  .estop-btn:focus-visible, .run-btn:focus-visible, .small-btn:focus-visible {
    outline: 2px solid var(--cyan); outline-offset: 2px;
  }

  .card {
    background: var(--card); border: 1px solid var(--border);
    border-radius: 8px; padding: 11px 12px;
  }
  .card-title {
    font-size: 11px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.7px;
    color: var(--muted); margin-bottom: 8px; display: flex; justify-content: space-between; align-items: center;
  }
  .joints-grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 7px; }
  .jbox {
    background: #131823; border: 1px solid #263042; border-radius: 6px; padding: 7px 8px;
  }
  .jname { font-size: 10px; color: var(--muted); font-weight: 600; }
  .jdeg {
    font-family: ui-monospace, "JetBrains Mono", monospace; font-variant-numeric: tabular-nums;
    font-size: 16px; font-weight: 700; color: #f8fafc; margin-top: 2px;
  }
  .jrad { font-family: ui-monospace, monospace; font-variant-numeric: tabular-nums; font-size: 10px; color: var(--muted); }
  .jvel { font-family: ui-monospace, monospace; font-variant-numeric: tabular-nums; font-size: 10px; color: var(--cyan); }

  .arm-row {
    display: flex; align-items: center; justify-content: space-between; gap: 10px;
    padding: 9px 11px; border-radius: 8px; border: 1.5px solid var(--border); background: #131823;
    transition: border-color 0.15s, background 0.15s;
  }
  .arm-row.armed { border-color: var(--amber); background: rgba(245,176,65,0.14); }
  .switch { position: relative; width: 46px; height: 24px; cursor: pointer; flex-shrink: 0; }
  .switch input { position: absolute; opacity: 0; width: 100%; height: 100%; margin: 0; cursor: pointer; }
  .switch input:focus-visible + .slider { outline: 2px solid var(--cyan); outline-offset: 2px; }
  .slider {
    position: absolute; inset: 0; background: #334155; border-radius: 999px; transition: 0.18s;
  }
  .slider:before {
    content: ""; position: absolute; width: 18px; height: 18px; left: 3px; top: 3px;
    background: #fff; border-radius: 50%; transition: 0.18s;
  }
  input:checked + .slider { background: var(--amber); }
  input:checked + .slider:before { transform: translateX(22px); }

  .ctrl-row { display: flex; align-items: center; gap: 8px; margin-top: 7px; font-size: 12px; }
  .ctrl-row label { width: 96px; color: var(--muted); }
  .ctrl-row input[type=range] { flex: 1; accent-color: var(--blue); }
  .ctrl-val { width: 96px; text-align: right; font-family: ui-monospace, monospace; font-variant-numeric: tabular-nums; font-size: 12px; }

  .btn-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 7px; }
  .run-btn {
    padding: 9px 10px; border-radius: 8px; border: 1px solid #324159;
    background: #232d40; color: var(--text); text-align: left; cursor: pointer;
    transition: background 0.12s, border-color 0.12s;
  }
  .run-btn:hover:not(:disabled) { background: #2c3a54; border-color: var(--blue); }
  .run-btn:disabled { opacity: 0.42; cursor: not-allowed; }
  .run-btn.active { border-color: var(--green); background: rgba(56,217,124,0.16); }
  .run-btn.primary { border-color: rgba(59,130,246,0.6); background: rgba(59,130,246,0.18); }
  .run-btn .blabel { font-size: 13px; font-weight: 700; display: block; }
  .run-btn .bdesc { font-size: 10px; color: var(--muted); display: block; margin-top: 2px; }

  .small-btn {
    padding: 4px 8px; font-size: 11px; border-radius: 6px; border: 1px solid var(--border);
    background: #131823; color: var(--cyan); cursor: pointer;
  }
  .small-btn:hover { border-color: var(--cyan); }

  .logbox {
    background: #0b0e14; border: 1px solid #242d3d; border-radius: 8px;
    padding: 8px; height: 185px; overflow-y: auto;
    font-family: ui-monospace, "JetBrains Mono", monospace; font-size: 11px; line-height: 1.42;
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
      <div class="title">UR5 CB3 Control Panel</div>
      <div id="conn-badge" class="badge">CONNECTING...</div>
    </div>

    <button class="estop-btn" onclick="triggerStop()">
      STOP UR5 &amp; KILL SCRIPT (stopj) &nbsp;[Esc]
    </button>

    <div class="card">
      <div class="card-title">
        <span id="ur5-meta">Live Joint Angles</span>
        <button class="small-btn" onclick="copyPose()">Copy q_arm JSON</button>
      </div>
      <div class="joints-grid" id="joints-grid"></div>
    </div>

    <div class="card">
      <div class="card-title">
        <span>Motion Controls &amp; Speed</span>
        <span id="run-state" style="color:var(--muted)">Idle</span>
      </div>
      <div class="arm-row" id="arm-row">
        <div>
          <div style="font-size:13px;font-weight:700;" id="arm-label">MOTION DISARMED (Safe)</div>
          <div style="font-size:11px;color:var(--muted);">Flip switch with E-Stop in hand to enable moves</div>
        </div>
        <label class="switch">
          <input type="checkbox" id="arm-toggle" onchange="updateArmUI()">
          <span class="slider"></span>
        </label>
      </div>

      <div class="ctrl-row">
        <label>Speed (vel)</label>
        <input type="range" id="vel" min="0.05" max="0.80" step="0.05" value="0.15" oninput="updateSliders()">
        <span class="ctrl-val" id="vel-val">0.15 (8.6°/s)</span>
      </div>
      <div class="ctrl-row">
        <label>Accel (acc)</label>
        <input type="range" id="acc" min="0.10" max="1.50" step="0.05" value="0.30" oninput="updateSliders()">
        <span class="ctrl-val" id="acc-val">0.30 rad/s²</span>
      </div>
      <div class="ctrl-row">
        <label>WP Pause</label>
        <input type="range" id="pause" min="0.0" max="1.5" step="0.1" value="0.3" oninput="updateSliders()">
        <span class="ctrl-val" id="pause-val">0.3 s</span>
      </div>

      <div class="btn-grid" id="btn-grid" style="margin-top:11px;"></div>
    </div>

    <div class="card" style="flex:1;display:flex;flex-direction:column;">
      <div class="card-title">
        <span>Script Output</span>
        <button class="small-btn" onclick="document.getElementById('logbox').innerHTML=''">Clear</button>
      </div>
      <div class="logbox" id="logbox"></div>
    </div>
  </div>

  <div class="twin-pane" id="twin-pane">
    <div class="twin-bar">
      <span>Live 3D MuJoCo Digital Twin (<a href="__TWIN_URL__" target="_blank">open full screen ↗</a>)</span>
      <button class="small-btn" onclick="reloadTwin()">Reload 3D View</button>
    </div>
    <iframe id="twin-frame" class="twin-frame" src="__TWIN_URL__"></iframe>
  </div>

<script>
const JOINT_NAMES = ['J1 Base', 'J2 Shoulder', 'J3 Elbow', 'J4 Wrist1', 'J5 Wrist2', 'J6 Wrist3'];
const PRESETS = __PRESETS_JSON__;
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
    <button class="run-btn ${p.id === 'all' ? 'primary' : ''}" id="btn-${p.id}"
            data-motion="${p.motion ? '1' : '0'}" onclick="runPreset('${p.id}')">
      <span class="blabel">${p.label}</span>
      <span class="bdesc">${p.desc}</span>
    </button>`).join('');
  updateSliders();
  updateArmUI();
}

function updateSliders() {
  const v = parseFloat(document.getElementById('vel').value);
  const a = parseFloat(document.getElementById('acc').value);
  const p = parseFloat(document.getElementById('pause').value);
  document.getElementById('vel-val').textContent = `${v.toFixed(2)} (${(v*180/Math.PI).toFixed(1)}°/s)`;
  document.getElementById('acc-val').textContent = `${a.toFixed(2)} rad/s²`;
  document.getElementById('pause-val').textContent = `${p.toFixed(1)} s`;
}

function updateArmUI() {
  const armed = document.getElementById('arm-toggle').checked;
  const row = document.getElementById('arm-row');
  const lbl = document.getElementById('arm-label');
  row.classList.toggle('armed', armed);
  lbl.textContent = armed ? 'MOTION ARMED (Live UR5!)' : 'MOTION DISARMED (Safe)';
  lbl.style.color = armed ? 'var(--amber)' : 'var(--text)';
  for (const p of PRESETS) {
    const btn = document.getElementById('btn-' + p.id);
    if (!btn) continue;
    btn.classList.toggle('active', scriptRunning && activeId === p.id);
    btn.disabled = scriptRunning || (p.motion && !armed);
  }
}

async function runPreset(id) {
  const vel = parseFloat(document.getElementById('vel').value);
  const acc = parseFloat(document.getElementById('acc').value);
  const pause = parseFloat(document.getElementById('pause').value);
  const res = await fetch('/api/run', {
    method: 'POST', headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({id, vel, acc, pause}),
  });
  const data = await res.json();
  if (!data.ok) alert(data.message);
  poll();
}

async function triggerStop() {
  await fetch('/api/stop', {method: 'POST'});
  document.getElementById('arm-toggle').checked = false;
  updateArmUI();
  poll();
}

function copyPose() {
  if (!lastState || !lastState.ur5.connected) return;
  const txt = JSON.stringify({q_arm: lastState.ur5.q_rad, q_arm_deg: lastState.ur5.q_deg});
  navigator.clipboard.writeText(txt).catch(() => {});
  appendLog('Copied current pose: ' + txt);
}

function reloadTwin() {
  const f = document.getElementById('twin-frame');
  f.src = f.src;
}

function appendLog(line, ts='') {
  const box = document.getElementById('logbox');
  const div = document.createElement('div');
  const cls = line.includes('!!!') || line.includes('ABORTED') || line.includes('ERROR') ? 'log-err'
            : line.includes('REACHED') || line.includes('cleanly') ? 'log-ok' : '';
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
    const badge = document.getElementById('conn-badge');
    if (u.connected) {
      const ok = u.robot_mode === 'RUNNING' && (u.safety_mode === 'NORMAL' || u.safety_mode === 'REDUCED');
      badge.className = 'badge ' + (ok ? 'live' : 'fault');
      badge.textContent = `${u.robot_mode} · ${u.safety_mode} (${u.hz.toFixed(0)} Hz)`;
    } else {
      badge.className = 'badge';
      badge.textContent = 'UR5 OFFLINE';
    }
    document.getElementById('ur5-meta').textContent = `Live UR5 (${u.ip}) · Peak ${u.max_qd_deg_s.toFixed(1)}°/s`;
    for (let i = 0; i < 6; i++) {
      document.getElementById('jdeg-' + i).textContent = u.q_deg[i].toFixed(1) + '°';
      document.getElementById('jrad-' + i).textContent = u.q_rad[i].toFixed(4) + ' rad';
      document.getElementById('jvel-' + i).textContent = u.qd_deg_s[i].toFixed(1) + '°/s';
    }

    const r = data.runner;
    scriptRunning = r.running;
    activeId = r.active_id;
    const rs = document.getElementById('run-state');
    rs.textContent = r.running ? `RUNNING: ${r.active_label}` : 'Idle';
    rs.style.color = r.running ? 'var(--green)' : 'var(--muted)';
    for (const entry of r.logs) {
      appendLog(entry.line, entry.ts);
      lastSeq = Math.max(lastSeq, entry.seq);
    }
    updateArmUI();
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


def make_handler(telemetry: Ur5Telemetry, runner: ScriptRunner, twin_url: str):
  rendered_html = (
      HTML_PAGE
      .replace('__TWIN_URL__', twin_url)
      .replace('__PRESETS_JSON__', json.dumps(PRESETS))
      .encode('utf-8')
  )

  class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt: str, *args: Any) -> None:
      return  # Keep terminal clean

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
        self._send_json({'ur5': telemetry.snapshot(), 'runner': runner.status(since)})
        return
      self.send_error(HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:
      length = int(self.headers.get('Content-Length', '0'))
      raw = self.rfile.read(length) if length > 0 else b'{}'
      if self.path == '/api/stop':
        self._send_json(runner.emergency_stop())
        return
      if self.path == '/api/run':
        try:
          req = json.loads(raw.decode('utf-8'))
          ok, msg = runner.start_preset(
              str(req.get('id', '')),
              float(req.get('vel', 0.15)),
              float(req.get('acc', 0.30)),
              float(req.get('pause', 0.3)),
          )
          self._send_json({'ok': ok, 'message': msg}, 200 if ok else 409)
        except Exception as exc:
          self._send_json({'ok': False, 'message': str(exc)}, 400)
        return
      self.send_error(HTTPStatus.NOT_FOUND)

  return Handler


def main() -> int:
  ap = argparse.ArgumentParser(description='UR5 CB3 Web Control Panel + Digital Twin')
  ap.add_argument('--ip', default=DEFAULT_UR5_IP, help=f'UR5 CB3 IP (default: {DEFAULT_UR5_IP})')
  ap.add_argument('--port', type=int, default=8798, help='Control panel port (default: 8798)')
  ap.add_argument('--twin-url', default='http://localhost:8797/', help='Embedded MuJoCo Digital Twin URL')
  args = ap.parse_args()

  telemetry = Ur5Telemetry(args.ip)
  runner = ScriptRunner(args.ip)
  server = ThreadingHTTPServer(('127.0.0.1', args.port), make_handler(telemetry, runner, args.twin_url))
  print(f'UR5 Control Panel running at: http://localhost:{args.port}/  (UR5={args.ip}, Twin={args.twin_url})', flush=True)
  try:
    server.serve_forever()
  except KeyboardInterrupt:
    print('\nShutting down GUI...', flush=True)
    server.shutdown()
  return 0


if __name__ == '__main__':
  sys.exit(main())
