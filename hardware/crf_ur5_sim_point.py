"""Offline RobotPathFollowerPoint with instantaneous mock joint motion."""

import argparse
import math
from pathlib import Path
import socketserver
import sys
import threading

if __name__ == '__main__':
  sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hardware.crf_orca_hand_point import pack_crf_json, recv_crf_json


def _joints(values, *, profile=False):
  if not isinstance(values, list) or len(values) != 6:
    raise ValueError('Expected six joint values')
  if any(type(x) not in (int, float) or not math.isfinite(x) for x in values):
    raise ValueError('Expected finite numbers')
  if profile:
    if min(values) <= 0:
      raise ValueError('Profile limits must be positive')
  elif any(abs(x) > math.tau for x in values):
    raise ValueError('Joint outside +/-2*pi rad')
  return list(map(float, values))


class Ur5Manager:
  def __init__(self):
    self._lock = threading.Lock()
    self._owner = None
    self._status = dict(jointPositions=[0.0]*6, isTrajectoryRunning=False,
                        lockedPriority=None, profileVelocity=[0.0]*6,
                        profileAcceleration=[0.0]*6, backend='mock')

  def _release(self):
    self._status['isTrajectoryRunning'] = False
    self._status['lockedPriority'] = None
    self._owner = None

  def disconnect(self, client):
    with self._lock:
      if client is self._owner:
        self._release()

  def handle(self, req, client=None):
    cmd = req.get('command') if isinstance(req, dict) else None
    with self._lock:
      try:
        message = self._execute(cmd, req, client)
      except (ValueError, OverflowError) as exc:
        return dict(command='error', replyCommand=cmd, message=str(exc))
      return dict(command='reply', replyCommand=cmd, message=message)

  def _execute(self, cmd, req, client):
    if cmd == 'getStatus':
      return self._status.copy()
    if not isinstance(req, dict) or type(req.get('priority')) is not int:
      raise ValueError('Expected integer priority')
    priority = req['priority']
    locked = self._status['lockedPriority']
    if cmd == 'lockControl':
      if locked is not None and priority > locked:
        raise ValueError(f'Locked by higher priority {locked}')
      self._owner = client
      self._status['lockedPriority'] = priority
    elif priority != locked or client is not self._owner:
      raise ValueError('Not lock owner')
    elif cmd == 'unlockControl':
      self._release()
    elif cmd == 'softStop':
      self._status['isTrajectoryRunning'] = False
    elif req.get('type') != 'joints':
      raise ValueError('Expected joints')
    elif cmd in ('setProfileVelocity', 'setProfileAcceleration'):
      key = 'profileVelocity' if cmd == 'setProfileVelocity' else 'profileAcceleration'
      self._status[key] = _joints(req.get('data'), profile=True)
    elif cmd == 'appendPath':
      data = req.get('data')
      if not isinstance(data, list) or not data:
        raise ValueError('Expected nonempty path')
      path = [_joints(q) for q in data]
      self._status['isTrajectoryRunning'] = True
      try:
        for q in path:
          self._status['jointPositions'] = q
      finally:
        self._status['isTrajectoryRunning'] = False
    else:
      raise ValueError(f'Unknown command {cmd}')
    return True


class _Ur5Handler(socketserver.BaseRequestHandler):
  def handle(self):
    manager = self.server.manager
    try:
      while True:
        req = recv_crf_json(self.request)
        self.request.sendall(pack_crf_json(manager.handle(req, self.request)))
    except (OSError, ValueError):
      pass
    finally:
      manager.disconnect(self.request)


class Ur5SimPointServer(socketserver.ThreadingTCPServer):
  allow_reuse_address = True
  daemon_threads = True

  def __init__(self, addr):
    self.manager = Ur5Manager()
    super().__init__(addr, _Ur5Handler)


def main(argv=None):
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('--backend', choices=['mock'], default='mock')
  parser.add_argument('--host', default='127.0.0.1')
  parser.add_argument('--port', type=int, default=9001)
  args = parser.parse_args(argv)
  with Ur5SimPointServer((args.host, args.port)) as server:
    print(f'UR5 mock listening on {server.server_address}', flush=True)
    try:
      server.serve_forever()
    except KeyboardInterrupt:
      pass


if __name__ == '__main__':
  main()
