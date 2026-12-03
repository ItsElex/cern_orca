"""Open grasps.json in MuJoCo Studio: python view.py grasps.json [port]"""
import os
import sys

here = os.path.dirname(os.path.abspath(__file__))
os.environ['ORCA_GRASPS'] = os.path.abspath(sys.argv[1])
port = sys.argv[2] if len(sys.argv) > 2 else '8791'
sys.path.insert(0, here)
import json
with open(os.environ['ORCA_GRASPS'], encoding='utf8') as f:
  if not json.load(f)['grasps']:
    raise SystemExit('no grasps in this file')
from mujoco.studio import viewer
from mujoco.studio.web import web_server

# Studio 4.0.1 has no option for the listen address: keep it on this machine.
bind = web_server.bind_public_socket
web_server.bind_public_socket = lambda _host, port=0: bind('127.0.0.1', port)
sys.argv[1:] = ['--plugins', os.path.join(here, 'studio_plugins.py'), '--gfx', 'web', '--port', port]
if __name__ == '__main__':
  viewer.main()
