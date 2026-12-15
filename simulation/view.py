"""Open the demo runner in MuJoCo Studio: python -m simulation.view [port]"""
import os
import sys

here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
port = sys.argv[1] if len(sys.argv) > 1 else '8797'
sys.path.insert(0, here)
import config  # this bench's settings, before the shared cell reads them
from mujoco.studio import viewer
from mujoco.studio.web import web_server

# Studio 4.0.1 has no option for the listen address: keep it on this machine.
bind = web_server.bind_public_socket
web_server.bind_public_socket = lambda _host, port=0: bind('127.0.0.1', port)
sys.argv[1:] = ['--plugins', os.path.join(here, 'simulation', 'studio_show.py'), '--gfx', 'web', '--port', port]
if __name__ == '__main__':
  viewer.main()
