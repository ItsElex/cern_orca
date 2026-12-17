"""Zero-dependency local HTTP server for the CERN ORCA Interactive Control Theory Classroom."""
from __future__ import annotations

import argparse
import functools
import http.server
import socketserver
from pathlib import Path

CLASSROOM_DIR = Path(__file__).resolve().parent


class QuietHandler(http.server.SimpleHTTPRequestHandler):
  def end_headers(self) -> None:
    self.send_header('Cache-Control', 'no-store')
    super().end_headers()


def main() -> None:
  ap = argparse.ArgumentParser(description='Serve the CERN ORCA Control Theory Classroom.')
  ap.add_argument('--host', default='127.0.0.1')
  ap.add_argument('--port', type=int, default=8765)
  args = ap.parse_args()

  handler = functools.partial(QuietHandler, directory=str(CLASSROOM_DIR))
  socketserver.TCPServer.allow_reuse_address = True
  with socketserver.TCPServer((args.host, args.port), handler) as httpd:
    print(f'CERN ORCA Classroom running at http://{args.host}:{args.port}/', flush=True)
    try:
      httpd.serve_forever()
    except KeyboardInterrupt:
      pass


if __name__ == '__main__':
  main()
