#!/usr/bin/env python3
"""Native Linux Desktop App for ORCA Control Lab (GTK 3 + WebKit2 4.1).

Starts an internal localhost server for the classroom directory, opens a native
standalone desktop window with persistent localStorage (theme, mastery progress,
recall drill ratings, Sim-vs-Real scorecard), and shuts down cleanly on close.
"""
from __future__ import annotations

import argparse
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import signal
import sys
import threading

import gi

gi.require_version('Gtk', '3.0')
gi.require_version('Gdk', '3.0')
gi.require_version('WebKit2', '4.1')
from gi.repository import Gdk, Gtk, WebKit2  # noqa: E402

HERE = Path(__file__).resolve().parent
DATA_DIR = Path.home() / '.local' / 'share' / 'orca-control-lab'
ICON_PATH = HERE / 'icon.svg'


class _QuietHandler(SimpleHTTPRequestHandler):
  def log_message(self, fmt: str, *args) -> None:
    return


def _start_server(port: int) -> tuple[ThreadingHTTPServer, int]:
  handler = partial(_QuietHandler, directory=str(HERE))
  # Try preferred port first so localStorage origin stays identical across launches!
  try:
    srv = ThreadingHTTPServer(('127.0.0.1', port), handler)
  except OSError:
    srv = ThreadingHTTPServer(('127.0.0.1', 0), handler)
  actual_port = srv.server_address[1]
  t = threading.Thread(target=srv.serve_forever, daemon=True)
  t.start()
  return srv, actual_port


def main() -> int:
  ap = argparse.ArgumentParser(description='ORCA Control Lab Desktop App')
  ap.add_argument('--port', type=int, default=8788, help='Preferred localhost port (default: 8788)')
  ap.add_argument('--check', action='store_true', help='Verify GTK/WebKit2 and server startup then exit')
  args = ap.parse_args()

  srv, port = _start_server(args.port)
  if args.check:
    srv.shutdown()
    print(f'ORCA Control Lab desktop app OK (port={port}, data_dir={DATA_DIR})')
    return 0

  DATA_DIR.mkdir(parents=True, exist_ok=True)
  data_mgr = WebKit2.WebsiteDataManager(
      base_data_directory=str(DATA_DIR / 'data'),
      base_cache_directory=str(DATA_DIR / 'cache'),
  )
  web_ctx = WebKit2.WebContext.new_with_website_data_manager(data_mgr)
  webview = WebKit2.WebView.new_with_context(web_ctx)

  settings = webview.get_settings()
  settings.set_enable_javascript(True)
  settings.set_enable_html5_local_storage(True)
  settings.set_enable_smooth_scrolling(True)

  win = Gtk.Window(title='ORCA Control Lab — CERN Feasibility Study')
  win.set_default_size(1420, 900)
  win.set_position(Gtk.WindowPosition.CENTER)
  if ICON_PATH.exists():
    win.set_icon_from_file(str(ICON_PATH))

  def _on_key(_w, ev) -> bool:
    if (ev.state & Gdk.ModifierType.CONTROL_MASK) and ev.keyval in (Gdk.KEY_q, Gdk.KEY_w):
      win.close()
      return True
    return False

  def _on_destroy(*_a) -> None:
    srv.shutdown()
    Gtk.main_quit()

  win.connect('key-press-event', _on_key)
  win.connect('destroy', _on_destroy)
  win.add(webview)
  webview.load_uri(f'http://127.0.0.1:{port}/index.html')
  win.show_all()

  signal.signal(signal.SIGINT, lambda *_: Gtk.main_quit())
  Gtk.main()
  return 0


if __name__ == '__main__':
  raise SystemExit(main())
