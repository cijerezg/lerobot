#!/usr/bin/env python3
"""Lightweight zero-GPU HTTP server for Phase Cylinder bundles.

Usage:
    uv run python lerobot/adhocs/phase_cylinder/serve.py
    uv run python lerobot/adhocs/phase_cylinder/serve.py --bundle outputs/analysis/phase_cylinder/latest --port 8775
"""

from __future__ import annotations

import argparse
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
HTML_PATH = HERE / "cylinder.html"
VENDOR_DIR = HERE.parent / "token_orbits" / "vendor"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bundle", default="outputs/analysis/phase_cylinder/latest", help="Extracted bundle directory.")
    ap.add_argument("--host", default="127.0.0.1", help="Bind host.")
    ap.add_argument("--port", type=int, default=8775, help="HTTP port.")
    args = ap.parse_args()

    bundle_dir = Path(args.bundle).resolve()
    if not (bundle_dir / "meta.json").exists():
        raise FileNotFoundError(
            f"No meta.json found in {bundle_dir}. Run extract.py first:\n"
            f"  uv run python lerobot/adhocs/phase_cylinder/extract.py --dry-run-cpu\n"
            f"or on GPU:\n"
            f"  uv run python lerobot/adhocs/phase_cylinder/extract.py"
        )

    class Handler(SimpleHTTPRequestHandler):
        def __init__(self, *h_args, **h_kwargs):
            super().__init__(*h_args, directory=str(bundle_dir), **h_kwargs)

        def do_GET(self):
            clean_path = self.path.split("?", 1)[0]
            if clean_path in ("/", "/index.html", "/cylinder.html"):
                data = HTML_PATH.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(data)
                return
            if clean_path.startswith("/vendor/"):
                vfile = VENDOR_DIR / clean_path[len("/vendor/") :]
                if vfile.is_file():
                    data = vfile.read_bytes()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/javascript; charset=utf-8")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                    return
            return super().do_GET()

        def log_message(self, fmt, *log_args):
            if self.path.startswith("/frames/"):
                return
            super().log_message(fmt, *log_args)

    with ThreadingHTTPServer((args.host, args.port), Handler) as httpd:
        print(f"[phase_cylinder] Serving bundle {bundle_dir} at http://{args.host}:{args.port}")
        httpd.serve_forever()


if __name__ == "__main__":
    main()
