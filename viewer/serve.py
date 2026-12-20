#!/usr/bin/env python3
"""Local HTTP server for the Dashcam 4D Layers interactive web viewer."""
import argparse
import functools
import http.server
import socketserver
import urllib.parse
from pathlib import Path


class Handler(http.server.SimpleHTTPRequestHandler):
    def end_headers(self):
        self.send_header("Cross-Origin-Opener-Policy", "same-origin")
        self.send_header("Cross-Origin-Embedder-Policy", "require-corp")
        self.send_header("Cache-Control", "no-cache")
        super().end_headers()

    def translate_path(self, path):
        clean = urllib.parse.unquote(path.split("?", 1)[0])
        if clean.startswith("/data/"):
            rel = clean[len("/data/"):].lstrip("/")
            base = self.server.data_dir.resolve()
            cand = (base / rel).resolve()
            if not cand.is_relative_to(base):
                return str(base / "__forbidden__")
            return str(cand)
        return super().translate_path(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--viewer-dir", type=Path, default=Path(__file__).resolve().parent)
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--port", type=int, default=8090)
    args = ap.parse_args()

    handler = functools.partial(Handler, directory=str(args.viewer_dir))
    with socketserver.TCPServer(("127.0.0.1", args.port), handler) as httpd:
        httpd.data_dir = args.data_dir
        print(f"[viewer] Dashcam 4D Layers viewer running at http://127.0.0.1:{args.port}/")
        httpd.serve_forever()


if __name__ == "__main__":
    main()
