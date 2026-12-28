#!/usr/bin/env python3
"""Minimal harmless HTTP test target server on port 8080 for Android-to-Kali demo.

Responds ONLY with a small JSON health payload on GET requests (no directory
listing, no file access, no sensitive information exposed).
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

MAX_PAD_BYTES = 16384


class TestTargetHandler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        qs = parse_qs(urlparse(self.path).query)
        size_req = 0
        if "size" in qs:
            try:
                size_req = max(0, min(int(qs["size"][0]), MAX_PAD_BYTES))
            except ValueError:
                size_req = 0
        body_obj: dict[str, object] = {
            "service": "cyberpredict-test-target",
            "status": "ok",
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        if size_req > 0:
            body_obj["pad"] = "x" * size_req
        payload = json.dumps(body_obj).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, fmt: str, *args: object) -> None:
        print(f"[test-target] {self.client_address[0]} - {fmt % args}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Safe HTTP test target for CyberPredict demo.")
    parser.add_argument("--bind", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8080)
    args = parser.parse_args()

    srv = ThreadingHTTPServer((args.bind, args.port), TestTargetHandler)
    print(f"Safe HTTP test target listening on http://{args.bind}:{args.port} (Ctrl+C to stop)")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping test target.")
    finally:
        srv.server_close()


if __name__ == "__main__":
    main()
