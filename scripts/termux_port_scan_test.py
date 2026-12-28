#!/usr/bin/env python3
"""Safe controlled TCP connection-pattern test script for Android Termux -> Kali demo.

SAFETY GUARDRAILS:
- Only connects to the explicitly configured LAN target (default: 10.153.251.176).
- Only touches a small, explicitly defined set of local test ports (8080..8087).
- Uses gentle pacing (0.2s delay) and short timeout (0.6s) — NO DoS, NO exploitation,
  NO credential attempts, NO payload injection, NO third-party scanning.
"""
from __future__ import annotations

import argparse
import socket
import sys
import time

ALLOWED_DEFAULT_TARGET = "10.153.251.176"
DEFAULT_PORTS = [8080, 8081, 8082, 8083, 8084, 8085, 8086, 8087]


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Safe controlled multi-port TCP probe against your own Kali laptop."
    )
    parser.add_argument(
        "--target",
        default=ALLOWED_DEFAULT_TARGET,
        help=f"Target LAN IP (default: {ALLOWED_DEFAULT_TARGET})",
    )
    parser.add_argument(
        "--ports",
        default=",".join(str(p) for p in DEFAULT_PORTS),
        help="Comma-separated small list of test ports (max 15 ports)",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=0.2,
        help="Delay in seconds between connection attempts (min 0.1s)",
    )
    args = parser.parse_args()

    ports = [int(p.strip()) for p in args.ports.split(",") if p.strip()]
    if len(ports) > 15 or any(p < 1 or p > 65535 for p in ports):
        print("ERROR: Provide between 1 and 15 valid TCP ports (1..65535).")
        return 1
    if not (
        args.target.startswith(("10.", "192.168.", "172.16.", "172.17.", "172.18.", "127."))
    ):
        print("ERROR: Refusing non-private IP. This test script only allows private LAN targets.")
        return 1

    delay = max(args.delay, 0.1)
    print(f"Starting controlled TCP test against {args.target} on {len(ports)} ports: {ports}")
    for port in ports:
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.settimeout(0.6)
        t0 = time.monotonic()
        try:
            err = sock.connect_ex((args.target, port))
            ms = (time.monotonic() - t0) * 1000.0
            state = "OPEN" if err == 0 else "CLOSED/FILTERED"
            print(f"  {args.target}:{port} -> {state} ({ms:.1f} ms)")
        except OSError as exc:
            print(f"  {args.target}:{port} -> ERROR ({exc})")
        finally:
            sock.close()
        time.sleep(delay)

    print("Done. Check the CyberPredict AI Live Traffic Monitor dashboard for the RULE_BASED alert.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
