#!/usr/bin/env python3
"""Controlled 6-scenario traffic generator for Android Termux -> Kali lab testing.

SAFETY GUARDRAILS (enforced in code):
- Strictly permits ONLY private RFC1918/loopback IPs matching the explicit lab allowlist:
  127.0.0.1, 10.1.140.21 (Kali campus Wi-Fi), 10.153.251.176 (hotspot), 192.168.42.1 (AP).
- Refuses any public, third-party, multicast, or unspecified IP.
- Every mode is strictly bounded in request count, ports, payload size, and rate.
- Pure Python standard library — runs directly in Android Termux with zero pip installs.

Supported controlled scenarios:
  normal    - Normal HTTP GET requests to :8080
  connect   - Small set of clean TCP connection attempts to :8080
  portscan  - Limited TCP connect scan across small predefined test ports (max 15)
  burst     - Repeated TCP connection attempts to :8080 (max 30, <= 5 conn/s)
  volume    - Controlled staged HTTP response size variations (max 16 KB/req)
  synthetic - Bounded mixed-port/timing synthetic test pattern for anomaly evaluation
"""
from __future__ import annotations

import argparse
import http.client
import ipaddress
import signal
import socket
import sys
import time

ALLOWED_TARGETS = {"127.0.0.1", "10.1.140.21", "10.153.251.176", "192.168.42.1"}
DEFAULT_TARGET = "10.1.140.21"
DEFAULT_HTTP_PORT = 8080
DEFAULT_SCAN_PORTS = [8080, 8081, 8082, 8083, 8084, 8085, 8086, 8087]

MAX_NORMAL_REQUESTS = 10
MAX_CONNECT_ATTEMPTS = 8
MAX_SCAN_PORTS = 15
MAX_BURST_CONNECTIONS = 30
MAX_BURST_RATE_CPS = 5.0
MAX_VOLUME_SIZE_BYTES = 16384

_STOP_REQUESTED = False


def _handle_stop(signum: int, _frame: object) -> None:
    global _STOP_REQUESTED
    _STOP_REQUESTED = True
    print(f"\n[STOP] Signal {signum} received — stopping traffic generator cleanly.")


def validate_target(target: str) -> str:
    ip_str = target.strip()
    try:
        addr = ipaddress.ip_address(ip_str)
    except ValueError as exc:
        raise ValueError(f"Invalid IP address: {target!r}") from exc
    if not (addr.is_private or addr.is_loopback) or addr.is_multicast or addr.is_unspecified:
        raise ValueError(f"Refusing non-private/public IP {ip_str!r}. Lab testing only.")
    if str(addr) not in ALLOWED_TARGETS:
        raise ValueError(
            f"Refusing target {ip_str!r}. Safety policy permits ONLY {sorted(ALLOWED_TARGETS)}."
        )
    return str(addr)


def run_normal_mode(target: str, port: int = DEFAULT_HTTP_PORT, count: int = 6, interval_s: float = 2.0) -> dict:
    """Normal HTTP GET requests to the Kali test server."""
    validate_target(target)
    bounded_count = max(1, min(int(count), MAX_NORMAL_REQUESTS))
    safe_interval = max(float(interval_s), 1.0)
    ok = 0
    failed = 0
    print(f"[NORMAL HTTP] {bounded_count} GET requests -> http://{target}:{port}/ (every {safe_interval:.1f}s)")
    for i in range(1, bounded_count + 1):
        if _STOP_REQUESTED:
            break
        conn = http.client.HTTPConnection(target, port, timeout=1.5)
        t0 = time.monotonic()
        try:
            conn.request("GET", "/?mode=normal")
            resp = conn.getresponse()
            body = resp.read(512)
            ms = (time.monotonic() - t0) * 1000.0
            print(f"  [{i}/{bounded_count}] HTTP {resp.status} ({len(body)} B, {ms:.1f} ms)")
            ok += 1
        except OSError as exc:
            print(f"  [{i}/{bounded_count}] UNREACHABLE ({exc})")
            failed += 1
        finally:
            conn.close()
        if i < bounded_count and not _STOP_REQUESTED:
            time.sleep(safe_interval)
    return {"mode": "normal", "target": target, "port": port, "sent": ok + failed, "ok": ok, "failed": failed}


def run_connect_mode(target: str, port: int = DEFAULT_HTTP_PORT, count: int = 3, delay_s: float = 1.0) -> dict:
    """Small bounded TCP connection attempts to verify basic handshake capture."""
    validate_target(target)
    bounded_count = max(1, min(int(count), MAX_CONNECT_ATTEMPTS))
    safe_delay = max(float(delay_s), 0.3)
    connected = 0
    closed = 0
    print(f"[TCP CONNECT] {bounded_count} TCP handshake attempts -> {target}:{port}")
    for i in range(1, bounded_count + 1):
        if _STOP_REQUESTED:
            break
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.settimeout(0.8)
        try:
            err = sock.connect_ex((target, port))
            if err == 0:
                connected += 1
                print(f"  [{i}/{bounded_count}] {target}:{port} -> CONNECTED")
            else:
                closed += 1
                print(f"  [{i}/{bounded_count}] {target}:{port} -> CLOSED/RST")
        except OSError as exc:
            closed += 1
            print(f"  [{i}/{bounded_count}] {target}:{port} -> ERROR ({exc})")
        finally:
            sock.close()
        if i < bounded_count and not _STOP_REQUESTED:
            time.sleep(safe_delay)
    return {"mode": "connect", "target": target, "port": port, "sent": connected + closed, "connected": connected, "closed": closed}


def run_portscan_mode(target: str, ports: list[int] | None = None, delay_s: float = 0.25) -> dict:
    """Limited TCP connect scan over a small predefined set of test ports."""
    validate_target(target)
    chosen = list(ports or DEFAULT_SCAN_PORTS)
    if not (1 <= len(chosen) <= MAX_SCAN_PORTS):
        raise ValueError(f"Port count must be between 1 and {MAX_SCAN_PORTS}.")
    if any(p < 1 or p > 65535 for p in chosen):
        raise ValueError("All ports must be in 1..65535.")
    safe_delay = max(float(delay_s), 0.1)

    open_ports: list[int] = []
    closed_ports: list[int] = []
    print(f"[TCP PORT SCAN] Probing {len(chosen)} ports on {target}: {chosen}")
    for port in chosen:
        if _STOP_REQUESTED:
            break
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.settimeout(0.6)
        t0 = time.monotonic()
        try:
            err = sock.connect_ex((target, port))
            ms = (time.monotonic() - t0) * 1000.0
            if err == 0:
                open_ports.append(port)
                print(f"  {target}:{port} -> OPEN ({ms:.1f} ms)")
            else:
                closed_ports.append(port)
                print(f"  {target}:{port} -> CLOSED/FILTERED ({ms:.1f} ms)")
        except OSError as exc:
            closed_ports.append(port)
            print(f"  {target}:{port} -> ERROR ({exc})")
        finally:
            sock.close()
        if not _STOP_REQUESTED:
            time.sleep(safe_delay)
    return {
        "mode": "portscan",
        "target": target,
        "ports_probed": len(open_ports) + len(closed_ports),
        "open_ports": open_ports,
        "closed_ports": closed_ports,
    }


def run_burst_mode(
    target: str,
    port: int = DEFAULT_HTTP_PORT,
    count: int = 14,
    rate_cps: float = 4.0,
) -> dict:
    """Bounded, rate-limited repeated TCP connection attempts."""
    validate_target(target)
    bounded_count = max(1, min(int(count), MAX_BURST_CONNECTIONS))
    safe_rate = max(0.5, min(float(rate_cps), MAX_BURST_RATE_CPS))
    delay = 1.0 / safe_rate

    ok = 0
    closed = 0
    print(
        f"[REPEATED BURST] {bounded_count} bounded TCP connections to {target}:{port} "
        f"(max {safe_rate:.1f} conn/s, auto-stop enabled)"
    )
    for i in range(1, bounded_count + 1):
        if _STOP_REQUESTED:
            break
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.settimeout(0.5)
        try:
            err = sock.connect_ex((target, port))
            if err == 0:
                ok += 1
                state = "CONNECTED"
            else:
                closed += 1
                state = "CLOSED/RST"
            print(f"  [{i}/{bounded_count}] {target}:{port} -> {state}")
        except OSError as exc:
            closed += 1
            print(f"  [{i}/{bounded_count}] {target}:{port} -> ERROR ({exc})")
        finally:
            sock.close()
        if i < bounded_count and not _STOP_REQUESTED:
            time.sleep(delay)
    print("[REPEATED BURST] Auto-stopped after bounded count.")
    return {"mode": "burst", "target": target, "port": port, "sent": ok + closed, "connected": ok, "closed": closed}


def run_volume_mode(target: str, port: int = DEFAULT_HTTP_PORT) -> dict:
    """Controlled HTTP traffic volume variations (gentle step-up / step-down, <= 16 KB/req)."""
    validate_target(target)
    # (label, payload_size_bytes, requests, delay_s)
    stages = [
        ("low", 256, 2, 1.0),
        ("medium", 4096, 3, 0.7),
        ("high_safe", MAX_VOLUME_SIZE_BYTES, 4, 0.5),
        ("cooldown", 256, 2, 1.0),
    ]
    total_bytes = 0
    total_ok = 0
    total_failed = 0
    print(f"[VOLUME VARIATION] Safe staged HTTP responses from http://{target}:{port}/ (max {MAX_VOLUME_SIZE_BYTES} B/req)")
    for stage_name, size_b, reqs, delay_s in stages:
        if _STOP_REQUESTED:
            break
        print(f"  Stage={stage_name}: {reqs} reqs x {size_b} B")
        for _ in range(reqs):
            if _STOP_REQUESTED:
                break
            conn = http.client.HTTPConnection(target, port, timeout=1.5)
            try:
                conn.request("GET", f"/?mode=volume&size={size_b}")
                resp = conn.getresponse()
                body = resp.read(MAX_VOLUME_SIZE_BYTES + 1024)
                total_bytes += len(body)
                total_ok += 1
            except OSError as exc:
                print(f"    UNREACHABLE ({exc})")
                total_failed += 1
            finally:
                conn.close()
            if not _STOP_REQUESTED:
                time.sleep(delay_s)
    return {
        "mode": "volume",
        "target": target,
        "port": port,
        "ok": total_ok,
        "failed": total_failed,
        "bytes_received": total_bytes,
    }


def run_synthetic_mode(target: str, port: int = DEFAULT_HTTP_PORT) -> dict:
    """Bounded synthetic mixed pattern (HTTP + multi-port TCP probe) for anomaly evaluation.

    Clearly labelled SYNTHETIC — intended solely for controlled lab verification.
    """
    validate_target(target)
    print(f"[SYNTHETIC ANOMALY EVAL] Mixed harmless test traffic -> {target} (HTTP + 6-port probe)")
    http_res = run_normal_mode(target, port=port, count=3, interval_s=1.0)
    scan_res = run_portscan_mode(target, ports=[8080, 8081, 8082, 8083, 8084, 8085], delay_s=0.2)
    return {
        "mode": "synthetic",
        "synthetic_label": True,
        "target": target,
        "http": http_res,
        "scan": scan_res,
    }


def _interactive_menu(target: str) -> int:
    while not _STOP_REQUESTED:
        print("\n=== CyberPredict AI — Controlled Lab Traffic Generator (Termux) ===")
        print(f"Authorized target: {target}")
        print("  1) Normal HTTP requests (6 reqs to :8080)")
        print("  2) TCP connection attempts (3 handshakes to :8080)")
        print("  3) Limited TCP port scan (ports 8080..8087)")
        print("  4) Repeated connection burst (14 TCP conns to :8080, 4/s)")
        print("  5) Controlled traffic volume variation (<= 16 KB/req)")
        print("  6) Synthetic mixed anomaly-eval pattern (3 HTTP + 6-port probe)")
        print("  q) Stop / Quit")
        try:
            choice = input("Select scenario [1-6/q]: ").strip().lower()
        except EOFError:
            return 0
        if choice == "1":
            run_normal_mode(target)
        elif choice == "2":
            run_connect_mode(target)
        elif choice == "3":
            run_portscan_mode(target)
        elif choice == "4":
            run_burst_mode(target)
        elif choice == "5":
            run_volume_mode(target)
        elif choice == "6":
            run_synthetic_mode(target)
        elif choice in ("q", "quit", "exit"):
            print("Stopped.")
            return 0
        else:
            print("Invalid option.")
    return 0


def main() -> int:
    signal.signal(signal.SIGINT, _handle_stop)
    signal.signal(signal.SIGTERM, _handle_stop)

    parser = argparse.ArgumentParser(description="Controlled 6-scenario Termux lab traffic generator.")
    parser.add_argument(
        "--mode",
        choices=["normal", "connect", "portscan", "burst", "volume", "synthetic", "menu"],
        default="menu",
    )
    parser.add_argument("--target", default=DEFAULT_TARGET)
    parser.add_argument("--port", type=int, default=DEFAULT_HTTP_PORT)
    parser.add_argument("--ports", default=",".join(str(p) for p in DEFAULT_SCAN_PORTS))
    parser.add_argument("--count", type=int, default=None)
    parser.add_argument("--rate", type=float, default=4.0, help="Burst rate in connections/sec (max 5.0)")
    parser.add_argument("--delay", type=float, default=None)
    args = parser.parse_args()

    try:
        target = validate_target(args.target)
        if args.mode == "menu":
            return _interactive_menu(target)
        if args.mode == "normal":
            run_normal_mode(target, port=args.port, count=args.count or 6, interval_s=args.delay or 2.0)
        elif args.mode == "connect":
            run_connect_mode(target, port=args.port, count=args.count or 3, delay_s=args.delay or 1.0)
        elif args.mode == "portscan":
            ports = [int(p.strip()) for p in args.ports.split(",") if p.strip()]
            run_portscan_mode(target, ports=ports, delay_s=args.delay or 0.25)
        elif args.mode == "burst":
            run_burst_mode(target, port=args.port, count=args.count or 14, rate_cps=args.rate)
        elif args.mode == "volume":
            run_volume_mode(target, port=args.port)
        elif args.mode == "synthetic":
            run_synthetic_mode(target, port=args.port)
    except ValueError as exc:
        print(f"ERROR: {exc}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
