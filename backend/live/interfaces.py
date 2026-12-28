"""Automatic network interface discovery and capture-tool capability check."""
from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from typing import Any


def _classify_iface_kind(name: str) -> str:
    if name == "lo":
        return "loopback"
    sys_dir = Path("/sys/class/net") / name
    if (sys_dir / "wireless").exists() or name.startswith(("wl", "wlan", "wifi")):
        return "wifi"
    if name.startswith(("en", "eth")):
        return "ethernet"
    if name.startswith(("docker", "br-", "veth", "virbr", "tun", "tap")):
        return "virtual"
    return "other"


def discover_interfaces() -> list[dict[str, Any]]:
    """Return available Linux network interfaces with IPs, link state, and type."""
    interfaces: list[dict[str, Any]] = []
    try:
        out = subprocess.check_output(
            ["ip", "-j", "addr", "show"], text=True, timeout=5, stderr=subprocess.DEVNULL
        )
        raw = json.loads(out)
        for item in raw:
            name = str(item.get("ifname", ""))
            if not name:
                continue
            state = str(item.get("operstate", "UNKNOWN")).upper()
            ipv4: list[str] = []
            ipv6: list[str] = []
            for addr in item.get("addr_info", []):
                local = addr.get("local")
                fam = addr.get("family")
                if not local:
                    continue
                if fam == "inet":
                    ipv4.append(str(local))
                elif fam == "inet6":
                    ipv6.append(str(local))
            kind = _classify_iface_kind(name)
            interfaces.append(
                {
                    "name": name,
                    "kind": kind,
                    "state": state,
                    "is_up": state == "UP" or (name == "lo" and state == "UNKNOWN"),
                    "ipv4": ipv4,
                    "ipv6": ipv6,
                    "mtu": item.get("mtu"),
                }
            )
    except Exception:
        # Fallback via /sys/class/net if `ip -j` unavailable
        net_dir = Path("/sys/class/net")
        if net_dir.exists():
            for p in sorted(net_dir.iterdir()):
                name = p.name
                state = (p / "operstate").read_text().strip().upper() if (p / "operstate").exists() else "UNKNOWN"
                interfaces.append(
                    {
                        "name": name,
                        "kind": _classify_iface_kind(name),
                        "state": state,
                        "is_up": state == "UP",
                        "ipv4": [],
                        "ipv6": [],
                        "mtu": None,
                    }
                )

    # Sort: active Wi-Fi/Ethernet first, then loopback, then down/virtual
    priority = {"wifi": 0, "ethernet": 1, "other": 2, "loopback": 3, "virtual": 4}
    interfaces.sort(key=lambda x: (0 if x["is_up"] else 1, priority.get(x["kind"], 5), x["name"]))
    return interfaces


def get_interface_ips(iface_name: str) -> set[str]:
    """Return all local IPv4/IPv6 addresses bound to a specific interface."""
    for iface in discover_interfaces():
        if iface["name"] == iface_name:
            return set(iface["ipv4"]) | set(iface["ipv6"])
    return set()


def check_capture_backend() -> dict[str, Any]:
    """Check whether tshark/dumpcap packet metadata capture is available."""
    tshark = shutil.which("tshark")
    dumpcap = shutil.which("dumpcap")
    return {
        "backend": "tshark" if tshark else None,
        "tshark_path": tshark,
        "dumpcap_path": dumpcap,
        "available": bool(tshark),
        "payload_storage": "none (metadata headers only)",
    }


def discover_system_dns_servers() -> set[str]:
    """Read configured DNS resolver IPs dynamically from /etc/resolv.conf.

    Never hardcodes lab/campus IPs and never acts as a blind port-53 whitelist.
    """
    servers: set[str] = set()
    resolv = Path("/etc/resolv.conf")
    if not resolv.exists():
        return servers
    try:
        for raw_line in resolv.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) >= 2 and parts[0] == "nameserver":
                servers.add(parts[1])
    except Exception:
        pass
    return servers
