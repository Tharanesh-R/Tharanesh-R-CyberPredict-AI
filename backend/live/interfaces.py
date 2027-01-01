"""Automatic network interface discovery, validation, and capture permission checks."""
from __future__ import annotations

import grp
import json
import os
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

_IFACE_NAME_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9_.:-]{0,63}$")


def validate_interface_name(name: str) -> str:
    """Validate interface name safely to prevent tshark option injection (e.g. `-i -X`)."""
    cleaned = name.strip()
    if not _IFACE_NAME_RE.match(cleaned):
        raise ValueError(
            f"Invalid interface name {name!r}. Allowed: alphanumeric, '_', '.', ':', '-' (no leading '-')."
        )
    return cleaned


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
                        "is_up": state == "UP" or (name == "lo" and state == "UNKNOWN"),
                        "ipv4": [],
                        "ipv6": [],
                        "mtu": None,
                    }
                )

    # Sort: active Wi-Fi/Ethernet first, then loopback, then down/virtual
    priority = {"wifi": 0, "ethernet": 1, "other": 2, "loopback": 3, "virtual": 4}
    interfaces.sort(key=lambda x: (0 if x["is_up"] else 1, priority.get(x["kind"], 5), x["name"]))
    return interfaces


def get_interface_info(iface_name: str) -> dict[str, Any] | None:
    """Return metadata dictionary for one named interface, or None if absent."""
    for iface in discover_interfaces():
        if iface["name"] == iface_name:
            return iface
    return None


def get_interface_ips(iface_name: str) -> set[str]:
    """Return all local IPv4/IPv6 addresses bound to a specific interface."""
    iface = get_interface_info(iface_name)
    if iface is None:
        return set()
    return set(iface["ipv4"]) | set(iface["ipv6"])


def _check_capture_permissions(dumpcap: str | None) -> dict[str, Any]:
    """Inspect non-root dumpcap capture capability and wireshark group membership."""
    is_root = hasattr(os, "geteuid") and os.geteuid() == 0
    in_wireshark_group = False
    try:
        ws_gid = grp.getgrnam("wireshark").gr_gid
        in_wireshark_group = ws_gid in set(os.getgroups()) or os.getgid() == ws_gid
    except KeyError:
        in_wireshark_group = False

    dumpcap_caps: str | None = None
    has_caps = False
    dumpcap_exec = bool(dumpcap and os.access(dumpcap, os.X_OK))

    if dumpcap:
        getcap_bin = shutil.which("getcap") or (
            "/sbin/getcap" if Path("/sbin/getcap").exists() else None
        )
        if getcap_bin:
            try:
                out = subprocess.check_output(
                    [getcap_bin, dumpcap], text=True, timeout=3, stderr=subprocess.DEVNULL
                ).strip()
                dumpcap_caps = out or None
                if out and "cap_net_raw" in out and "cap_net_admin" in out:
                    has_caps = True
            except Exception:
                dumpcap_caps = None

    remediation = (
        "Run `sudo usermod -aG wireshark $USER && sudo dpkg-reconfigure wireshark-common` "
        "(choose Yes), then log out and back in so non-root capture works without running Python with sudo."
    )

    if is_root:
        return {
            "is_root": True,
            "in_wireshark_group": in_wireshark_group,
            "dumpcap_caps": dumpcap_caps,
            "permission_ok": True,
            "permission_detail": "Running as root (not recommended; prefer wireshark group + dumpcap capabilities).",
            "remediation": None,
        }
    if has_caps and dumpcap_exec:
        return {
            "is_root": False,
            "in_wireshark_group": in_wireshark_group,
            "dumpcap_caps": dumpcap_caps,
            "permission_ok": True,
            "permission_detail": "Non-root capture enabled via dumpcap capabilities (cap_net_admin, cap_net_raw).",
            "remediation": None,
        }
    if dumpcap and not dumpcap_exec and not in_wireshark_group:
        return {
            "is_root": False,
            "in_wireshark_group": False,
            "dumpcap_caps": dumpcap_caps,
            "permission_ok": False,
            "permission_detail": "User lacks execute permission on dumpcap and is not in the wireshark group.",
            "remediation": remediation,
        }
    if dumpcap_caps is None and not in_wireshark_group:
        return {
            "is_root": False,
            "in_wireshark_group": False,
            "dumpcap_caps": None,
            "permission_ok": False,
            "permission_detail": "Non-root packet capture capabilities were not detected on dumpcap.",
            "remediation": remediation,
        }
    return {
        "is_root": False,
        "in_wireshark_group": in_wireshark_group,
        "dumpcap_caps": dumpcap_caps,
        "permission_ok": None,
        "permission_detail": "Capture tool present; permission could not be statically confirmed.",
        "remediation": remediation if not in_wireshark_group else None,
    }


def check_capture_backend() -> dict[str, Any]:
    """Check whether tshark/dumpcap packet metadata capture is installed and permitted."""
    tshark = shutil.which("tshark")
    dumpcap = shutil.which("dumpcap")
    perms = _check_capture_permissions(dumpcap)
    return {
        "backend": "tshark" if tshark else None,
        "tool": "tshark" if tshark else None,
        "tshark_path": tshark,
        "dumpcap_path": dumpcap,
        "available": bool(tshark),
        "payload_storage": "none (metadata headers only)",
        **perms,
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
