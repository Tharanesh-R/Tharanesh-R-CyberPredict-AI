"""Optional PCAP/PCAPNG packet-to-flow feature extractor using Scapy.

No PCAP files are present in the initial workspace. This module provides real
bidirectional flow extraction for user-uploaded PCAP/PCAPNG files during future
offline or live analysis, producing schema-aligned flow features.
"""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def extract_flows_from_pcap(pcap_path: Path, max_packets: int = 50000) -> pd.DataFrame:
    """Extract bidirectional flow-level features from a PCAP/PCAPNG file.

    Args:
        pcap_path: Path to .pcap or .pcapng file.
        max_packets: Safety cap for low-RAM CPU-only hosts.

    Returns:
        DataFrame with timestamped flow statistics compatible with CyberPredict AI.
    """
    try:
        from scapy.all import IP, TCP, UDP, PcapReader  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "Scapy is required for PCAP feature extraction but is not installed."
        ) from exc

    if not pcap_path.exists():
        raise FileNotFoundError(f"PCAP file not found: {pcap_path}")

    flows: dict[tuple[str, int, str, int, int], dict[str, Any]] = defaultdict(
        lambda: {
            "start_ts": None,
            "end_ts": None,
            "fwd_pkts": 0,
            "bwd_pkts": 0,
            "fwd_bytes": 0,
            "bwd_bytes": 0,
            "fwd_lens": [],
            "bwd_lens": [],
            "iats": [],
            "last_ts": None,
            "syn": 0,
            "fin": 0,
            "rst": 0,
            "psh": 0,
            "ack": 0,
            "urg": 0,
        }
    )

    pkt_count = 0
    with PcapReader(str(pcap_path)) as reader:
        for pkt in reader:
            if pkt_count >= max_packets:
                break
            if IP not in pkt:
                continue
            pkt_count += 1
            ip = pkt[IP]
            proto = int(ip.proto)
            src_ip = str(ip.src)
            dst_ip = str(ip.dst)
            sport = 0
            dport = 0
            flags = 0
            if TCP in pkt:
                sport = int(pkt[TCP].sport)
                dport = int(pkt[TCP].dport)
                flags = int(pkt[TCP].flags)
            elif UDP in pkt:
                sport = int(pkt[UDP].sport)
                dport = int(pkt[UDP].dport)

            fwd_key = (src_ip, sport, dst_ip, dport, proto)
            rev_key = (dst_ip, dport, src_ip, sport, proto)
            is_fwd = True
            if rev_key in flows and fwd_key not in flows:
                key = rev_key
                is_fwd = False
            else:
                key = fwd_key

            st = flows[key]
            ts = float(pkt.time)
            plen = int(len(pkt))
            if st["start_ts"] is None:
                st["start_ts"] = ts
            st["end_ts"] = ts
            if st["last_ts"] is not None:
                st["iats"].append(max(ts - st["last_ts"], 0.0) * 1e6)
            st["last_ts"] = ts

            if is_fwd:
                st["fwd_pkts"] += 1
                st["fwd_bytes"] += plen
                st["fwd_lens"].append(plen)
            else:
                st["bwd_pkts"] += 1
                st["bwd_bytes"] += plen
                st["bwd_lens"].append(plen)

            if proto == 6:
                if flags & 0x02:
                    st["syn"] += 1
                if flags & 0x01:
                    st["fin"] += 1
                if flags & 0x04:
                    st["rst"] += 1
                if flags & 0x08:
                    st["psh"] += 1
                if flags & 0x10:
                    st["ack"] += 1
                if flags & 0x20:
                    st["urg"] += 1

    rows: list[dict[str, Any]] = []
    for (sip, sp, dip, dp, proto), st in flows.items():
        dur_s = max((st["end_ts"] or 0.0) - (st["start_ts"] or 0.0), 1e-6)
        tot_pkts = st["fwd_pkts"] + st["bwd_pkts"]
        tot_bytes = st["fwd_bytes"] + st["bwd_bytes"]
        all_lens = st["fwd_lens"] + st["bwd_lens"]
        rows.append(
            {
                "Source IP": sip,
                "Source Port": sp,
                "Destination IP": dip,
                "Destination Port": dp,
                "Protocol": proto,
                "Timestamp": pd.to_datetime(st["start_ts"], unit="s").isoformat(),
                "Flow Duration": dur_s * 1e6,
                "Total Fwd Packets": st["fwd_pkts"],
                "Total Backward Packets": st["bwd_pkts"],
                "Total Length of Fwd Packets": st["fwd_bytes"],
                "Total Length of Bwd Packets": st["bwd_bytes"],
                "Flow Bytes/s": tot_bytes / dur_s,
                "Flow Packets/s": tot_pkts / dur_s,
                "Packet Length Mean": float(np.mean(all_lens)) if all_lens else 0.0,
                "Packet Length Std": float(np.std(all_lens)) if all_lens else 0.0,
                "Flow IAT Mean": float(np.mean(st["iats"])) if st["iats"] else 0.0,
                "Flow IAT Max": float(np.max(st["iats"])) if st["iats"] else 0.0,
                "SYN Flag Count": st["syn"],
                "FIN Flag Count": st["fin"],
                "RST Flag Count": st["rst"],
                "PSH Flag Count": st["psh"],
                "ACK Flag Count": st["ack"],
                "URG Flag Count": st["urg"],
            }
        )
    return pd.DataFrame(rows)
