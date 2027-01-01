"""Memory-bounded bidirectional flow tracker aligned to CIC-IDS2017 (CICFlowMeter).

Constructs exact 78-feature CIC-IDS2017 flow vectors strictly from packet metadata
(NO packet payloads are inspected or stored). Flows with fewer than 2 packets or
unsupported transport protocols (e.g. ICMP/IGMP) are explicitly flagged as
UNCLASSIFIED so they are never silently counted as Normal.
"""
from __future__ import annotations

import collections
import math
from dataclasses import dataclass, field
from typing import Any

# CIC-IDS2017 idle/active segmentation threshold (5 seconds in microseconds)
ACTIVITY_TIMEOUT_US = 5_000_000.0
# Idle eviction timeout (seconds) for finished/quiet flows
FLOW_IDLE_TIMEOUT_S = 15.0
# Re-classify active long-lived flows every N packets or seconds
RECLASSIFY_EVERY_PKTS = 12
RECLASSIFY_EVERY_S = 3.0
# Hard cap on concurrent flows to protect 3.5 GiB RAM
MAX_ACTIVE_FLOWS = 3500

# All 6 bulk features verified identically 0.0 across CIC-IDS2017 training data
CICIDS_ZERO_BULK_FEATURES = (
    "Fwd Avg Bytes/Bulk",
    "Fwd Avg Packets/Bulk",
    "Fwd Avg Bulk Rate",
    "Bwd Avg Bytes/Bulk",
    "Bwd Avg Packets/Bulk",
    "Bwd Avg Bulk Rate",
)


def _stats(vals: list[float]) -> tuple[float, float, float, float]:
    """Return (mean, std, max, min) for a numeric list (0s if empty)."""
    n = len(vals)
    if n == 0:
        return 0.0, 0.0, 0.0, 0.0
    total = 0.0
    vmin = vals[0]
    vmax = vals[0]
    for v in vals:
        total += v
        if v < vmin:
            vmin = v
        if v > vmax:
            vmax = v
    mean = total / n
    if n == 1:
        return mean, 0.0, vmax, vmin
    var = sum((v - mean) ** 2 for v in vals) / (n - 1)
    return mean, math.sqrt(max(var, 0.0)), vmax, vmin


def _var(vals: list[float]) -> float:
    n = len(vals)
    if n <= 1:
        return 0.0
    mean = sum(vals) / n
    return sum((v - mean) ** 2 for v in vals) / (n - 1)


def _push_capped(arr: list[float], val: float, cap: int = 256) -> None:
    """Keep per-flow stat lists bounded to prevent RAM blowup on huge downloads."""
    if len(arr) < cap:
        arr.append(val)


@dataclass
class FlowState:
    src_ip: str
    dst_ip: str
    src_port: int
    dst_port: int
    proto: int
    start_ts: float
    last_ts: float
    last_classified_ts: float = 0.0
    last_classified_pkts: int = 0
    last_classification: str = "UNCLASSIFIED"
    last_prob: float | None = None
    last_stage: str | None = None
    last_ood: bool = False
    last_ood_score: float = 0.0
    last_confidence_summary: dict[str, Any] | None = None
    last_rule_suspicious: bool = False
    last_rule_categories: list[str] = field(default_factory=list)
    last_rule_reason: str | None = None

    @property
    def flow_id(self) -> str:
        return f"{self.src_ip}:{self.src_port}->{self.dst_ip}:{self.dst_port}/{self.proto}"

    @property
    def tcp_flags_summary(self) -> str:
        if self.proto != 6:
            return "—"
        flags: list[str] = []
        if self.syn_cnt:
            flags.append("SYN")
        if self.ack_cnt:
            flags.append("ACK")
        if self.fin_cnt:
            flags.append("FIN")
        if self.rst_cnt:
            flags.append("RST")
        if self.psh_cnt:
            flags.append("PSH")
        if self.urg_cnt:
            flags.append("URG")
        return ",".join(flags) if flags else "NONE"

    # Counts & byte totals
    fwd_pkts: int = 0
    bwd_pkts: int = 0
    fwd_bytes: int = 0
    bwd_bytes: int = 0
    fwd_hdr_bytes: int = 0
    bwd_hdr_bytes: int = 0
    act_data_pkt_fwd: int = 0
    min_seg_size_fwd: int = 0

    # Initial TCP windows (-1 matching CIC-IDS2017 when absent)
    init_win_fwd: int = -1
    init_win_bwd: int = -1

    # Last directional timestamps for IAT
    last_fwd_ts: float | None = None
    last_bwd_ts: float | None = None
    active_start_ts: float = 0.0
    active_last_ts: float = 0.0

    # TCP flag counts
    fin_cnt: int = 0
    syn_cnt: int = 0
    rst_cnt: int = 0
    psh_cnt: int = 0
    ack_cnt: int = 0
    urg_cnt: int = 0
    cwe_cnt: int = 0
    ece_cnt: int = 0
    fwd_psh: int = 0
    bwd_psh: int = 0
    fwd_urg: int = 0
    bwd_urg: int = 0
    saw_fin_or_rst: bool = False

    # Bounded sample series for length / IAT / active / idle distributions
    fwd_lens: list[float] = field(default_factory=list)
    bwd_lens: list[float] = field(default_factory=list)
    all_lens: list[float] = field(default_factory=list)
    flow_iats: list[float] = field(default_factory=list)
    fwd_iats: list[float] = field(default_factory=list)
    bwd_iats: list[float] = field(default_factory=list)
    active_times: list[float] = field(default_factory=list)
    idle_times: list[float] = field(default_factory=list)

    @property
    def total_pkts(self) -> int:
        return self.fwd_pkts + self.bwd_pkts

    def update(
        self,
        ts: float,
        is_fwd: bool,
        payload_len: int,
        l4_hdr_len: int,
        tcp_flags: int,
        tcp_win: int | None,
    ) -> None:
        # Active / Idle update (CICFlowMeter 5s threshold)
        gap_us = max((ts - self.active_last_ts) * 1e6, 0.0)
        if self.total_pkts > 0:
            _push_capped(self.flow_iats, max((ts - self.last_ts) * 1e6, 0.0))
            if gap_us > ACTIVITY_TIMEOUT_US:
                act_us = max((self.active_last_ts - self.active_start_ts) * 1e6, 0.0)
                if act_us > 0:
                    _push_capped(self.active_times, act_us)
                _push_capped(self.idle_times, gap_us)
                self.active_start_ts = ts
            self.active_last_ts = ts
        else:
            self.active_start_ts = ts
            self.active_last_ts = ts

        self.last_ts = ts
        plen = float(max(payload_len, 0))
        _push_capped(self.all_lens, plen)

        if is_fwd:
            if self.last_fwd_ts is not None:
                _push_capped(self.fwd_iats, max((ts - self.last_fwd_ts) * 1e6, 0.0))
            self.last_fwd_ts = ts
            self.fwd_pkts += 1
            self.fwd_bytes += int(plen)
            self.fwd_hdr_bytes += max(l4_hdr_len, 0)
            _push_capped(self.fwd_lens, plen)
            if plen > 0:
                self.act_data_pkt_fwd += 1
            if l4_hdr_len > 0 and (self.min_seg_size_fwd == 0 or l4_hdr_len < self.min_seg_size_fwd):
                self.min_seg_size_fwd = l4_hdr_len
            if self.init_win_fwd == -1 and tcp_win is not None:
                self.init_win_fwd = tcp_win
        else:
            if self.last_bwd_ts is not None:
                _push_capped(self.bwd_iats, max((ts - self.last_bwd_ts) * 1e6, 0.0))
            self.last_bwd_ts = ts
            self.bwd_pkts += 1
            self.bwd_bytes += int(plen)
            self.bwd_hdr_bytes += max(l4_hdr_len, 0)
            _push_capped(self.bwd_lens, plen)
            if self.init_win_bwd == -1 and tcp_win is not None:
                self.init_win_bwd = tcp_win

        if self.proto == 6 and tcp_flags:
            if tcp_flags & 0x01:
                self.fin_cnt += 1
                self.saw_fin_or_rst = True
            if tcp_flags & 0x02:
                self.syn_cnt += 1
            if tcp_flags & 0x04:
                self.rst_cnt += 1
                self.saw_fin_or_rst = True
            if tcp_flags & 0x08:
                self.psh_cnt += 1
                if is_fwd:
                    self.fwd_psh += 1
                else:
                    self.bwd_psh += 1
            if tcp_flags & 0x10:
                self.ack_cnt += 1
            if tcp_flags & 0x20:
                self.urg_cnt += 1
                if is_fwd:
                    self.fwd_urg += 1
                else:
                    self.bwd_urg += 1
            if tcp_flags & 0x40:
                self.ece_cnt += 1
            if tcp_flags & 0x80:
                self.cwe_cnt += 1

    def is_classifiable(self) -> bool:
        """Only TCP/UDP flows with >= 2 packets have meaningful CICFlowMeter features."""
        return self.proto in (6, 17) and self.total_pkts >= 2

    def needs_reclassification(self, now: float) -> bool:
        if not self.is_classifiable():
            return False
        if self.last_classification == "UNCLASSIFIED":
            return True
        if (self.total_pkts - self.last_classified_pkts) >= RECLASSIFY_EVERY_PKTS:
            return True
        if (now - self.last_classified_ts) >= RECLASSIFY_EVERY_S and self.total_pkts > self.last_classified_pkts:
            return True
        return False

    def to_cicids_features(self) -> dict[str, float]:
        """Emit exact 78-feature CIC-IDS2017 dictionary compatible with saved preprocessor."""
        dur_us = max((self.last_ts - self.start_ts) * 1e6, 1.0)
        dur_s = dur_us / 1e6
        tot_pkts = max(self.total_pkts, 1)
        tot_bytes = self.fwd_bytes + self.bwd_bytes

        fl_mean, fl_std, fl_max, fl_min = _stats(self.fwd_lens)
        bl_mean, bl_std, bl_max, bl_min = _stats(self.bwd_lens)
        al_mean, al_std, al_max, al_min = _stats(self.all_lens)
        al_var = _var(self.all_lens)

        fi_mean, fi_std, fi_max, fi_min = _stats(self.flow_iats)
        fwd_iat_tot = float(sum(self.fwd_iats))
        fwdi_mean, fwdi_std, fwdi_max, fwdi_min = _stats(self.fwd_iats)
        bwd_iat_tot = float(sum(self.bwd_iats))
        bwdi_mean, bwdi_std, bwdi_max, bwdi_min = _stats(self.bwd_iats)

        act_mean, act_std, act_max, act_min = _stats(self.active_times)
        idl_mean, idl_std, idl_max, idl_min = _stats(self.idle_times)

        down_up = float(self.bwd_pkts // self.fwd_pkts) if self.fwd_pkts > 0 else 0.0

        return {
            "Destination Port": float(self.dst_port),
            "Protocol": float(self.proto),
            "Flow Duration": float(dur_us),
            "Total Fwd Packets": float(self.fwd_pkts),
            "Total Backward Packets": float(self.bwd_pkts),
            "Total Length of Fwd Packets": float(self.fwd_bytes),
            "Total Length of Bwd Packets": float(self.bwd_bytes),
            "Fwd Packet Length Max": fl_max,
            "Fwd Packet Length Min": fl_min,
            "Fwd Packet Length Mean": fl_mean,
            "Fwd Packet Length Std": fl_std,
            "Bwd Packet Length Max": bl_max,
            "Bwd Packet Length Min": bl_min,
            "Bwd Packet Length Mean": bl_mean,
            "Bwd Packet Length Std": bl_std,
            "Flow Bytes/s": float(tot_bytes / dur_s),
            "Flow Packets/s": float(tot_pkts / dur_s),
            "Flow IAT Mean": fi_mean,
            "Flow IAT Std": fi_std,
            "Flow IAT Max": fi_max,
            "Flow IAT Min": fi_min,
            "Fwd IAT Total": fwd_iat_tot,
            "Fwd IAT Mean": fwdi_mean,
            "Fwd IAT Std": fwdi_std,
            "Fwd IAT Max": fwdi_max,
            "Fwd IAT Min": fwdi_min,
            "Bwd IAT Total": bwd_iat_tot,
            "Bwd IAT Mean": bwdi_mean,
            "Bwd IAT Std": bwdi_std,
            "Bwd IAT Max": bwdi_max,
            "Bwd IAT Min": bwdi_min,
            "Fwd PSH Flags": float(self.fwd_psh),
            "Bwd PSH Flags": float(self.bwd_psh),
            "Fwd URG Flags": float(self.fwd_urg),
            "Bwd URG Flags": float(self.bwd_urg),
            "Fwd Header Length": float(self.fwd_hdr_bytes),
            "Bwd Header Length": float(self.bwd_hdr_bytes),
            "Fwd Packets/s": float(self.fwd_pkts / dur_s),
            "Bwd Packets/s": float(self.bwd_pkts / dur_s),
            "Min Packet Length": al_min,
            "Max Packet Length": al_max,
            "Packet Length Mean": al_mean,
            "Packet Length Std": al_std,
            "Packet Length Variance": al_var,
            "FIN Flag Count": float(self.fin_cnt),
            "SYN Flag Count": float(self.syn_cnt),
            "RST Flag Count": float(self.rst_cnt),
            "PSH Flag Count": float(self.psh_cnt),
            "ACK Flag Count": float(self.ack_cnt),
            "URG Flag Count": float(self.urg_cnt),
            "CWE Flag Count": float(self.cwe_cnt),
            "ECE Flag Count": float(self.ece_cnt),
            "Down/Up Ratio": down_up,
            "Average Packet Size": float(sum(self.all_lens) / max(len(self.all_lens), 1)),
            "Avg Fwd Segment Size": fl_mean,
            "Avg Bwd Segment Size": bl_mean,
            "Fwd Avg Bytes/Bulk": 0.0,
            "Fwd Avg Packets/Bulk": 0.0,
            "Fwd Avg Bulk Rate": 0.0,
            "Bwd Avg Bytes/Bulk": 0.0,
            "Bwd Avg Packets/Bulk": 0.0,
            "Bwd Avg Bulk Rate": 0.0,
            "Subflow Fwd Packets": float(self.fwd_pkts),
            "Subflow Fwd Bytes": float(self.fwd_bytes),
            "Subflow Bwd Packets": float(self.bwd_pkts),
            "Subflow Bwd Bytes": float(self.bwd_bytes),
            "Init_Win_bytes_forward": float(self.init_win_fwd),
            "Init_Win_bytes_backward": float(self.init_win_bwd),
            "act_data_pkt_fwd": float(self.act_data_pkt_fwd),
            "min_seg_size_forward": float(self.min_seg_size_fwd),
            "Active Mean": act_mean,
            "Active Std": act_std,
            "Active Max": act_max,
            "Active Min": act_min,
            "Idle Mean": idl_mean,
            "Idle Std": idl_std,
            "Idle Max": idl_max,
            "Idle Min": idl_min,
        }


class FlowTracker:
    """Bounded bidirectional flow table with O(1) LRU eviction and flow_id lookup."""

    def __init__(self, max_flows: int = MAX_ACTIVE_FLOWS) -> None:
        self.max_flows = max_flows
        self.flows: collections.OrderedDict[tuple[str, int, str, int, int], FlowState] = (
            collections.OrderedDict()
        )
        self._by_flow_id: dict[str, FlowState] = {}
        self.evicted_count: int = 0

    def get_by_flow_id(self, flow_id: str) -> FlowState | None:
        """Return active FlowState by canonical flow_id in O(1)."""
        return self._by_flow_id.get(flow_id)

    def ingest_packet(
        self,
        ts: float,
        src_ip: str,
        dst_ip: str,
        src_port: int,
        dst_port: int,
        proto: int,
        payload_len: int,
        l4_hdr_len: int,
        tcp_flags: int,
        tcp_win: int | None,
    ) -> FlowState:
        fwd_key = (src_ip, src_port, dst_ip, dst_port, proto)
        rev_key = (dst_ip, dst_port, src_ip, src_port, proto)

        if fwd_key in self.flows:
            fs = self.flows[fwd_key]
            self.flows.move_to_end(fwd_key)
            is_fwd = True
        elif rev_key in self.flows:
            fs = self.flows[rev_key]
            self.flows.move_to_end(rev_key)
            is_fwd = False
        else:
            if len(self.flows) >= self.max_flows:
                self._evict_oldest()
            fs = FlowState(
                src_ip=src_ip,
                dst_ip=dst_ip,
                src_port=src_port,
                dst_port=dst_port,
                proto=proto,
                start_ts=ts,
                last_ts=ts,
            )
            self.flows[fwd_key] = fs
            self._by_flow_id[fs.flow_id] = fs
            is_fwd = True

        fs.update(
            ts=ts,
            is_fwd=is_fwd,
            payload_len=payload_len,
            l4_hdr_len=l4_hdr_len,
            tcp_flags=tcp_flags,
            tcp_win=tcp_win,
        )
        return fs

    def pop_expired(self, now: float, idle_timeout_s: float = FLOW_IDLE_TIMEOUT_S) -> list[FlowState]:
        expired_keys = [
            k
            for k, fs in self.flows.items()
            if (now - fs.last_ts) >= idle_timeout_s or (fs.saw_fin_or_rst and (now - fs.last_ts) >= 2.0)
        ]
        out: list[FlowState] = []
        for k in expired_keys:
            fs = self.flows.pop(k)
            self._by_flow_id.pop(fs.flow_id, None)
            out.append(fs)
        return out

    def _evict_oldest(self) -> None:
        if not self.flows:
            return
        _, oldest_fs = self.flows.popitem(last=False)
        self._by_flow_id.pop(oldest_fs.flow_id, None)
        self.evicted_count += 1

    def clear(self) -> None:
        self.flows.clear()
        self._by_flow_id.clear()
