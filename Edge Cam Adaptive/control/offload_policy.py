# control/offload_policy.py
from dataclasses import dataclass
from typing import Literal

@dataclass
class NetProfile:
    uplink_mbps: float
    downlink_mbps: float
    rtt_ms: float

@dataclass
class ComputeProfile:
    proc_ms: float  # average processing time at remote

@dataclass
class OffloadDecision:
    place: Literal["local", "fog", "cloud"]
    est_local_ms: float
    est_fog_ms: float
    est_cloud_ms: float

class OffloadPolicy:
    """
    Simple estimator + hysteresis. Compares:
      - local latency (observed/predicted dt_ms)
      - fog latency (uplink + proc + downlink + rtt)
      - cloud latency (uplink + proc + downlink + rtt)
    Keeps last decision for 'min_hold_frames' to avoid thrashing.
    """
    def __init__(self, fog_net: NetProfile, cloud_net: NetProfile,
                 fog_cpu: ComputeProfile, cloud_cpu: ComputeProfile,
                 min_hold_frames: int = 25):
        self.fog_net = fog_net
        self.cloud_net = cloud_net
        self.fog_cpu = fog_cpu
        self.cloud_cpu = cloud_cpu
        self.min_hold = min_hold_frames
        self._last = "local"
        self._hold = 0

    @staticmethod
    def _net_time_ms(size_bytes: int, net: NetProfile, include_rtt: bool=True) -> float:
        # time = size / rate + RTT + return (we assume similar size back but typically smaller; ignore back payload)
        upl_ms = (size_bytes * 8.0) / (net.uplink_mbps * 1e6) * 1000.0
        down_ms = (size_bytes * 8.0) / (net.downlink_mbps * 1e6) * 1000.0 * 0.1  # assume 10% down payload
        rtt = net.rtt_ms if include_rtt else 0.0
        return upl_ms + down_ms + rtt

    def estimate(self, width: int, height: int, jpeg_ratio: float, local_dt_pred_ms: float) -> OffloadDecision:
        # naive JPEG size estimate
        raw_bytes = width * height * 3
        size_bytes = int(raw_bytes * jpeg_ratio)

        fog_net_ms   = self._net_time_ms(size_bytes, self.fog_net)
        cloud_net_ms = self._net_time_ms(size_bytes, self.cloud_net)

        est_local  = float(local_dt_pred_ms)
        est_fog    = fog_net_ms   + self.fog_cpu.proc_ms
        est_cloud  = cloud_net_ms + self.cloud_cpu.proc_ms

        # pick the minimum unless we're still holding a previous choice
        best = min([("local", est_local), ("fog", est_fog), ("cloud", est_cloud)], key=lambda x: x[1])[0]

        # hysteresis: hold the last choice for a few frames unless new best is significantly better
        margin = 2.0  # ms margin to trigger switch
        if self._hold > 0:
            current = self._last
            self._hold -= 1
            return OffloadDecision(current, est_local, est_fog, est_cloud)

        # if switching, require best to be better than last by margin
        last_latency = {"local": est_local, "fog": est_fog, "cloud": est_cloud}[self._last]
        best_latency = {"local": est_local, "fog": est_fog, "cloud": est_cloud}[best]
        if best != self._last and (best_latency + margin) < last_latency:
            self._last = best
            self._hold = self.min_hold
        else:
            best = self._last
            self._hold = max(self._hold, self.min_hold)

        return OffloadDecision(best, est_local, est_fog, est_cloud)
