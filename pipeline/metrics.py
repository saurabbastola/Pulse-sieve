"""Streaming metrics: end-to-end tail latency, throughput, storage reduction."""
from __future__ import annotations

import time

import numpy as np


class PipelineMetrics:
    """Accumulates per-frame outcomes. Latency = decision time - acquisition stamp,
    both from ``time.perf_counter_ns()`` (system-wide monotonic clock on macOS/Linux,
    so producer and router processes share a time base)."""

    def __init__(self):
        self.latencies_ns: list[int] = []
        self.routes: dict[str, int] = {}
        self.raw_bytes = 0
        self.saved_bytes = 0
        self.first_ns: int | None = None
        self.last_ns = 0

    def record(self, t_acq_ns: int, route: str, nbytes: int, saved: bool, now_ns: int | None = None) -> None:
        now = now_ns or time.perf_counter_ns()
        self.first_ns = self.first_ns or now
        self.last_ns = now
        self.latencies_ns.append(now - t_acq_ns)
        self.routes[route] = self.routes.get(route, 0) + 1
        self.raw_bytes += nbytes
        self.saved_bytes += nbytes if saved else 0

    def summary(self) -> dict:
        n = len(self.latencies_ns)
        if n == 0:
            return {"frames": 0}
        lat_ms = np.asarray(self.latencies_ns) / 1e6
        p50, p95, p99 = np.percentile(lat_ms, [50, 95, 99])
        span_s = max((self.last_ns - self.first_ns) / 1e9, 1e-9)
        return {
            "frames": n,
            "throughput_fps": n / span_s,
            "latency_ms": {"p50": p50, "p95": p95, "p99": p99, "max": float(lat_ms.max())},
            "storage_reduction_pct": 100.0 * (1 - self.saved_bytes / self.raw_bytes),
            "routes": dict(self.routes),
        }
