"""
monitoring/metrics.py

Lightweight in-process metrics counters.
Exposed at GET /metrics by the FastAPI app (plain text, Prometheus format).
No external dependencies — just Python atomics via threading.Lock.

In production, swap this for the official prometheus_client library and
point a Prometheus scraper at /metrics. The format is identical.
"""
import threading
import time
from typing import Dict


class Counter:
    """Thread-safe monotonically increasing counter."""
    def __init__(self, name: str, description: str):
        self.name = name
        self.description = description
        self._value: float = 0.0
        self._lock = threading.Lock()

    def inc(self, amount: float = 1.0) -> None:
        with self._lock:
            self._value += amount

    @property
    def value(self) -> float:
        with self._lock:
            return self._value


class Gauge:
    """Thread-safe gauge (can go up and down)."""
    def __init__(self, name: str, description: str):
        self.name = name
        self.description = description
        self._value: float = 0.0
        self._lock = threading.Lock()

    def set(self, value: float) -> None:
        with self._lock:
            self._value = value

    def inc(self, amount: float = 1.0) -> None:
        with self._lock:
            self._value += amount

    @property
    def value(self) -> float:
        with self._lock:
            return self._value


# ── Registry ──────────────────────────────────────────────────────────────────

class MetricsRegistry:
    def __init__(self):
        self._counters: Dict[str, Counter] = {}
        self._gauges: Dict[str, Gauge] = {}
        self._start_time = time.time()

    def counter(self, name: str, description: str = "") -> Counter:
        if name not in self._counters:
            self._counters[name] = Counter(name, description)
        return self._counters[name]

    def gauge(self, name: str, description: str = "") -> Gauge:
        if name not in self._gauges:
            self._gauges[name] = Gauge(name, description)
        return self._gauges[name]

    def render_prometheus(self) -> str:
        """Returns metrics in Prometheus text exposition format."""
        lines = []
        lines.append(f"# HELP process_uptime_seconds Time since pipeline started")
        lines.append(f"# TYPE process_uptime_seconds gauge")
        lines.append(f"process_uptime_seconds {time.time() - self._start_time:.1f}")

        for c in self._counters.values():
            lines.append(f"# HELP {c.name} {c.description}")
            lines.append(f"# TYPE {c.name} counter")
            lines.append(f"{c.name}_total {c.value}")

        for g in self._gauges.values():
            lines.append(f"# HELP {g.name} {g.description}")
            lines.append(f"# TYPE {g.name} gauge")
            lines.append(f"{g.name} {g.value}")

        return "\n".join(lines) + "\n"


# ── Global singleton — import this everywhere ─────────────────────────────────
registry = MetricsRegistry()

# Pre-define the metrics used by the pipeline
frames_processed   = registry.counter("cctv_frames_processed",   "Total frames read from RTSP stream")
frames_inferred    = registry.counter("cctv_frames_inferred",     "Frames run through YOLO inference")
detections_total   = registry.counter("cctv_detections",          "Total person detections")
events_fired       = registry.counter("cctv_events_fired",        "Intrusion events fired")
stream_reconnects  = registry.counter("cctv_stream_reconnects",   "RTSP stream reconnection attempts")
inference_errors   = registry.counter("cctv_inference_errors",    "Inference failures")
avg_inference_ms   = registry.gauge("cctv_avg_inference_ms",      "Rolling average inference latency (ms)")
buffer_fill_pct    = registry.gauge("cctv_buffer_fill_pct",       "Frame buffer fill percentage")
ws_clients         = registry.gauge("cctv_websocket_clients",     "Active WebSocket connections")
