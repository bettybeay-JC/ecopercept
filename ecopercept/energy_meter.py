from __future__ import annotations
import time
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class PowerProfile:
    cpu_w: float = 20.0
    gpu_w: float = 0.0
    edge_w: float = 0.0
    sensor_w: float = 0.0

    @classmethod
    def laptop_i7_1165g7(cls):
        return cls(cpu_w=20.0, gpu_w=0.0, edge_w=0.0, sensor_w=0.0)

    @classmethod
    def jetson_orin_nano(cls):
        return cls(cpu_w=0.0, gpu_w=0.0, edge_w=7.0, sensor_w=1.0)


@dataclass
class EpisodeResult:
    success: bool
    duration_s: float
    energy_j: float
    meta: dict = field(default_factory=dict)

    @property
    def j_per_success(self) -> Optional[float]:
        return self.energy_j if self.success else None


class EnergyMeter:
    def __init__(self, profile: Optional[PowerProfile] = None, external_reader=None):
        self.profile = profile or PowerProfile.laptop_i7_1165g7()
        self.external_reader = external_reader
        self._t0 = None
        self._energy = 0.0
        self._last_t = None

    def _current_watts(self) -> float:
        if self.external_reader is not None:
            return float(self.external_reader())
        p = self.profile
        return p.cpu_w + p.gpu_w + p.edge_w + p.sensor_w

    class _Ctx:
        def __init__(self, meter):
            self.meter = meter
        def __enter__(self):
            self.meter._t0 = time.perf_counter()
            self.meter._last_t = self.meter._t0
            self.meter._energy = 0.0
            return self
        def __exit__(self, *exc):
            self._integrate()
        def _integrate(self):
            m = self.meter
            now = time.perf_counter()
            dt = now - m._last_t
            m._energy += m._current_watts() * dt
            m._last_t = now
        def finalize(self, success: bool, meta: Optional[dict] = None):
            self._integrate()
            duration = time.perf_counter() - self.meter._t0
            return EpisodeResult(success=success, duration_s=duration,
                                 energy_j=self.meter._energy, meta=meta or {})

    def measure(self):
        return self._Ctx(self)
