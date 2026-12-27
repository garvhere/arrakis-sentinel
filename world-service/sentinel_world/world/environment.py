"""Physical environment (PLAN 6.1): wind, weather, storms, seismic field, traffic.

Everything here is physical state that the world advances each tick. Parts of it
are observable (storm intensity, wind, weather, harvester traffic); the true
seismic field is observed only through noisy sensors.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage

from ..config import Params


@dataclass
class Storm:
    id: int
    cx: float
    cy: float
    vx: float
    vy: float
    radius: float
    peak: float
    life: int
    age: int = 0
    injected: bool = False

    def envelope(self) -> float:
        ramp = 8.0
        a = min(1.0, (self.age + 1) / ramp)
        b = min(1.0, max(0.0, (self.life - self.age) / ramp))
        return a * b


@dataclass
class Bump:
    """A decaying or timed seismic anomaly (aftershock or injected worm surge)."""
    cx: float
    cy: float
    amp: float
    sigma: float
    decay: float        # multiplicative per tick (1.0 = constant)
    ticks_left: int
    target: float = 0.0  # if > amp, the bump grows linearly toward target (ramp)
    grow: float = 0.0


@dataclass
class Environment:
    p: Params
    n: int
    rng: np.random.Generator
    xx: np.ndarray = field(init=False)
    yy: np.ndarray = field(init=False)
    wind_base: np.ndarray = field(init=False)      # global (u, v) m/s
    wind_coarse: np.ndarray = field(init=False)    # (2, 8, 8) perturbation
    natural: np.ndarray = field(init=False)        # natural seismic component, ~unit std
    bumps: list[Bump] = field(default_factory=list)
    storms: list[Storm] = field(default_factory=list)
    traffic: np.ndarray = field(init=False)        # EMA of harvester presence (disk radius 3)
    temp_c: float = 0.0
    humidity: float = 0.0
    _storm_id: int = 0
    _nat_scale: float = 1.0

    def __post_init__(self) -> None:
        n = self.n
        self.yy, self.xx = np.mgrid[0:n, 0:n].astype(float)
        ang = self.rng.uniform(0, 2 * np.pi)
        sp = self.p.environment.wind_mean_speed
        self.wind_base = np.array([np.cos(ang), np.sin(ang)]) * sp
        self.wind_coarse = self.rng.standard_normal((2, 8, 8)) * 1.5
        sig = self.p.environment.seismic_corr_cells / 2.0
        probe = ndimage.gaussian_filter(self.rng.standard_normal((n, n)), sig, mode="wrap")
        self._nat_scale = 1.0 / (probe.std() + 1e-12)
        self.natural = probe * self._nat_scale
        self.traffic = np.zeros((n, n))
        r = 3
        ky, kx = np.mgrid[-r:r + 1, -r:r + 1]
        self._disk = ((kx**2 + ky**2) <= r * r).astype(float)
        self._disk /= self._disk.sum()
        self._disk *= 9.0  # roughly "one harvester" ~ 1 within radius-1 core
        self.update_weather(0)

    # ---------------------------------------------------------------- wind
    def wind_field(self) -> tuple[np.ndarray, np.ndarray]:
        up = ndimage.zoom(self.wind_coarse, (1, self.n / 8, self.n / 8), order=1)
        return self.wind_base[0] + up[0], self.wind_base[1] + up[1]

    def wind_speed(self) -> np.ndarray:
        u, v = self.wind_field()
        return np.hypot(u, v)

    def advance_wind(self) -> None:
        a = self.p.environment.wind_ar
        s = np.sqrt(1 - a * a)
        sp = self.p.environment.wind_mean_speed
        target = self.wind_base / (np.linalg.norm(self.wind_base) + 1e-9) * sp
        self.wind_base = a * self.wind_base + (1 - a) * target + s * self.rng.standard_normal(2) * 1.2
        self.wind_coarse = a * self.wind_coarse + s * self.rng.standard_normal((2, 8, 8)) * 1.5

    # ---------------------------------------------------------------- weather
    def update_weather(self, tick: int) -> None:
        c = self.p.climate
        hour = (tick % self.p.grid.ticks_per_day) / self.p.grid.ticks_per_day * 24.0
        phase = np.cos(2 * np.pi * (hour - 15.0) / 24.0)  # warmest mid-afternoon
        self.temp_c = c.temp_mean_c + 0.5 * c.temp_diurnal_range_c * phase + self.rng.normal(0, 0.6)
        h = c.humidity_mean - 0.5 * c.humidity_diurnal_range * phase + self.rng.normal(0, 0.02)
        self.humidity = float(np.clip(h, 0.03, 0.95))

    # ---------------------------------------------------------------- storms
    def spawn_storm(self, *, edge: str | None = None, cx: float | None = None, cy: float | None = None,
                    radius: float | None = None, peak: float | None = None, life: int | None = None,
                    speed: float | None = None, injected: bool = False) -> Storm:
        e = self.p.environment
        n = self.n
        wb = self.wind_base / (np.linalg.norm(self.wind_base) + 1e-9)
        if edge is not None:
            dirs = {"n": (0, -1), "s": (0, 1), "e": (1, 0), "w": (-1, 0), "ne": (1, -1), "nw": (-1, -1),
                    "se": (1, 1), "sw": (-1, 1)}
            dx, dy = dirs[edge]
            norm = np.hypot(dx, dy)
            cx = n / 2 + dx / norm * (n / 2 + 4)
            cy = n / 2 + dy / norm * (n / 2 + 4)
            vdir = np.array([-dx, -dy]) / norm
        else:
            if cx is None or cy is None:
                # upwind edge
                cx = n / 2 - wb[0] * (n / 2 + 4) + self.rng.uniform(-n / 4, n / 4) * abs(wb[1])
                cy = n / 2 - wb[1] * (n / 2 + 4) + self.rng.uniform(-n / 4, n / 4) * abs(wb[0])
            vdir = wb
        sp = speed if speed is not None else self.rng.uniform(*e.storm_speed)
        s = Storm(
            id=self._storm_id,
            cx=float(cx), cy=float(cy),
            vx=float(vdir[0] * sp), vy=float(vdir[1] * sp),
            radius=float(radius if radius is not None else self.rng.uniform(*e.storm_radius)),
            peak=float(peak if peak is not None else self.rng.uniform(*e.storm_peak)),
            life=int(life if life is not None else self.rng.integers(e.storm_life[0], e.storm_life[1] + 1)),
            injected=injected,
        )
        self._storm_id += 1
        self.storms.append(s)
        return s

    def advance_storms(self) -> None:
        rate = self.p.environment.storm_rate_per_day / self.p.grid.ticks_per_day
        if self.rng.random() < rate:
            self.spawn_storm()
        alive = []
        for s in self.storms:
            s.cx += s.vx
            s.cy += s.vy
            s.age += 1
            if s.age < s.life:
                alive.append(s)
        self.storms = alive

    def storm_field(self) -> np.ndarray:
        S = np.zeros((self.n, self.n))
        for s in self.storms:
            d2 = (self.xx - s.cx) ** 2 + (self.yy - s.cy) ** 2
            S = np.maximum(S, s.peak * s.envelope() * np.exp(-d2 / (2 * s.radius**2)))
        return S

    # ---------------------------------------------------------------- seismic
    def advance_seismic(self) -> None:
        e = self.p.environment
        a = e.seismic_ar
        w = ndimage.gaussian_filter(self.rng.standard_normal((self.n, self.n)), e.seismic_corr_cells / 2.0, mode="wrap")
        self.natural = a * self.natural + np.sqrt(1 - a * a) * w * self._nat_scale
        keep = []
        for b in self.bumps:
            if b.target > b.amp:
                b.amp = min(b.target, b.amp + b.grow)
            else:
                b.amp *= b.decay
            b.ticks_left -= 1
            if b.ticks_left > 0 and (b.amp > 0.02 or b.target > b.amp):
                keep.append(b)
        self.bumps = keep

    def anomaly_field(self) -> np.ndarray:
        A = np.zeros((self.n, self.n))
        for b in self.bumps:
            A += b.amp * np.exp(-((self.xx - b.cx) ** 2 + (self.yy - b.cy) ** 2) / (2 * b.sigma**2))
        return A

    def add_aftershock(self, cx: float, cy: float) -> None:
        e = self.p.environment
        self.bumps.append(Bump(cx, cy, e.aftershock_amp, e.bump_sigma, e.aftershock_decay, 30))

    def add_surge(self, cx: float, cy: float, amp: float, sigma: float, ticks: int, ramp: int = 6) -> None:
        """Worm surge: a seismic anomaly that builds over `ramp` ticks, then holds."""
        self.bumps.append(Bump(cx, cy, 0.0, sigma, 1.0, ticks, target=amp, grow=amp / max(1, ramp)))

    def harvester_bump_field(self, positions: np.ndarray, amps: np.ndarray) -> np.ndarray:
        """Seismic contribution of harvesters at float positions (k, 2) with amplitudes (k,)."""
        B = np.zeros((self.n, self.n))
        s2 = 2 * self.p.environment.bump_sigma**2
        for (x, y), a in zip(positions, amps):
            if a <= 0:
                continue
            B += a * np.exp(-((self.xx - x) ** 2 + (self.yy - y) ** 2) / s2)
        return B

    # ---------------------------------------------------------------- traffic
    def advance_traffic(self, positions: np.ndarray) -> None:
        pres = np.zeros((self.n, self.n))
        for x, y in positions:
            xi, yi = int(round(x)), int(round(y))
            if 0 <= xi < self.n and 0 <= yi < self.n:
                pres[yi, xi] += 1.0
        dens = ndimage.convolve(pres, self._disk, mode="constant")
        alpha = 2.0 / (12 + 1)
        self.traffic = (1 - alpha) * self.traffic + alpha * dens
