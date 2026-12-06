from __future__ import annotations

import math

import numpy as np

from .config import CarConfig


class Car:
    def __init__(self, cfg: CarConfig):
        self.cfg = cfg
        self.reset(0.0, 0.0, 0.0, 0.0)

    def reset(self, x: float, y: float, heading: float, speed: float = 0.0) -> None:
        self.x, self.y, self.heading, self.v = float(x), float(y), float(heading), float(speed)
        self.steer = 0.0
        self.thr = 0.0
        self.yaw_rate = 0.0
        self.grip_usage = 0.0
        self.saturated = False

    def step(self, steer_cmd: float, thr_cmd: float, dt: float) -> None:
        c = self.cfg
        d = c.steer_rate * dt
        self.steer += float(np.clip(steer_cmd - self.steer, -d, d))
        d = c.throttle_rate * dt
        self.thr += float(np.clip(thr_cmd - self.thr, -d, d))

        v = self.v
        if self.thr >= 0:
            a_tire = self.thr * c.engine_accel * max(0.0, 1.0 - v / c.engine_fade_speed)
        else:
            a_tire = self.thr * c.brake_decel if v > 0.5 else 0.0


        avail = math.sqrt(max(c.grip ** 2 - a_tire ** 2, 0.0))
        kappa = math.tan(self.steer * c.max_steer) / c.wheelbase
        a_lat_req = v * v * abs(kappa)
        scrub = 0.0
        self.saturated = False
        if a_lat_req > avail and v > 1e-3:
            kappa = math.copysign(avail / (v * v), kappa)
            scrub = min(c.understeer_scrub * (a_lat_req - avail), 200.0)
            self.saturated = True
        a_lat = v * v * abs(kappa)
        self.grip_usage = min(1.5, math.hypot(a_tire, a_lat) / c.grip)

        drag = c.drag * v * v + (c.rolling if v > 0.5 else 0.0)
        self.yaw_rate = v * kappa
        self.v = max(0.0, v + (a_tire - drag - scrub) * dt)
        self.heading += self.yaw_rate * dt
        self.x += math.cos(self.heading) * self.v * dt
        self.y += math.sin(self.heading) * self.v * dt

    def corners(self) -> np.ndarray:
        c, s = math.cos(self.heading), math.sin(self.heading)
        hl, hw = self.cfg.length / 2, self.cfg.width / 2
        pts = [(hl, -hw), (hl, hw), (-hl, hw), (-hl, -hw)]
        return np.array([(self.x + c * lx - s * ly, self.y + s * lx + c * ly) for lx, ly in pts])
