from __future__ import annotations

import math
import os

import numpy as np

from .config import Config


class RandomPolicy:
    name = "Random"

    def __init__(self, seed: int = 0):
        self.rng = np.random.default_rng(seed)

    def __call__(self, obs):
        return self.rng.uniform(-1, 1, 2)


class HeuristicPolicy:
    name = "Hand-coded"

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.nr = len(cfg.env.ray_angles_deg)

    def __call__(self, obs):
        c, e = self.cfg.car, self.cfg.env
        i = self.nr
        speed = obs[i] * e.speed_norm
        err = obs[i + 1] * math.pi
        lat = obs[i + 2] * self.cfg.world.road_width / 2
        look = np.arctanh(np.clip(obs[i + 6:], -0.98, 0.98)) / e.curvature_scale
        steer_ff = math.atan(look[0] * c.wheelbase)
        delta = steer_ff - 1.2 * err - math.atan(0.05 * lat / (speed / 60 + 0.5))
        steer = float(np.clip(delta / c.max_steer, -1, 1))
        v_target = 280.0
        for d, k in zip(e.lookahead_px, np.abs(look)):
            if k > 1e-4:
                v_allow = math.sqrt(0.55 * c.grip / k)
                v_target = min(v_target, math.sqrt(v_allow ** 2 + 2 * 0.5 * c.brake_decel * d))
        thr = float(np.clip((v_target - speed) / 25.0, -1, 1))
        return np.array([steer, thr])


class ModelPolicy:

    def __init__(self, path: str, deterministic: bool = True, name: str | None = None):
        self.path = path
        self.deterministic = deterministic
        self.name = name or os.path.basename(path).replace(".zip", "")
        self.mtime = 0.0
        self.load()

    def load(self) -> None:
        from stable_baselines3 import PPO
        self.model = PPO.load(self.path, device="cpu")
        self.mtime = os.path.getmtime(self.path)

    def maybe_reload(self) -> bool:
        try:
            m = os.path.getmtime(self.path)
            if m != self.mtime:
                self.load()
                return True
        except Exception:
            pass
        return False

    def __call__(self, obs):
        action, _ = self.model.predict(obs, deterministic=self.deterministic)
        return action
