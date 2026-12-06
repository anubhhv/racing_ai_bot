from __future__ import annotations

import math
import time

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .car import Car
from .config import Config
from .track import get_track, wrap_angle


class RacingEnv(gym.Env):
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 30}

    def __init__(self, cfg: Config | None = None, render_mode: str | None = None, fixed_track: int | None = None,
                 difficulty: float = 0.0, eval_mode: bool = False, laps: int | None = None):
        super().__init__()
        self.cfg = cfg or Config()
        e = self.cfg.env
        self.render_mode = render_mode
        self.fixed_track = fixed_track
        self.difficulty = float(difficulty)
        self.eval_mode = eval_mode
        self.target_laps = laps or (e.eval_laps if eval_mode else e.train_laps)
        self.car = Car(self.cfg.car)

        self._ray_ang = np.radians(np.asarray(e.ray_angles_deg, dtype=float))
        self._ray_d = np.arange(e.ray_step, e.ray_len + 1e-6, e.ray_step)
        self._look = np.asarray(e.lookahead_px, dtype=float)
        n_obs = len(self._ray_ang) + 6 + len(self._look)
        self.observation_space = spaces.Box(-1.0, 1.0, (n_obs,), np.float32)
        self.action_space = spaces.Box(-1.0, 1.0, (2,), np.float32)

        self.track = None
        self.last_rays = np.full(len(self._ray_ang), e.ray_len)
        self.done_reason: str | None = "init"
        self.steps = 0
        self.total = 0.0
        self.laps_done = 0
        self.lap_times: list[float] = []
        self._lap_start = 0
        self.idx, self.lat, self.err = 0, 0.0, 0.0
        self._renderer = None
        self._racer = None


    def set_difficulty(self, d: float) -> None:
        self.difficulty = float(d)

    @property
    def progress_frac(self) -> float:
        return min(1.0, self.total / (self.target_laps * self.track.length))

    @property
    def current_lap_time(self) -> float:
        return (self.steps - self._lap_start) * self.cfg.env.dt

    def _update_pose(self) -> None:
        self.idx, self.lat = self.track.locate(self.idx, self.car.x, self.car.y)
        self.err = float(wrap_angle(self.car.heading - self.track.heading[self.idx]))

    def _cast_rays(self) -> np.ndarray:
        w, h = self.cfg.world.width, self.cfg.world.height
        a = self.car.heading + self._ray_ang
        d = self._ray_d
        xs = np.clip((self.car.x + np.cos(a)[:, None] * d).astype(int), 0, w - 1)
        ys = np.clip((self.car.y + np.sin(a)[:, None] * d).astype(int), 0, h - 1)
        off = ~self.track.road[xs, ys]
        self.last_rays = np.where(off.any(1), d[off.argmax(1)], self.cfg.env.ray_len)
        return self.last_rays / self.cfg.env.ray_len

    def _observe(self) -> np.ndarray:
        e, car, tr = self.cfg.env, self.car, self.track
        rays = self._cast_rays()
        if e.use_lookahead:
            idxs = (self.idx + np.round(self._look / tr.ds).astype(int)) % tr.n
            look = np.tanh(e.curvature_scale * tr.curv[idxs])
        else:
            look = np.zeros(len(self._look))
        half = self.cfg.world.road_width / 2
        scalars = [car.v / e.speed_norm, self.err / math.pi, self.lat / half, car.yaw_rate / 3.0, car.steer, car.thr]
        return np.clip(np.concatenate([rays, scalars, look]), -1, 1).astype(np.float32)

    def _on_road(self) -> bool:
        return self.track.on_road(self.car.corners())


    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        options = options or {}
        e, wd = self.cfg.env, self.cfg.world
        if "difficulty" in options:
            self.difficulty = float(options["difficulty"])
        seed_t = options.get("track_seed", self.fixed_track)
        if seed_t is None:
            if self.eval_mode:
                seed_t = e.eval_seed_base + int(self.np_random.integers(1000))
            else:
                seed_t = int(self.np_random.integers(e.n_train_tracks))
        self.track = get_track(int(seed_t), self.difficulty, wd)
        tr = self.track


        if self.eval_mode or self.np_random.random() >= e.random_start_prob:
            idx, v0, lat0, err0 = 0, 0.0, 0.0, 0.0
        else:
            idx = int(self.np_random.integers(tr.n))
            v0 = float(self.np_random.uniform(0, e.random_start_speed_frac) * e.speed_norm)
            lat0 = float(self.np_random.uniform(-0.3, 0.3) * wd.road_width / 2)
            err0 = float(self.np_random.uniform(-0.15, 0.15))
        h = tr.heading[idx] + err0
        nx, ny = -math.sin(tr.heading[idx]), math.cos(tr.heading[idx])
        self.car.reset(tr.cl[idx, 0] + nx * lat0, tr.cl[idx, 1] + ny * lat0, h, v0)
        self.idx = idx
        self._update_pose()

        self.steps = 0
        self.total = self.best = 0.0
        self.stall = 0
        self.laps_done = 0
        self.lap_times = []
        self._lap_start = 0
        self.ep_return = 0.0
        self.crash_pos = None
        self.done_reason = None
        self._prev_steer_cmd = 0.0
        self._t0 = time.time()
        return self._observe(), {}

    def step(self, action):
        e, rw, wd = self.cfg.env, self.cfg.reward, self.cfg.world
        a = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        steer_cmd, thr_cmd = float(a[0]), float(a[1])
        self.car.step(steer_cmd, thr_cmd, e.dt)
        self.steps += 1

        prev = self.idx
        self._update_pose()
        L = self.track.length
        ds = float(self.track.s[self.idx] - self.track.s[prev])
        ds = (ds + L / 2) % L - L / 2
        self.total += ds

        half = wd.road_width / 2
        reward = (rw.progress * ds
                  - rw.time_penalty
                  - rw.lateral_penalty * (self.lat / half) ** 2
                  - rw.jerk_penalty * abs(steer_cmd - self._prev_steer_cmd))
        self._prev_steer_cmd = steer_cmd

        terminated = truncated = False
        if not self._on_road():
            reward -= rw.crash_penalty
            terminated, self.done_reason = True, "crashed"
            self.crash_pos = (self.car.x, self.car.y)
        else:
            if self.total >= (self.laps_done + 1) * L:
                self.lap_times.append(self.current_lap_time)
                self._lap_start = self.steps
                self.laps_done += 1
                if self.laps_done >= self.target_laps:
                    reward += rw.finish_bonus
                    terminated, self.done_reason = True, "finished"
            if self.total > self.best + 1.0:
                self.best, self.stall = self.total, 0
            else:
                self.stall += 1
            if not terminated:
                if self.stall > e.stall_steps:
                    reward -= rw.stall_penalty
                    terminated, self.done_reason = True, "stalled"
                elif self.steps >= (e.max_steps_eval if self.eval_mode else e.max_steps):
                    truncated, self.done_reason = True, "timeout"

        self.ep_return += reward
        info: dict = {}
        if terminated or truncated:
            info["episode"] = {
                "r": self.ep_return, "l": self.steps, "t": time.time() - self._t0,
                "completion": min(1.0, self.best / (self.target_laps * L)),
                "finished": float(self.done_reason == "finished"),
                "crashed": float(self.done_reason == "crashed"),
                "difficulty": self.difficulty,
            }
        obs = self._observe()
        return obs, float(reward), terminated, truncated, info


    def render(self):
        if self.render_mode is None:
            return None
        from .render import Racer, Renderer
        if self._renderer is None:
            self._renderer = Renderer(self.cfg.world, headless=(self.render_mode == "rgb_array"))
            self._racer = Racer("AI", (230, 50, 50), self)
        self._racer.record()
        self._renderer.draw(self.track, [self._racer], 0, header={"title": "Racing env"})
        self._renderer.poll()
        return self._renderer.to_array() if self.render_mode == "rgb_array" else None

    def close(self):
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
