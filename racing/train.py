from __future__ import annotations

import csv
import importlib.util
import multiprocessing as mp
import os
import signal
import time

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

from .config import Config
from .env import RacingEnv
from . import runs


def make_env_fn(cfg: Config, difficulty: float):
    def _init():
        if mp.current_process().name != "MainProcess":


            signal.signal(signal.SIGINT, signal.SIG_IGN)
        return RacingEnv(cfg, difficulty=difficulty)
    return _init


class TrainingCallback(BaseCallback):

    FIELDS = ["timesteps", "time", "fps", "difficulty", "ep_return", "completion", "success", "crash_rate", "ep_len"]

    def __init__(self, name: str, cfg: Config, difficulty: float):
        super().__init__()
        self.name, self.cfg, self.difficulty = name, cfg, difficulty
        self.next_save = 0
        self.last_promo_step = 0
        self.t_start = time.time()
        self.t_last_print = 0.0
        self.last_steps, self.last_time = 0, time.time()
        self.csv_path = os.path.join(runs.run_dir(name), "progress.csv")

    def _on_training_start(self) -> None:
        new = not os.path.exists(self.csv_path)
        self.f = open(self.csv_path, "a", newline="")
        self.writer = csv.writer(self.f)
        if new:
            self.writer.writerow(self.FIELDS)
        self.next_save = self._next_save(self.num_timesteps)
        self.last_promo_step = self.num_timesteps
        self.training_env.env_method("set_difficulty", self.difficulty)

    def _on_step(self) -> bool:
        if self.num_timesteps >= self.next_save:
            self._checkpoint(self.num_timesteps)
            self.next_save = self._next_save(self.num_timesteps)
        return True

    def _next_save(self, steps: int) -> int:
        for s in (10_000, 25_000, 50_000, 75_000):
            if s > steps:
                return s
        every = self.cfg.train.save_every
        return (steps // every + 1) * every

    def _checkpoint(self, steps: int) -> None:
        path = os.path.join(runs.ckpt_dir(self.name), f"step_{steps:09d}.zip")
        self.model.save(path[:-4])
        runs.atomic_save(self.model, runs.latest_path(self.name))

    def _on_rollout_end(self) -> None:
        tc = self.cfg.train
        buf = list(self.model.ep_info_buffer)
        now = time.time()
        fps = (self.num_timesteps - self.last_steps) / max(now - self.last_time, 1e-6)
        self.last_steps, self.last_time = self.num_timesteps, now
        if buf:
            m = lambda k: float(np.mean([e[k] for e in buf]))
            stats = dict(ep_return=m("r"), completion=m("completion"), success=m("finished"),
                         crash_rate=m("crashed"), ep_len=m("l"))
            self.writer.writerow([self.num_timesteps, f"{now - self.t_start:.0f}", f"{fps:.0f}", f"{self.difficulty:.2f}"]
                                 + [f"{stats[k]:.4f}" for k in self.FIELDS[4:]])
            self.f.flush()
            for k, v in stats.items():
                self.logger.record(f"track/{k}", v)
            self.logger.record("track/difficulty", self.difficulty)
            if now - self.t_last_print > 8:
                self.t_last_print = now
                print(f"{self.num_timesteps / 1e6:6.3f}M steps | diff {self.difficulty:.1f} | return {stats['ep_return']:7.1f}"
                      f" | completion {stats['completion'] * 100:3.0f}% | laps finished {stats['success'] * 100:3.0f}%"
                      f" | crashes {stats['crash_rate'] * 100:3.0f}% | {fps:5.0f} steps/s", flush=True)

            if (tc.curriculum and self.difficulty < 1.0 and len(buf) >= tc.promote_min_episodes
                    and stats["success"] >= tc.promote_success
                    and self.num_timesteps - self.last_promo_step >= tc.promote_min_steps):
                self.difficulty = round(min(1.0, self.difficulty + tc.difficulty_step), 3)
                self.training_env.env_method("set_difficulty", self.difficulty)
                self.model.ep_info_buffer.clear()
                self.last_promo_step = self.num_timesteps
                print(f"  >> promoted: track difficulty -> {self.difficulty:.1f}", flush=True)
        runs.write_state(self.name, {"timesteps": self.num_timesteps, "difficulty": self.difficulty})

    def _on_training_end(self) -> None:
        self.f.close()


def train(name: str, cfg: Config, resume: bool = False) -> None:
    tc = cfg.train
    os.makedirs(runs.ckpt_dir(name), exist_ok=True)
    torch.set_num_threads(tc.torch_threads)
    state = runs.read_state(name) if resume else {}
    difficulty = state.get("difficulty", tc.start_difficulty)
    cfg.save(os.path.join(runs.run_dir(name), "config.json"))

    fns = [make_env_fn(cfg, difficulty) for _ in range(tc.n_envs)]
    venv = SubprocVecEnv(fns) if tc.n_envs > 1 else DummyVecEnv(fns)
    lr = lambda progress: tc.lr_end + (tc.lr_start - tc.lr_end) * progress
    tb = os.path.join(runs.run_dir(name), "tb") if importlib.util.find_spec("tensorboard") else None

    if resume and os.path.exists(runs.latest_path(name)):
        model = PPO.load(runs.latest_path(name), env=venv, device="cpu",
                         custom_objects={"learning_rate": lr, "lr_schedule": lr})
        print(f"resumed from {model.num_timesteps:,} steps at difficulty {difficulty:.1f}")
    else:
        model = PPO("MlpPolicy", venv, device="cpu", seed=tc.seed, verbose=0, tensorboard_log=tb,
                    n_steps=tc.n_steps, batch_size=tc.batch_size, n_epochs=tc.n_epochs, learning_rate=lr,
                    gamma=tc.gamma, gae_lambda=tc.gae_lambda, clip_range=tc.clip_range, ent_coef=tc.ent_coef,
                    stats_window_size=200,
                    policy_kwargs=dict(net_arch=dict(pi=[tc.net_width] * 2, vf=[tc.net_width] * 2),
                                       log_std_init=tc.log_std_init))

        model.save(os.path.join(runs.ckpt_dir(name), "step_000000000"))
        runs.atomic_save(model, runs.latest_path(name))

    remaining = tc.total_steps - model.num_timesteps
    if remaining <= 0:
        print("already trained for the requested number of steps (use --steps to extend)")
        venv.close()
        return
    print(f"training '{name}': {tc.n_envs} envs, {remaining:,} steps to go. Ctrl+C stops and saves.")
    cb = TrainingCallback(name, cfg, difficulty)
    try:
        model.learn(total_timesteps=remaining, callback=cb, reset_num_timesteps=False, tb_log_name="ppo")
    except KeyboardInterrupt:
        print("\ninterrupted, saving...")
    finally:
        steps = model.num_timesteps
        model.save(os.path.join(runs.ckpt_dir(name), f"step_{steps:09d}"))
        runs.atomic_save(model, runs.latest_path(name))
        runs.write_state(name, {"timesteps": steps, "difficulty": cb.difficulty})
        try:
            venv.close()
        except (BrokenPipeError, EOFError, OSError):
            pass
        print(f"saved {runs.latest_path(name)} at {steps:,} steps")
