from __future__ import annotations

import numpy as np

from .config import Config
from .env import RacingEnv


def run_episode(policy, cfg: Config, seed: int, difficulty: float, laps: int, record: bool = False) -> dict:
    env = RacingEnv(cfg, eval_mode=True, fixed_track=seed, difficulty=difficulty, laps=laps)
    obs, _ = env.reset()
    path, speeds, done = [], [], False
    while not done:
        obs, _, term, trunc, _ = env.step(policy(obs))
        done = term or trunc
        speeds.append(env.car.v)
        if record:
            path.append((env.car.x, env.car.y, env.car.v))
    return {
        "seed": seed, "reason": env.done_reason, "finished": env.done_reason == "finished",
        "completion": env.progress_frac, "lap_times": list(env.lap_times),
        "avg_speed": float(np.mean(speeds)), "top_speed": float(np.max(speeds)),
        "min_radius": env.track.min_radius, "path": path, "track": env.track,
    }


def evaluate(policy, cfg: Config, seeds, difficulty: float, laps: int, record: bool = False) -> list[dict]:
    return [run_episode(policy, cfg, s, difficulty, laps, record) for s in seeds]


def summarize(results: list[dict]) -> dict:
    fin = [r for r in results if r["finished"]]
    best = [min(r["lap_times"]) for r in fin if r["lap_times"]]
    return {
        "finish_rate": float(np.mean([r["finished"] for r in results])),
        "completion": float(np.mean([r["completion"] for r in results])),
        "best_lap": float(np.mean(best)) if best else float("nan"),
        "avg_speed": float(np.mean([r["avg_speed"] for r in results])),
    }


def compare(cfg: Config, policies: dict, difficulties, n_tracks: int, laps: int) -> dict:
    seeds = [cfg.env.eval_seed_base + i for i in range(n_tracks)]
    table = {}
    print(f"\nHeld-out tracks: {n_tracks} unseen tracks x {laps} laps each, deterministic policies\n")
    for d in difficulties:
        print(f"difficulty {d:.1f}")
        print(f"  {'driver':<14}{'finished':>10}{'progress':>10}{'best lap':>11}{'avg speed':>11}")
        for name, pol in policies.items():
            s = summarize(evaluate(pol, cfg, seeds, d, laps))
            table[(name, d)] = s
            lap = f"{s['best_lap']:.1f}s" if s["best_lap"] == s["best_lap"] else "-"
            print(f"  {name:<14}{s['finish_rate'] * 100:>9.0f}%{s['completion'] * 100:>9.0f}%{lap:>11}{s['avg_speed']:>11.0f}")
        print()
    return table
