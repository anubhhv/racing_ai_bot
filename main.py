from __future__ import annotations

import argparse
import os

from racing import runs
from racing.config import Config


USAGE = """commands:
  train      train a driver from scratch
  watch      watch the driver (--follow reloads while training)
  evolution  checkpoints racing each other
  eval       learned vs baselines on unseen tracks
  report     write runs/<name>/report.png
  drive      you vs the AI (arrow keys)
"""


def load_cfg(args, for_train: bool = False) -> Config:
    path = os.path.join(runs.run_dir(args.name), "config.json") if getattr(args, "name", None) else None
    if getattr(args, "config", None):
        return Config.load(args.config)
    if path and os.path.exists(path):
        return Config.load(path)
    return Config()


def pick_ckpt(name: str, step: int | None) -> str:
    if step is None:
        return runs.latest_path(name)
    cks = runs.list_checkpoints(name)
    if not cks:
        raise SystemExit(f"no checkpoints in {runs.ckpt_dir(name)}")
    return min(cks, key=lambda c: abs(c[0] - step))[1]


def cmd_train(a):
    from racing.train import train
    cfg = load_cfg(a) if a.resume else Config()
    t = cfg.train
    if a.steps:
        t.total_steps = a.steps
    if a.envs:
        t.n_envs = a.envs
    if a.seed is not None:
        t.seed = a.seed
    if a.no_curriculum:
        t.curriculum, t.start_difficulty = False, 1.0
    if a.blind:
        cfg.env.use_lookahead = False
    train(a.name, cfg, resume=a.resume)


def _seeds(cfg, n):
    return [cfg.env.eval_seed_base + i for i in range(n)]


def cmd_watch(a):
    from racing.arena import run_arena
    from racing.policies import ModelPolicy
    cfg = load_cfg(a)
    path = pick_ckpt(a.name, a.step)
    pol = ModelPolicy(path, name="AI")

    def subtitle():
        if a.step is not None:
            return f"checkpoint: {os.path.basename(path)}"
        s = runs.read_state(a.name)
        return f"run '{a.name}'   {s.get('timesteps', 0) / 1e6:.2f}M training steps" if s else f"run '{a.name}'"

    diff = a.difficulty if a.difficulty is not None else 1.0
    run_arena(cfg, [{"name": "AI", "policy": pol}], [a.track] if a.track is not None else _seeds(cfg, 20), diff, a.laps,
              subtitle_fn=subtitle, curve_csv=os.path.join(runs.run_dir(a.name), "progress.csv"),
              reload_every=5.0 if a.follow else 0.0, screenshot=a.screenshot, after_frames=a.after)


def cmd_evolution(a):
    from racing.arena import run_arena
    from racing.policies import ModelPolicy
    cfg = load_cfg(a)
    cks = runs.list_checkpoints(a.name)
    if len(cks) < 2:
        raise SystemExit("need at least 2 checkpoints, train first")
    import numpy as np
    pick = [cks[i] for i in np.unique(np.linspace(0, len(cks) - 1, min(a.cars, len(cks))).astype(int))]
    entries = [{"name": f"{s / 1000:.0f}k steps" if s else "untrained", "policy": ModelPolicy(p)} for s, p in pick]
    run_arena(cfg, entries, [a.track] if a.track is not None else _seeds(cfg, 20), a.difficulty if a.difficulty is not None else 1.0,
              a.laps, title="EVOLUTION RACE", subtitle_fn=lambda: f"run '{a.name}': same track, more training each",
              screenshot=a.screenshot, after_frames=a.after, focus=len(entries) - 1)


def cmd_eval(a):
    from racing.evaluate import compare
    from racing.policies import HeuristicPolicy, ModelPolicy, RandomPolicy
    cfg = load_cfg(a)
    pols = {"Random": RandomPolicy(), "Hand-coded": HeuristicPolicy(cfg),
            "PPO (learned)": ModelPolicy(pick_ckpt(a.name, a.step))}
    compare(cfg, pols, [0.0, 0.5, 1.0], a.tracks, a.laps)


def cmd_report(a):
    from racing.report import make_report
    print("saved", make_report(a.name, load_cfg(a)))


def cmd_drive(a):
    from racing.arena import HumanPolicy, run_arena
    cfg = Config()
    entries = [{"name": "You", "policy": HumanPolicy(), "color": (255, 210, 40)}]
    if a.vs:
        from racing.policies import ModelPolicy
        cfg = load_cfg(argparse.Namespace(name=a.vs, config=None))
        entries.append({"name": "AI", "policy": ModelPolicy(pick_ckpt(a.vs, None)), "color": (230, 50, 50)})
    run_arena(cfg, entries, [a.track] if a.track is not None else _seeds(cfg, 20), a.difficulty, a.laps,
              title="YOU vs AI" if a.vs else "DRIVE", auto_next=False)


def main():
    p = argparse.ArgumentParser(description=USAGE, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    t = sub.add_parser("train")
    t.add_argument("--name", default="run1")
    t.add_argument("--steps", type=int, help="total training steps (default 3,000,000)")
    t.add_argument("--envs", type=int, help="parallel environments (default 8)")
    t.add_argument("--seed", type=int)
    t.add_argument("--resume", action="store_true")
    t.add_argument("--no-curriculum", action="store_true", help="ablation: train on the hardest tracks from the start")
    t.add_argument("--blind", action="store_true", help="ablation: remove the curvature lookahead sensor")
    t.set_defaults(fn=cmd_train)

    for nm, fn in (("watch", cmd_watch), ("evolution", cmd_evolution)):
        w = sub.add_parser(nm)
        w.add_argument("--name", default="run1")
        w.add_argument("--track", type=int, help="fixed track seed")
        w.add_argument("--difficulty", type=float)
        w.add_argument("--laps", type=int, default=3)
        w.add_argument("--screenshot", help="save a PNG and exit (headless friendly)")
        w.add_argument("--after", type=int, default=240, help="frames before the screenshot")
        if nm == "watch":
            w.add_argument("--follow", action="store_true", help="reload the newest model while training runs")
            w.add_argument("--step", type=int, help="watch the checkpoint closest to this step")
        else:
            w.add_argument("--cars", type=int, default=6)
        w.set_defaults(fn=fn)

    e = sub.add_parser("eval")
    e.add_argument("--name", default="run1")
    e.add_argument("--tracks", type=int, default=10)
    e.add_argument("--laps", type=int, default=3)
    e.add_argument("--step", type=int)
    e.set_defaults(fn=cmd_eval)

    r = sub.add_parser("report")
    r.add_argument("--name", default="run1")
    r.set_defaults(fn=cmd_report)

    d = sub.add_parser("drive")
    d.add_argument("--vs", help="run name of an AI to race against")
    d.add_argument("--track", type=int)
    d.add_argument("--difficulty", type=float, default=0.7)
    d.add_argument("--laps", type=int, default=3)
    d.set_defaults(fn=cmd_drive)

    a = p.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
