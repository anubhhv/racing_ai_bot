from __future__ import annotations

import os

import numpy as np

from . import runs
from .config import Config
from .evaluate import evaluate, summarize
from .policies import HeuristicPolicy, ModelPolicy, RandomPolicy


def _racing_line(ax, res: dict, title: str):
    track = res["track"]
    ax.imshow(np.where(track.road.T, 0.28, 1.0), cmap="gray", vmin=0, vmax=1, extent=(0, track.world.width, track.world.height, 0))
    p = np.array(res["path"])
    sc = ax.scatter(p[:, 0], p[:, 1], c=p[:, 2], cmap="turbo", s=5, vmin=0, vmax=300)
    ax.set_title(title, fontsize=9)
    ax.axis("off")
    return sc


def make_report(name: str, cfg: Config, n_tracks: int = 6, max_ckpts: int = 10) -> str:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    state = runs.read_state(name)
    seeds = [cfg.env.eval_seed_base + i for i in range(n_tracks)]
    fig = plt.figure(figsize=(16, 9))
    gs = fig.add_gridspec(2, 3)


    ax = fig.add_subplot(gs[0, 0])
    csv_path = os.path.join(runs.run_dir(name), "progress.csv")
    if os.path.exists(csv_path):
        d = np.genfromtxt(csv_path, delimiter=",", names=True)
        x = d["timesteps"] / 1e6
        ax.plot(x, d["success"], label="laps finished", color="tab:green")
        ax.plot(x, d["crash_rate"], label="crash rate", color="tab:red")
        ax.plot(x, d["difficulty"], label="track difficulty", color="tab:orange", ls="--")
        ax.set_xlabel("training steps (millions)")
        ax.set_title("Training: success rate under a rising curriculum")
        ax.legend(fontsize=8)
        ax.grid(alpha=.3)


    ax = fig.add_subplot(gs[0, 1])
    ck = runs.list_checkpoints(name)
    if len(ck) > max_ckpts:
        ck = [ck[i] for i in np.unique(np.linspace(0, len(ck) - 1, max_ckpts).astype(int))]
    xs, fin, comp = [], [], []
    print(f"evaluating {len(ck)} checkpoints on {n_tracks} held-out tracks (difficulty 1.0)...")
    for steps, path in ck:
        s = summarize(evaluate(ModelPolicy(path), cfg, seeds, 1.0, 1))
        xs.append(f"{steps / 1000:.0f}k")
        fin.append(s["finish_rate"] * 100)
        comp.append(s["completion"] * 100)
    ax.bar(np.arange(len(xs)), comp, color="tab:blue", alpha=.5, label="track completed")
    ax.plot(np.arange(len(xs)), fin, "o-", color="tab:green", label="laps finished")
    ax.set_xticks(np.arange(len(xs)))
    ax.set_xticklabels(xs, rotation=45, fontsize=8)
    ax.set_ylabel("%")
    ax.set_title("Same driver at different training checkpoints\n(unseen tracks, hardest corners)")
    ax.legend(fontsize=8)


    ax = fig.add_subplot(gs[0, 2])
    final = ModelPolicy(runs.latest_path(name), name="PPO (learned)")
    pols = {"Random": RandomPolicy(), "Hand-coded": HeuristicPolicy(cfg), "PPO (learned)": final}
    stats = {n: summarize(evaluate(p, cfg, seeds, 1.0, 2)) for n, p in pols.items()}
    names = list(stats)
    ax.bar(np.arange(3) - .2, [stats[n]["finish_rate"] * 100 for n in names], .4, label="laps finished %", color="tab:green")
    ax.bar(np.arange(3) + .2, [stats[n]["completion"] * 100 for n in names], .4, label="track completed %", color="tab:blue")
    ax.set_xticks(range(3))
    ax.set_xticklabels(names)
    ax.set_title("Held-out tracks: learned vs baselines")
    ax.legend(fontsize=8)


    sc, line_axes = None, []
    for i, (diff, seed) in enumerate([(1.0, seeds[0]), (1.0, seeds[1])]):
        res = evaluate(final, cfg, [seed], diff, 2, record=True)[0]
        lap = f"{min(res['lap_times']):.1f}s best lap" if res["lap_times"] else res["reason"]
        line_axes.append(fig.add_subplot(gs[1, i]))
        sc = _racing_line(line_axes[-1], res, f"Racing line, unseen track #{seed} ({lap})")
    if sc is not None:
        fig.colorbar(sc, ax=line_axes, location="bottom", fraction=0.04, pad=0.02, label="speed (px/s): slow in corners, fast on straights")
    ax = fig.add_subplot(gs[1, 2])
    ax.axis("off")
    st = stats["PPO (learned)"]
    ax.text(0, .9, f"Run: {name}", fontsize=13, weight="bold")
    ax.text(0, .55, f"Training steps: {state.get('timesteps', 0):,}\nFinal curriculum difficulty: {state.get('difficulty', 0):.1f}\n"
                    f"Unseen-track finish rate: {st['finish_rate'] * 100:.0f}%\nUnseen-track avg speed: {st['avg_speed']:.0f} px/s",
            fontsize=11, va="top")
    fig.suptitle("Autonomous Racing AI: PPO driver trained from scratch", fontsize=15, weight="bold")
    out = os.path.join(runs.run_dir(name), "report.png")
    fig.savefig(out, dpi=130, bbox_inches="tight")
    return out
