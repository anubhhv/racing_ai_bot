from __future__ import annotations

import glob
import json
import os

RUNS_ROOT = "runs"


def run_dir(name: str) -> str:
    return os.path.join(RUNS_ROOT, name)


def ckpt_dir(name: str) -> str:
    return os.path.join(run_dir(name), "checkpoints")


def latest_path(name: str) -> str:
    return os.path.join(run_dir(name), "latest.zip")


def list_checkpoints(name: str) -> list[tuple[int, str]]:
    out = []
    for p in sorted(glob.glob(os.path.join(ckpt_dir(name), "step_*.zip"))):
        out.append((int(os.path.basename(p)[5:-4]), p))
    return out


def read_state(name: str) -> dict:
    try:
        with open(os.path.join(run_dir(name), "state.json")) as f:
            return json.load(f)
    except Exception:
        return {}


def write_state(name: str, state: dict) -> None:
    tmp = os.path.join(run_dir(name), "state.tmp")
    with open(tmp, "w") as f:
        json.dump(state, f)
    os.replace(tmp, os.path.join(run_dir(name), "state.json"))


def atomic_save(model, path: str) -> None:
    tmp = path[:-4] + "_tmp"
    model.save(tmp)
    os.replace(tmp + ".zip", path)
