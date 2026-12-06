# Autonomous Racing AI

![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![PPO](https://img.shields.io/badge/RL-PPO-green)
![CPU only](https://img.shields.io/badge/runs%20on-CPU-lightgrey)

A race-car driver trained **from scratch** with reinforcement learning. At step 0 it crashes within
seconds. Nobody tells it what a corner is, where to brake, or how much grip the tyres have. It learns
all of that from reward alone, then drives **race tracks it has never seen**.

## Demo

The trained driver on three different procedurally generated tracks. Yellow lines are the distance
sensors. The dotted trail is the racing line coloured by speed: slow in the corners, fast on the
straights.

<img width="979" height="629" alt="image" src="https://github.com/user-attachments/assets/8d388ad5-d6df-4b86-a240-14024412ea5e" />
<img width="979" height="629" alt="image" src="https://github.com/user-attachments/assets/daded3c4-e8fb-4012-a5e8-c8c6802c13d9" />
<img width="979" height="629" alt="image" src="https://github.com/user-attachments/assets/29547db7-76e9-4f13-961d-97f819daf778" />


## Features

- **Real driving physics.** Tyres have a friction circle, so braking, accelerating and cornering share
  one grip budget. "Brake before the corner, accelerate out" is something the agent discovers, not a
  scripted rule.
- **Procedural tracks.** Seeded, validated, with adjustable difficulty (tightest corner from 140 px
  down to 46 px).
- **Automatic curriculum.** Training starts on gentle tracks and makes them harder once the driver copes.
- **Honest evaluation.** Training and evaluation tracks never overlap. The learned driver is compared
  against a random driver and a hand-coded controller.
- **Live visualisation.** Sensor rays, a speed-coloured racing line, telemetry charts, tyre-grip meter
  and a learning curve, all in the viewer.
- **Evolution race.** Checkpoints from 0 steps up to the latest race each other on the same track.
- **Play against it.** Drive with the arrow keys against the trained AI.
- **Runs on CPU.** No GPU needed.

## Quick start

```bash
git clone https://github.com/anubhhv/autonomous-racing-ai.git
cd autonomous-racing-ai
python -m venv venv
source venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
python -m pytest -q tests
```

Train (headless and fast):

```bash
python main.py train --name run1
```

Watch it improve live, from a second terminal in the same folder:

```bash
source venv/bin/activate
python main.py watch --name run1 --follow
```

> On Python 3.14 use `pygame-ce` (already in `requirements.txt`). The original `pygame` has no
> build for it.

## Commands

| Command | What it does |
|---|---|
| `train --name run1 [--resume] [--steps N] [--envs N]` | Train with parallel environments and a curriculum |
| `watch --name run1 [--follow] [--step N] [--track S]` | Watch the driver on unseen tracks. `--follow` reloads the newest model while training runs |
| `evolution --name run1` | Checkpoints from untrained to latest, racing on one track |
| `eval --name run1` | Learned vs random vs hand-coded on held-out tracks |
| `report --name run1` | Writes `runs/run1/report.png` |
| `drive --vs run1` | You (arrow keys) against the AI |

Training options: `--no-curriculum` (train on the hardest tracks from the start) and `--blind`
(remove the corner lookahead sensor). Both are ablations.

Viewer keys: `SPACE` pause, `F` fast-forward, `N` next track, `R` retry, `TAB` switch car,
`H` toggle sensors, `ESC` quit.

Training saves on `Ctrl+C`. Continue with `python main.py train --name run1 --resume`.

## How it works

**Observation (20 values):** 9 distance rays, speed, heading error, lateral offset, yaw rate, steering
and pedal state, and 5 curvature lookahead values.

**Action (2 values):** steering and pedal (positive is gas, negative is brake). Both are rate-limited
actuators, which prevents bang-bang control.

**Reward:** forward progress along the track centreline, minus a time penalty, lateral deviation and
steering jerk, plus a crash penalty and a finish bonus. Progress is measured along the track, so
driving in circles earns nothing.

**Algorithm:** PPO (Stable-Baselines3), 8 parallel environments, linear learning-rate decay,
2x128 policy and value networks.

**Curriculum:** the trainer raises track difficulty by 0.1 whenever the recent success rate passes 70%.

**Generalisation:** 64 training tracks, evaluated on separate held-out seeds. Training also starts
from random positions and speeds, so every kind of corner appears early.

## Project layout

```
main.py                CLI entry point
racing/
  config.py            all parameters (saved as JSON with each run)
  track.py             procedural track generation
  car.py               vehicle dynamics with friction circle
  env.py               Gymnasium environment: sensors, reward, termination
  train.py             PPO training, curriculum, checkpoints, logging
  policies.py          PPO wrapper, hand-coded baseline, random baseline
  evaluate.py          held-out evaluation and baseline comparison
  report.py            matplotlib report generator
  render.py, arena.py  pygame renderer and interactive viewer
  runs.py              run-directory helpers
tests/test_racing.py   physics, track, environment and regression tests
```

Each run writes to `runs/<name>/`: `config.json`, `progress.csv`, `latest.zip`, `checkpoints/`, and
`report.png` once you generate it. Run `tensorboard --logdir runs` if you installed tensorboard.

## Results

A sample run (about 0.9M steps, single CPU core, roughly 15 minutes). Held-out tracks, hardest
corners, 2 laps each:

| Driver | Laps finished | Best lap | Avg speed |
|---|---|---|---|
| Random | 0% | n/a | 19 |
| Hand-coded controller | 100% | 9.7 s | 216 |
| PPO (learned) | 88% | 8.2 s | 241 |

The learned driver is faster than the hand-coded controller, which has the grip and braking limits
built in, but it is less reliable at this point in training. Longer training narrows that gap. Your
numbers will vary with seed and training length. Run `python main.py eval --name run1` to produce
your own.

## Ideas to extend

- Other cars on track and overtaking
- Tyre wear and fuel load
- Camera or CNN observations instead of rays
- SAC or TD3 comparison against PPO
- Wet-track domain randomisation (varying grip)
- Imitation-learning warm start

## Author

**Anubhav**, [@anubhhv](https://github.com/anubhhv)
