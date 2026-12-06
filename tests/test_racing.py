import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import numpy as np
import pytest
from stable_baselines3.common.env_checker import check_env

from racing.car import Car
from racing.config import Config
from racing.env import RacingEnv
from racing.policies import HeuristicPolicy
from racing.track import get_track

CFG = Config()


def test_env_follows_gym_api():
    check_env(RacingEnv(CFG, difficulty=0.5), warn=True)


def test_tracks_are_deterministic_and_respect_corner_limit():
    a, b = get_track(3, 1.0, CFG.world), get_track(3, 1.0, CFG.world)
    assert np.allclose(a.cl, b.cl)
    for d in (0.0, 0.5, 1.0):
        for seed in range(6):
            t = get_track(seed, d, CFG.world)
            assert t.min_radius > 40
            assert t.on_road(t.cl[:50])


def test_eval_tracks_are_held_out():
    assert CFG.env.eval_seed_base >= CFG.env.n_train_tracks


def test_friction_circle_couples_braking_and_cornering():
    car = Car(CFG.car)
    car.reset(0, 0, 0, speed=250)
    for _ in range(20):
        car.step(1.0, 0.0, 1 / 30)
    assert car.saturated and car.v < 250
    slow = Car(CFG.car)
    slow.reset(0, 0, 0, speed=60)
    for _ in range(20):
        slow.step(1.0, 0.0, 1 / 30)
    assert not slow.saturated


def test_car_brakes_and_never_reverses():
    car = Car(CFG.car)
    car.reset(0, 0, 0, speed=100)
    for _ in range(200):
        car.step(0.0, -1.0, 1 / 30)
    assert car.v == 0.0


def test_driving_into_the_grass_is_a_crash():
    env = RacingEnv(CFG, eval_mode=True, fixed_track=10000, difficulty=0.5)
    env.reset()
    for _ in range(600):
        _, r, term, trunc, info = env.step([0.0, 1.0])
        if term or trunc:
            break
    assert env.done_reason == "crashed" and r < -4 and info["episode"]["crashed"] == 1.0


def test_set_difficulty_applies_on_next_reset():
    env = RacingEnv(CFG, difficulty=0.0)
    env.reset(seed=1)
    assert env.track.difficulty == 0.0
    env.set_difficulty(1.0)
    env.reset(seed=1)
    assert env.track.difficulty == 1.0


@pytest.mark.parametrize("difficulty", [0.0, 1.0])
def test_scripted_driver_finishes_laps(difficulty):
    pol = HeuristicPolicy(CFG)
    for seed in (10000, 10001, 10002):
        env = RacingEnv(CFG, eval_mode=True, fixed_track=seed, difficulty=difficulty, laps=1)
        obs, _ = env.reset()
        done = False
        while not done:
            obs, _, term, trunc, _ = env.step(pol(obs))
            done = term or trunc
        assert env.done_reason == "finished", (seed, env.done_reason)
