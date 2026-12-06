from __future__ import annotations

import time

import numpy as np
import pygame

from .config import Config
from .env import RacingEnv
from .render import PALETTE, LearningCurve, Racer, Renderer


class HumanPolicy:
    name = "You"

    def __call__(self, obs):
        k = pygame.key.get_pressed()
        steer = float(k[pygame.K_RIGHT]) - float(k[pygame.K_LEFT])
        pedal = float(k[pygame.K_UP]) - float(k[pygame.K_DOWN])
        return np.array([steer, pedal])


def run_arena(cfg: Config, entries: list[dict], track_seeds: list[int], difficulty: float, laps: int,
              title: str = "AUTONOMOUS RACING AI", subtitle_fn=None, curve_csv: str | None = None,
              auto_next: bool = True, reload_every: float = 0.0, screenshot: str | None = None,
              after_frames: int = 240, fps: int = 30, focus: int = 0) -> None:
    renderer = Renderer(cfg.world, headless=screenshot is not None)
    curve = LearningCurve(curve_csv)
    clock = pygame.time.Clock()
    seed_i = 0
    paused = fast = False
    frame = 0
    last_reload = time.time()
    linger = 0
    marks: list[tuple[float, float]] = []

    def start(seed: int):
        racers = []
        for i, en in enumerate(entries):
            env = RacingEnv(cfg, eval_mode=True, fixed_track=seed, difficulty=difficulty, laps=laps)
            obs, _ = env.reset()
            racers.append(Racer(en["name"], en.get("color") or PALETTE[i % len(PALETTE)], env, en["policy"], obs))
        return racers

    racers = start(track_seeds[seed_i % len(track_seeds)])
    running = True
    while running:
        for ev in renderer.poll():
            if ev.type == pygame.QUIT or (ev.type == pygame.KEYDOWN and ev.key == pygame.K_ESCAPE):
                running = False
            elif ev.type == pygame.KEYDOWN:
                if ev.key == pygame.K_SPACE:
                    paused = not paused
                elif ev.key == pygame.K_f:
                    fast = not fast
                elif ev.key == pygame.K_h:
                    renderer.show_rays = not renderer.show_rays
                elif ev.key == pygame.K_TAB:
                    focus = (focus + 1) % len(racers)
                elif ev.key in (pygame.K_n, pygame.K_r):
                    if ev.key == pygame.K_n:
                        seed_i += 1
                    racers, marks, linger = start(track_seeds[seed_i % len(track_seeds)]), [], 0
        if not running:
            break

        if reload_every and time.time() - last_reload > reload_every:
            last_reload = time.time()
            for en in entries:
                if hasattr(en["policy"], "maybe_reload"):
                    en["policy"].maybe_reload()

        if not paused:
            for _ in range(4 if fast else 1):
                for r in racers:
                    if r.done:
                        continue
                    action = r.policy(r.obs)
                    r.obs, _, _, _, _ = r.env.step(action)
                    r.record()
                    if r.env.done_reason == "crashed" and r.env.crash_pos:
                        marks.append(r.env.crash_pos)
            if all(r.done for r in racers):
                linger += 1
                if auto_next and linger > 75:
                    seed_i += 1
                    racers, marks, linger = start(track_seeds[seed_i % len(track_seeds)]), [], 0
        focus = min(focus, len(racers) - 1)
        header = {"title": title, "subtitle": subtitle_fn() if subtitle_fn else ""}
        renderer.draw(racers[0].env.track, racers, focus, header, marks, curve, paused, fast)
        frame += 1
        if screenshot and frame >= after_frames:
            renderer.save(screenshot)
            print("saved", screenshot)
            break
        if not fast:
            clock.tick(fps)
    renderer.close()
