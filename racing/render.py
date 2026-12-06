from __future__ import annotations

import colorsys
import csv
import math
import os
import time
from collections import deque
from dataclasses import dataclass, field

import numpy as np

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
import pygame

SIDEBAR = 330
BG = (18, 20, 26)
PANEL = (28, 31, 40)
TXT = (230, 232, 238)
DIM = (140, 146, 160)
GREEN, RED, BLUE, YELLOW, ORANGE = (70, 205, 110), (230, 70, 70), (90, 160, 255), (255, 220, 90), (255, 150, 60)

PALETTE = [(230, 50, 50), (70, 170, 255), (255, 200, 40), (80, 220, 120), (200, 110, 255), (255, 140, 40)]


def fmt_time(t: float | None) -> str:
    if t is None:
        return "--:--.-"
    return f"{int(t // 60)}:{t % 60:04.1f}"


def speed_color(v: float, vmax: float = 290.0):
    h = max(0.0, min(1.0, v / vmax))
    r, g, b = colorsys.hsv_to_rgb(0.62 - 0.62 * h, 0.85, 1.0)
    return int(r * 255), int(g * 255), int(b * 255)


@dataclass
class Racer:
    name: str
    color: tuple
    env: object
    policy: object = None
    obs: object = None
    label: str = ""
    tele_v: deque = field(default_factory=lambda: deque(maxlen=240))
    tele_p: deque = field(default_factory=lambda: deque(maxlen=240))
    tele_s: deque = field(default_factory=lambda: deque(maxlen=240))
    trail: deque = field(default_factory=lambda: deque(maxlen=600))
    top_speed: float = 0.0

    def record(self) -> None:
        car = self.env.car
        self.tele_v.append(car.v)
        self.tele_p.append(car.thr)
        self.tele_s.append(car.steer)
        self.trail.append((car.x, car.y, car.v))
        self.top_speed = max(self.top_speed, car.v)

    @property
    def done(self) -> bool:
        return self.env.done_reason is not None

    def status(self) -> tuple[str, tuple]:
        e = self.env
        r = e.done_reason
        if r == "finished":
            return f"FINISHED {fmt_time(sum(e.lap_times))}", GREEN
        if r == "crashed":
            return f"CRASHED at {e.progress_frac * 100:.0f}%", RED
        if r == "stalled":
            return f"STALLED at {e.progress_frac * 100:.0f}%", ORANGE
        if r == "timeout":
            return "TIMEOUT", ORANGE
        return f"RACING {e.progress_frac * 100:.0f}%", TXT


class LearningCurve:

    def __init__(self, path: str | None):
        self.path, self.t, self.cols = path, 0.0, None

    def refresh(self) -> None:
        if not self.path or time.time() - self.t < 5 or not os.path.exists(self.path):
            return
        self.t = time.time()
        try:
            with open(self.path) as f:
                rows = list(csv.DictReader(f))
            if rows:
                self.cols = {k: np.array([float(r[k]) for r in rows]) for k in rows[0]}
        except Exception:
            pass


class Renderer:
    def __init__(self, world, headless: bool = False, caption: str = "Autonomous Racing AI"):
        if headless:
            os.environ["SDL_VIDEODRIVER"] = "dummy"
        pygame.display.init()
        pygame.font.init()
        self.w, self.h = world.width, world.height
        self.screen = pygame.display.set_mode((self.w + SIDEBAR, self.h))
        pygame.display.set_caption(caption)
        self.f_title = pygame.font.Font(None, 30)
        self.f_big = pygame.font.Font(None, 26)
        self.f = pygame.font.Font(None, 21)
        self.f_s = pygame.font.Font(None, 18)
        self._bg_cache: dict = {}
        self.show_rays = True


    def poll(self) -> list:
        return pygame.event.get()

    def close(self) -> None:
        pygame.display.quit()

    def to_array(self) -> np.ndarray:
        return np.transpose(pygame.surfarray.array3d(self.screen), (1, 0, 2)).copy()

    def save(self, path: str) -> None:
        pygame.image.save(self.screen, path)


    def text(self, s, x, y, font=None, color=TXT):
        self.screen.blit((font or self.f).render(str(s), True, color), (x, y))

    def bar(self, x, y, w, h, frac, color, label="", value="", center=False):
        pygame.draw.rect(self.screen, (45, 49, 62), (x, y, w, h), border_radius=3)
        frac = max(-1.0, min(1.0, frac))
        if center:
            mid = x + w // 2
            bw = int(abs(frac) * w / 2)
            pygame.draw.rect(self.screen, color, (mid if frac >= 0 else mid - bw, y, bw, h), border_radius=3)
            pygame.draw.line(self.screen, DIM, (mid, y), (mid, y + h), 1)
        else:
            pygame.draw.rect(self.screen, color, (x, y, int(max(0, frac) * w), h), border_radius=3)
        if label:
            self.text(label, x + 6, y + 1, self.f_s, TXT)
        if value:
            surf = self.f_s.render(value, True, TXT)
            self.screen.blit(surf, (x + w - surf.get_width() - 6, y + 1))

    def chart(self, rect, series, lo, hi, title):
        x, y, w, h = rect
        pygame.draw.rect(self.screen, (22, 24, 31), rect, border_radius=3)
        self.text(title, x + 5, y + 2, self.f_s, DIM)
        if lo < 0 < hi:
            zy = y + h - (0 - lo) / (hi - lo) * h
            pygame.draw.line(self.screen, (60, 64, 78), (x, zy), (x + w, zy), 1)
        for vals, color, n_max in series:
            if len(vals) < 2:
                continue
            arr = np.asarray(vals, dtype=float)
            xs = x + np.linspace(w - w * len(arr) / n_max, w, len(arr))
            ys = y + h - (np.clip(arr, lo, hi) - lo) / (hi - lo) * (h - 2) - 1
            pygame.draw.lines(self.screen, color, False, list(zip(xs, ys)), 2)


    def _track_surface(self, track):
        key = id(track)
        if key not in self._bg_cache:
            if len(self._bg_cache) > 6:
                self._bg_cache.clear()
            self._bg_cache[key] = track.surface().convert()
        return self._bg_cache[key]

    def _draw_car(self, r: Racer, focus: bool):
        car, env = r.env.car, r.env
        crashed = env.done_reason == "crashed"
        color = tuple(int(c * 0.45) for c in r.color) if r.done else r.color
        poly = car.corners()
        pygame.draw.polygon(self.screen, color, poly)
        c, s = math.cos(car.heading), math.sin(car.heading)
        wind = [(2, -4), (2, 4), (7, 3), (7, -3)]
        pygame.draw.polygon(self.screen, (150, 215, 255), [(car.x + c * a - s * b, car.y + s * a + c * b) for a, b in wind])
        pygame.draw.polygon(self.screen, (255, 255, 255) if focus else (20, 20, 20), poly, 1)
        if car.thr < -0.15 and not r.done:
            for sy in (-4, 4):
                bx, by = car.x + c * -12 - s * sy, car.y + s * -12 + c * sy
                pygame.draw.circle(self.screen, (255, 40, 40), (int(bx), int(by)), 3)
        if crashed:
            x, y = int(car.x), int(car.y)
            pygame.draw.line(self.screen, (255, 70, 70), (x - 9, y - 9), (x + 9, y + 9), 3)
            pygame.draw.line(self.screen, (255, 70, 70), (x - 9, y + 9), (x + 9, y - 9), 3)

    def draw(self, track, racers: list, focus: int, header: dict | None = None, crash_marks=None,
             curve: LearningCurve | None = None, paused: bool = False, fast: bool = False):
        header = header or {}
        scr = self.screen
        scr.fill(BG)
        scr.blit(self._track_surface(track), (0, 0))
        for x, y in (crash_marks or [])[-60:]:
            pygame.draw.line(scr, (255, 80, 80), (x - 5, y - 5), (x + 5, y + 5), 2)
            pygame.draw.line(scr, (255, 80, 80), (x - 5, y + 5), (x + 5, y - 5), 2)
        foc = racers[focus]
        for r in racers:
            if len(r.trail) > 1 and (r is foc or len(racers) == 1):
                for x, y, v in list(r.trail)[::3]:
                    pygame.draw.circle(scr, speed_color(v), (int(x), int(y)), 2)
        if self.show_rays and not foc.done:
            car = foc.env.car
            for a, d in zip(car.heading + foc.env._ray_ang, foc.env.last_rays):
                pygame.draw.line(scr, (255, 230, 90), (car.x, car.y), (car.x + math.cos(a) * d, car.y + math.sin(a) * d), 1)
        for r in racers:
            if r is not foc:
                self._draw_car(r, False)
        self._draw_car(foc, True)
        if paused:
            self.text("PAUSED", 14, 12, self.f_title, YELLOW)
        elif fast:
            self.text("FAST-FORWARD", 14, 12, self.f_title, ORANGE)
        self._sidebar(track, racers, foc, header, curve)
        pygame.display.flip()


    def _sidebar(self, track, racers, foc: Racer, header: dict, curve):
        scr, X, W = self.screen, self.w, SIDEBAR
        pygame.draw.rect(scr, PANEL, (X, 0, W, self.h))
        px, pw = X + 14, W - 28
        e, car = foc.env, foc.env.car
        self.text(header.get("title", "AUTONOMOUS RACING AI"), px, 10, self.f_title)
        if header.get("subtitle"):
            self.text(header["subtitle"], px, 36, self.f_s, DIM)
        self.text(f"Track #{track.seed}   difficulty {track.difficulty:.1f}   tightest corner {track.min_radius:.0f}px",
                  px, 54, self.f_s, DIM)

        best = min(e.lap_times) if e.lap_times else None
        last = e.lap_times[-1] if e.lap_times else None
        self.text(f"LAP {min(e.laps_done + 1, e.target_laps)}/{e.target_laps}", px, 76, self.f_big)
        self.text(fmt_time(e.current_lap_time if not foc.done else last), px + 100, 76, self.f_big, YELLOW)
        self.text(f"last {fmt_time(last)}", px, 100, self.f, DIM)
        self.text(f"best {fmt_time(best)}", px + 120, 100, self.f, DIM)

        y = 128
        vmax = e.cfg.env.speed_norm
        self.bar(px, y, pw, 20, car.v / vmax, BLUE, "SPEED", f"{car.v:3.0f}")
        thr = car.thr
        self.bar(px, y + 26, pw, 20, thr, GREEN if thr >= 0 else RED, "GAS / BRAKE", f"{thr:+.2f}", center=True)
        self.bar(px, y + 52, pw, 20, car.steer, YELLOW, "STEERING", f"{car.steer:+.2f}", center=True)
        g = car.grip_usage
        self.bar(px, y + 78, pw, 20, min(g, 1.0), RED if car.saturated else ORANGE if g > 0.85 else GREEN, "TYRE GRIP",
                 "SLIDING" if car.saturated else f"{g * 100:3.0f}%")

        y = 238
        n = foc.tele_v.maxlen
        self.chart((px, y, pw, 54), [(foc.tele_v, BLUE, n)], 0, vmax, "speed")
        self.chart((px, y + 58, pw, 44), [(foc.tele_p, GREEN, n)], -1, 1, "gas / brake")
        self.chart((px, y + 106, pw, 44), [(foc.tele_s, YELLOW, n)], -1, 1, "steering")

        y = 400
        if curve is not None:
            curve.refresh()
        if curve is not None and curve.cols is not None and len(curve.cols["timesteps"]) > 1:
            c = curve.cols
            steps = c["timesteps"]
            pygame.draw.rect(scr, (22, 24, 31), (px, y, pw, 78), border_radius=3)
            self.text(f"LEARNING CURVE  ({steps[-1] / 1e6:.2f}M steps)", px + 5, y + 2, self.f_s, DIM)
            xs = px + (steps - steps[0]) / max(steps[-1] - steps[0], 1) * (pw - 4) + 2
            for key, col in (("success", GREEN), ("difficulty", ORANGE), ("completion", BLUE)):
                ys = y + 76 - np.clip(c[key], 0, 1) * 58
                pygame.draw.lines(scr, col, False, list(zip(xs, ys)), 2)
            self.text("success", px + 5, y + 62, self.f_s, GREEN)
            self.text("difficulty", px + 62, y + 62, self.f_s, ORANGE)
            self.text("completion", px + 130, y + 62, self.f_s, BLUE)
            y += 84

        y = max(y, 400) if curve is None or curve.cols is None else y
        if len(racers) > 1:
            self.text("LEADERBOARD", px, y, self.f_s, DIM)
            y += 16
            for r in racers:
                pygame.draw.rect(scr, r.color, (px, y + 2, 10, 10))
                name = ("> " if r is foc else "") + r.name
                self.text(name, px + 16, y, self.f_s, TXT)
                st, col = r.status()
                self.text(st, px + 128, y, self.f_s, col)
                y += 17
        else:
            st, col = foc.status()
            self.text(st, px, y, self.f_big, col)
        self.text(header.get("help", "SPACE pause  F fast  N next track  R retry"), px, self.h - 34, self.f_s, DIM)
        self.text("TAB focus  H rays  ESC quit", px, self.h - 18, self.f_s, DIM)
