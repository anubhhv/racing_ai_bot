from __future__ import annotations

import os

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

from collections import OrderedDict

import numpy as np
import pygame

from .config import WorldConfig

MIN_RADIUS_EASY = 140.0
MIN_RADIUS_HARD = 46.0


def wrap_angle(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def _resample(pts: np.ndarray, spacing: float):
    closed = np.vstack([pts, pts[:1]])
    seg = np.linalg.norm(np.diff(closed, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    length = s[-1]
    n = int(round(length / spacing))
    t = np.linspace(0, length, n, endpoint=False)
    out = np.stack([np.interp(t, s, closed[:, 0]), np.interp(t, s, closed[:, 1])], axis=1)
    return out, float(length)


def _headings_and_curvature(cl: np.ndarray, length: float):
    n = len(cl)
    ds = length / n
    tan = np.roll(cl, -1, axis=0) - np.roll(cl, 1, axis=0)
    heading = np.arctan2(tan[:, 1], tan[:, 0])
    d = wrap_angle(np.roll(heading, -1) - np.roll(heading, 1)) / (2 * ds)
    k = 9
    pad = np.concatenate([d[-k:], d, d[:k]])
    curv = np.convolve(pad, np.ones(k) / k, mode="same")[k:-k]
    return heading, curv


def _valid(cl, length, road_width, min_radius) -> bool:
    _, curv = _headings_and_curvature(cl, length)
    if 1.0 / max(np.abs(curv).max(), 1e-9) < min_radius:
        return False
    step = max(1, len(cl) // 250)
    sub = cl[::step]
    s_sub = np.arange(len(cl))[::step] * (length / len(cl))
    dist = np.linalg.norm(sub[:, None] - sub[None], axis=2)
    arc = np.abs(s_sub[:, None] - s_sub[None])
    arc = np.minimum(arc, length - arc)

    return not ((arc > 4 * road_width) & (dist < 1.6 * road_width)).any()


def _build_centerline(seed: int, difficulty: float, world: WorldConfig):
    rng = np.random.default_rng(seed)
    ks = np.arange(2, 8)
    phases = rng.uniform(0, 2 * np.pi, len(ks))
    weights = rng.uniform(0.4, 1.0, len(ks)) / ks ** 0.6
    theta = np.linspace(0, 2 * np.pi, 3000, endpoint=False)
    min_radius = MIN_RADIUS_EASY + (MIN_RADIUS_HARD - MIN_RADIUS_EASY) * difficulty
    amp = 0.05 + 0.40 * difficulty
    reverse = rng.random() < 0.5

    for _ in range(80):
        r = 1 + amp * (weights[None] * np.sin(ks[None] * theta[:, None] + phases[None])).sum(1)
        if r.min() > 0.35:
            x, y = r * np.cos(theta), r * np.sin(theta)
            x = (x - x.min()) / (x.max() - x.min())
            y = (y - y.min()) / (y.max() - y.min())
            pts = np.stack([
                world.margin + x * (world.width - 2 * world.margin),
                world.margin + y * (world.height - 2 * world.margin),
            ], axis=1)
            cl, length = _resample(pts, world.spacing)
            if _valid(cl, length, world.road_width, min_radius):
                return (cl[::-1].copy() if reverse else cl), length
        amp *= 0.93

    t = np.linspace(0, 2 * np.pi, 600, endpoint=False)
    pts = np.stack([world.width / 2 + (world.width / 2 - world.margin) * np.cos(t),
                    world.height / 2 + (world.height / 2 - world.margin) * np.sin(t)], axis=1)
    return _resample(pts, world.spacing)


class Track:
    def __init__(self, seed: int, difficulty: float, world: WorldConfig):
        self.seed, self.difficulty, self.world = seed, float(difficulty), world
        self.cl, self.length = _build_centerline(seed, difficulty, world)
        self.n = len(self.cl)
        self.ds = self.length / self.n
        self.s = np.arange(self.n) * self.ds
        self.heading, self.curv = _headings_and_curvature(self.cl, self.length)
        self.road = self._road_mask()
        self._surface = None

    @property
    def min_radius(self) -> float:
        return float(1.0 / max(np.abs(self.curv).max(), 1e-9))

    def _road_mask(self) -> np.ndarray:
        w = self.world
        surf = pygame.Surface((w.width, w.height))
        surf.fill((0, 0, 0))
        r = int(w.road_width / 2)
        for p in self.cl:
            pygame.draw.circle(surf, (255, 255, 255), (int(p[0]), int(p[1])), r)
        return pygame.surfarray.array3d(surf)[:, :, 0] > 127

    def on_road(self, pts: np.ndarray) -> bool:
        xs, ys = pts[:, 0].astype(int), pts[:, 1].astype(int)
        if (xs < 0).any() or (ys < 0).any() or (xs >= self.world.width).any() or (ys >= self.world.height).any():
            return False
        return bool(self.road[xs, ys].all())

    def locate(self, hint: int, x: float, y: float, window: int = 30):
        w = (hint + np.arange(-window, window + 1)) % self.n
        d2 = ((self.cl[w] - (x, y)) ** 2).sum(1)
        k = int(d2.argmin())
        idx = int(w[k])
        h = self.heading[idx]
        lat = np.cos(h) * (y - self.cl[idx, 1]) - np.sin(h) * (x - self.cl[idx, 0])
        return idx, float(lat)


    def surface(self) -> pygame.Surface:
        if self._surface is None:
            self._surface = self._draw_surface()
        return self._surface

    def _draw_surface(self) -> pygame.Surface:
        w, cl = self.world, self.cl
        surf = pygame.Surface((w.width, w.height))
        surf.fill((34, 108, 46))
        rng = np.random.RandomState(self.seed)
        for _ in range(260):
            pygame.draw.circle(surf, (30, 98, 40), (int(rng.randint(0, w.width)), int(rng.randint(0, w.height))),
                               int(rng.randint(6, 22)))
        r = int(w.road_width / 2)
        for i, p in enumerate(cl[::3]):
            col = (205, 32, 32) if (i // 4) % 2 == 0 else (240, 240, 240)
            pygame.draw.circle(surf, col, (int(p[0]), int(p[1])), r + 7)
        for p in cl[::2]:
            pygame.draw.circle(surf, (58, 58, 64), (int(p[0]), int(p[1])), r)
        for i in range(0, self.n, 18):
            pygame.draw.line(surf, (190, 190, 190), cl[i], cl[(i + 6) % self.n], 2)
        h = self.heading[0]
        d = np.array([np.cos(h), np.sin(h)])
        nrm = np.array([-d[1], d[0]])
        for k in range(-int(r // 7), int(r // 7)):
            for j in range(2):
                col = (255, 255, 255) if (k + j) % 2 == 0 else (0, 0, 0)
                a = cl[0] + nrm * k * 7 + d * (j * 7 - 7)
                pygame.draw.rect(surf, col, pygame.Rect(int(a[0]) - 3, int(a[1]) - 3, 7, 7))
        return surf


_CACHE: "OrderedDict[tuple, Track]" = OrderedDict()


def get_track(seed: int, difficulty: float, world: WorldConfig, capacity: int = 48) -> Track:
    key = (int(seed), round(float(difficulty), 3), world.width, world.height, world.road_width, world.margin)
    if key in _CACHE:
        _CACHE.move_to_end(key)
        return _CACHE[key]
    track = Track(int(seed), difficulty, world)
    _CACHE[key] = track
    if len(_CACHE) > capacity:
        _CACHE.popitem(last=False)
    return track
