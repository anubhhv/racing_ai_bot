from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field


@dataclass
class WorldConfig:
    width: int = 1000
    height: int = 640
    road_width: float = 70.0
    margin: float = 75.0
    spacing: float = 4.0


@dataclass
class CarConfig:
    length: float = 24.0
    width: float = 12.0
    wheelbase: float = 16.0
    max_steer: float = 0.5
    steer_rate: float = 5.0
    throttle_rate: float = 6.0
    engine_accel: float = 260.0
    engine_fade_speed: float = 340.0
    brake_decel: float = 450.0
    grip: float = 500.0
    drag: float = 0.0005
    rolling: float = 6.0
    understeer_scrub: float = 0.1


@dataclass
class RewardConfig:
    progress: float = 0.1
    time_penalty: float = 0.03
    lateral_penalty: float = 0.05
    jerk_penalty: float = 0.03
    crash_penalty: float = 5.0
    stall_penalty: float = 2.0
    finish_bonus: float = 10.0


@dataclass
class EnvConfig:
    dt: float = 1 / 30
    ray_angles_deg: tuple = (-90, -60, -35, -15, 0, 15, 35, 60, 90)
    ray_len: float = 240.0
    ray_step: float = 4.0
    lookahead_px: tuple = (20, 50, 90, 140, 200)
    use_lookahead: bool = True
    curvature_scale: float = 60.0
    speed_norm: float = 300.0
    max_steps: int = 2500
    max_steps_eval: int = 9000
    stall_steps: int = 150
    train_laps: int = 1
    eval_laps: int = 3
    n_train_tracks: int = 64
    eval_seed_base: int = 10_000
    random_start_prob: float = 0.6
    random_start_speed_frac: float = 0.5


@dataclass
class TrainConfig:
    total_steps: int = 3_000_000
    n_envs: int = 8
    n_steps: int = 512
    batch_size: int = 512
    n_epochs: int = 10
    lr_start: float = 3e-4
    lr_end: float = 3e-5
    gamma: float = 0.995
    gae_lambda: float = 0.95
    clip_range: float = 0.2
    ent_coef: float = 0.001
    net_width: int = 128
    log_std_init: float = -0.5
    save_every: int = 100_000
    seed: int = 0
    torch_threads: int = 2

    curriculum: bool = True
    start_difficulty: float = 0.0
    difficulty_step: float = 0.1
    promote_success: float = 0.7
    promote_min_episodes: int = 60
    promote_min_steps: int = 50_000


@dataclass
class Config:
    world: WorldConfig = field(default_factory=WorldConfig)
    car: CarConfig = field(default_factory=CarConfig)
    reward: RewardConfig = field(default_factory=RewardConfig)
    env: EnvConfig = field(default_factory=EnvConfig)
    train: TrainConfig = field(default_factory=TrainConfig)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Config":
        return cls(
            world=WorldConfig(**d.get("world", {})),
            car=CarConfig(**d.get("car", {})),
            reward=RewardConfig(**d.get("reward", {})),
            env=EnvConfig(**d.get("env", {})),
            train=TrainConfig(**d.get("train", {})),
        )

    def save(self, path: str) -> None:
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def load(cls, path: str) -> "Config":
        with open(path) as f:
            return cls.from_dict(json.load(f))
