"""Shared parameters for all three planners."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Config:
    x_min: float = 0.0
    x_max: float = 10.0
    y_min: float = 0.0
    y_max: float = 10.0
    min_obstacles: int = 1
    max_obstacles: int = 5
    min_radius: float = 0.3
    max_radius: float = 1.0
    safety_margin: float = 0.2
    grid_resolution: float = 0.1
    num_waypoints: int = 64
    num_demonstrations: int = 10000
    train_fraction: float = 0.8
    validation_fraction: float = 0.1
    seed: int = 42
    max_sampling_attempts: int = 10000
    min_obstacle_gap: float = 1.0


DEFAULT_CONFIG = Config()
