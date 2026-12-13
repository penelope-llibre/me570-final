"""2D point-robot environment and continuous collision checks."""
from dataclasses import dataclass
import numpy as np
from config import Config, DEFAULT_CONFIG


def _point(value):
    p = np.asarray(value, dtype=float)
    if p.shape != (2,) or not np.all(np.isfinite(p)):
        raise ValueError("A point must contain two finite coordinates.")
    return p


@dataclass(frozen=True)
class Obstacle:
    x: float
    y: float
    radius: float

    def __post_init__(self):
        if not np.all(np.isfinite([self.x, self.y, self.radius])) or self.radius <= 0:
            raise ValueError("Obstacle center must be finite and radius positive.")

    @property
    def center(self):
        return np.array([self.x, self.y], dtype=float)

    def inflated_radius(self, safety_margin):
        return self.radius + safety_margin


class Environment:
    def __init__(self, obstacles=(), start=None, goal=None, config=DEFAULT_CONFIG):
        self.config = config
        self.obstacles = tuple(obstacles)
        if not (np.all(np.isfinite([config.x_min, config.x_max, config.y_min,
                                   config.y_max, config.safety_margin]))
                and config.x_min < config.x_max and config.y_min < config.y_max
                and config.safety_margin >= 0):
            raise ValueError("Invalid workspace bounds or safety margin.")
        self.start = None if start is None else _point(start).copy()
        self.goal = None if goal is None else _point(goal).copy()
        for name, point in (("start", self.start), ("goal", self.goal)):
            if point is not None and not self.is_point_safe(point):
                raise ValueError(f"{name} is not in the collision-free region.")

    def in_bounds(self, point):
        x, y = _point(point)
        c = self.config
        return bool(c.x_min <= x <= c.x_max and c.y_min <= y <= c.y_max)

    def barrier_values(self, point):
        """Paper Eq. (9): one squared-distance barrier per obstacle."""
        p = _point(point)
        return np.array([
            np.dot(p - o.center, p - o.center)
            - o.inflated_radius(self.config.safety_margin)**2
            for o in self.obstacles
        ])

    def is_point_safe(self, point):
        """Workspace and all obstacle barriers must be nonnegative."""
        return self.in_bounds(point) and bool(np.all(self.barrier_values(point) >= 0))

    def is_segment_safe(self, start, end):
        """Exact geometric check using closest point on the finite segment.

        No sampling or grid approximation is used. The rectangular workspace
        is convex, so in-bounds endpoints imply an in-bounds segment.
        """
        a, b = _point(start), _point(end)
        if not self.is_point_safe(a) or not self.is_point_safe(b):
            return False
        v = b - a
        length_sq = float(v @ v)
        if length_sq == 0:
            return True  # already checked the coincident endpoint
        for obstacle in self.obstacles:
            offset = obstacle.center - a
            t = np.clip((offset @ v) / length_sq, 0.0, 1.0)
            delta = a + t * v - obstacle.center
            if delta @ delta < obstacle.inflated_radius(self.config.safety_margin)**2:
                return False
        return True

    def is_path_safe(self, path):
        """Check every point and every connecting segment of a polyline."""
        path = np.asarray(path, dtype=float)
        if path.ndim != 2 or path.shape[1] != 2 or len(path) == 0:
            return False
        if not np.all(np.isfinite(path)):
            return False
        return (all(self.is_point_safe(p) for p in path)
                and all(self.is_segment_safe(a, b) for a, b in zip(path[:-1], path[1:])))

    def sample_free_point(self, rng):
        """Uniform rejection sampling in the free workspace."""
        c = self.config
        for _ in range(c.max_sampling_attempts):
            p = rng.uniform([c.x_min, c.y_min], [c.x_max, c.y_max])
            if self.is_point_safe(p):
                return p
        raise RuntimeError("Could not sample a safe point within the attempt limit.")

    @classmethod
    def random(cls, config: Config = DEFAULT_CONFIG, rng=None, n_obstacles=None):
        """Generate an environment; pass a shared RNG for multiple layouts."""
        c = config
        rng = np.random.default_rng(c.seed) if rng is None else rng
        if not (0 <= c.min_obstacles <= c.max_obstacles
                and 0 < c.min_radius <= c.max_radius
                and c.max_sampling_attempts > 0
                and np.isfinite(c.min_obstacle_gap) and c.min_obstacle_gap >= 0):
            raise ValueError("Invalid random environment configuration.")
        cls(config=c)  # validate workspace before sampling
        if n_obstacles is None:
            n_obstacles = int(rng.integers(c.min_obstacles, c.max_obstacles + 1))
        if not isinstance(n_obstacles, (int, np.integer)) or not 0 <= n_obstacles <= c.max_obstacles:
            raise ValueError("Invalid obstacle count.")
        obstacles = []
        for _ in range(n_obstacles):
            radius = float(rng.uniform(c.min_radius, c.max_radius))
            r = radius + c.safety_margin
            low = np.array([c.x_min + r, c.y_min + r])
            high = np.array([c.x_max - r, c.y_max - r])
            if np.any(low > high):
                raise ValueError("Inflated obstacle does not fit in workspace.")
            for _ in range(c.max_sampling_attempts):
                x, y = rng.uniform(low, high)
                candidate = Obstacle(float(x), float(y), radius)
                if all(np.linalg.norm(candidate.center - other.center)
                       >= r + other.inflated_radius(c.safety_margin) + c.min_obstacle_gap
                       for other in obstacles):
                    obstacles.append(candidate)
                    break
            else:
                raise RuntimeError("Could not place separated obstacles; reduce the gap or obstacle count.")
        env = cls(obstacles, config=c)
        start = env.sample_free_point(rng)
        for _ in range(c.max_sampling_attempts):
            goal = env.sample_free_point(rng)
            if not np.array_equal(start, goal):
                return cls(obstacles, start, goal, c)
        raise RuntimeError("Could not sample a distinct goal.")
