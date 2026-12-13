"""Milestone 4: NumPy conditional flow matching (paper Eqs. 2–4).

All coordinates, radii and velocities are in raw workspace units (float64).
No learned vector field or CBF correction is applied here.
"""
from dataclasses import dataclass
import numpy as np
from dataset import ExpertDataset
from environment import Environment


def sample_initial_trajectory(env: Environment, rng: np.random.Generator,
                              num_waypoints: int | None = None) -> np.ndarray:
    """Independent uniform free-space waypoints; endpoints are fixed.

    Only waypoint safety is required. Connecting segments may intersect obstacles.
    Rejection sampling is batched over unfilled positions, with a bounded number
    of attempts per waypoint. A new source trajectory is drawn on every call.
    """
    c = env.config
    n = c.num_waypoints if num_waypoints is None else num_waypoints
    if not isinstance(n, (int, np.integer)) or n < 2:
        raise ValueError('num_waypoints must be an integer >= 2.')
    if env.start is None or env.goal is None:
        raise ValueError('The environment must have start and goal positions.')
    if not env.is_point_safe(env.start) or not env.is_point_safe(env.goal):
        raise ValueError('Unsafe endpoints.')
    if c.max_sampling_attempts <= 0:
        raise ValueError('max_sampling_attempts must be positive.')
    tau = np.empty((n, 2), dtype=np.float64)
    tau[0], tau[-1] = env.start, env.goal
    pending = np.arange(1, n - 1)
    centers = np.array([o.center for o in env.obstacles]).reshape(-1, 2)
    radii_sq = np.array([o.inflated_radius(c.safety_margin)**2 for o in env.obstacles])
    for _ in range(c.max_sampling_attempts):
        if not len(pending):
            return tau
        points = rng.uniform([c.x_min, c.y_min], [c.x_max, c.y_max], (len(pending), 2))
        delta = points[:, None, :] - centers[None, :, :]
        safe = np.all(np.sum(delta**2, axis=-1) >= radii_sq, axis=1)
        tau[pending[safe]] = points[safe]
        pending = pending[~safe]
    if len(pending):
        raise RuntimeError(f'Could not sample {len(pending)} safe waypoint(s) within attempt limit.')
    return tau


def interpolate_trajectories(tau0, tau1, t, *, horizon=1.0):
    """Return (tau_t, u_t) for a single (N,2) pair or a batch (B,N,2).

    Time is a scalar shared by all pairs, or a length-B array / (B,1) array.
    Both trajectories must have exactly equal endpoints. This implementation
    explicitly preserves endpoints and exactly recovers tau0/tau1 at t=0/horizon.
    """
    a, b = np.asarray(tau0, dtype=np.float64), np.asarray(tau1, dtype=np.float64)
    if (a.shape != b.shape or a.ndim not in (2, 3) or a.shape[-1] != 2
            or a.shape[-2] < 2 or not np.isfinite(a).all() or not np.isfinite(b).all()):
        raise ValueError('Expected matching finite (N,2) or (B,N,2) trajectories, N >= 2.')
    if not np.array_equal(a[..., [0, -1], :], b[..., [0, -1], :]):
        raise ValueError('Source and expert endpoints must match exactly.')
    if not np.isfinite(horizon) or horizon <= 0:
        raise ValueError("horizon must be finite and positive.")
    time = np.asarray(t, dtype=np.float64)
    if not np.isfinite(time).all() or np.any((time < 0) | (time > horizon)):
        raise ValueError(f'Flow time must lie in [0, {horizon}].')
    if a.ndim == 2:
        if time.ndim != 0:
            raise ValueError('Single trajectory requires scalar time.')
    elif time.ndim != 0:
        if time.shape not in ((len(a),), (len(a), 1)):
            raise ValueError('Batch time must be scalar, (B,) or (B,1).')
        time = time.reshape(-1, 1, 1)
    fraction = time / horizon
    tau_t = (1.0 - fraction) * a + fraction * b
    u_t = (b - a) / horizon
    tau_t[..., [0, -1], :] = a[..., [0, -1], :]
    u_t[..., [0, -1], :] = 0.0
    return tau_t, u_t


def encode_condition(start, goal, obstacles, obstacle_mask):
    """c = [start xy, goal xy, padded physical obstacle triples, mask].

    Supports a single sample or batch; preserves the dataset's obstacle order.
    The mask is converted to numeric 0/1 only in the model-facing vector.
    """
    s, g, o, m = map(np.asarray, (start, goal, obstacles, obstacle_mask))
    if (s.ndim not in (1, 2) or s.shape[-1] != 2 or s.shape != g.shape
            or o.ndim != s.ndim + 1 or o.shape[:-2] != s.shape[:-1]
            or o.shape[-1] != 3 or m.shape != o.shape[:-1] or m.dtype != np.bool_):
        raise ValueError('Inconsistent conditioning shapes or non-Boolean mask.')
    if not all(np.isfinite(x).all() for x in (s, g, o)):
        raise ValueError('Nonfinite conditioning values.')
    if np.any(o[~m] != 0) or np.any(o[..., 2][m] <= 0):
        raise ValueError('Invalid obstacle radii or nonzero padding.')
    flat = o.reshape(*s.shape[:-1], o.shape[-2] * 3)
    return np.concatenate((s, g, flat, m.astype(np.float64)), axis=-1).astype(np.float64)


@dataclass(frozen=True)
class FlowMatchingBatch:
    indices: np.ndarray
    tau0: np.ndarray
    tau1: np.ndarray
    t: np.ndarray
    tau_t: np.ndarray
    u_t: np.ndarray
    condition: np.ndarray
    inputs: np.ndarray
    targets: np.ndarray


def make_flow_batch(dataset: ExpertDataset, indices, rng: np.random.Generator,
                    t=None, *, horizon=1.0) -> FlowMatchingBatch:
    """Draw fresh conditional training pairs from one existing dataset split.

    t=None samples an independent U[0,horizon) time for each example; fixed times
    are useful for validation. Inputs = [flattened intermediate tau_t, t, c].
    Targets = flattened intermediate velocities. No dataset files are modified.
    """
    idx = np.asarray(indices)
    if (idx.ndim != 1 or not len(idx) or not np.issubdtype(idx.dtype, np.integer)
            or np.any(idx < 0) or np.any(idx >= len(dataset))):
        raise ValueError('indices must be a nonempty array of valid integer indices.')
    batch_size = len(idx)
    tau1 = np.asarray(dataset.arrays['trajectory'][idx], dtype=np.float64)
    tau0 = np.stack([sample_initial_trajectory(dataset.environment(int(i)), rng) for i in idx])
    if not np.isfinite(horizon) or horizon <= 0:
        raise ValueError("horizon must be finite and positive.")
    if t is None:
        times = rng.uniform(0.0, horizon, size=(batch_size, 1))
    else:
        times = np.asarray(t, dtype=np.float64)
        if times.ndim == 0:
            times = np.full((batch_size, 1), times.item())
        elif times.shape in ((batch_size,), (batch_size, 1)):
            times = times.reshape(batch_size, 1).copy()
        else:
            raise ValueError('Time must be scalar, (B,) or (B,1).')
    tau_t, u_t = interpolate_trajectories(tau0, tau1, times, horizon=horizon)
    data = dataset.arrays
    condition = encode_condition(data['start'][idx], data['goal'][idx],
                                 data['obstacles'][idx], data['obstacle_mask'][idx])
    dim = 2 * (dataset.config.num_waypoints - 2)
    inputs = np.concatenate((tau_t[:, 1:-1].reshape(batch_size, dim), times, condition), axis=1)
    targets = u_t[:, 1:-1].reshape(batch_size, dim).copy()
    return FlowMatchingBatch(idx.copy(), tau0, tau1, times, tau_t, u_t, condition, inputs, targets)
