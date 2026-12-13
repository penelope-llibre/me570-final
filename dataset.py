"""Milestone 3: fixed-size expert trajectories and conditioning arrays."""
import hashlib
from dataclasses import dataclass
from pathlib import Path
import json

import numpy as np
from config import Config
from environment import Environment, Obstacle


def resample_path(path, num_waypoints=64):
    """Interpolate uniformly in original polyline arc length, preserving endpoints.

    Connecting interpolated waypoints can cut corners; validate with the environment
    after calling this function. Repeated points and zero-length paths are supported.
    """
    p = np.asarray(path, dtype=np.float64)
    if p.ndim != 2 or p.shape[1] != 2 or len(p) == 0 or not np.isfinite(p).all():
        raise ValueError('Expected a nonempty finite (N, 2) path.')
    if not isinstance(num_waypoints, (int, np.integer)) or num_waypoints < 2:
        raise ValueError('num_waypoints must be an integer >= 2.')
    lengths = np.linalg.norm(np.diff(p, axis=0), axis=1)
    arc = np.r_[0., np.cumsum(lengths)]
    if not np.isfinite(arc).all():
        raise ValueError('Nonfinite path length.')
    if arc[-1] == 0:
        return np.repeat(p[:1], num_waypoints, axis=0)
    keep = np.r_[True, np.diff(arc) > 0]
    samples = np.linspace(0., arc[-1], num_waypoints)
    out = np.column_stack([np.interp(samples, arc[keep], p[keep, i]) for i in range(2)])
    out[0], out[-1] = p[0], p[-1]
    return out


def encode_obstacles(env, max_obstacles=None):
    """Sort lexicographically by (x, y, physical radius), pad with zeros + mask."""
    m = env.config.max_obstacles if max_obstacles is None else max_obstacles
    if not isinstance(m, (int, np.integer)) or m < len(env.obstacles):
        raise ValueError('Obstacle capacity is smaller than the actual count.')
    values = np.zeros((m, 3), dtype=np.float64)
    mask = np.zeros(m, dtype=bool)
    rows = sorted((o.x, o.y, o.radius) for o in env.obstacles)
    if rows:
        values[:len(rows)] = rows
        mask[:len(rows)] = True
    values[values == 0] = 0.0  # canonicalize signed zero
    return values, mask


def layout_id(obstacles, mask):
    """Stable fingerprint of exact obstacle geometry, independent of order/endpoints."""
    rows = np.asarray(sorted(map(tuple, np.asarray(obstacles)[mask])), dtype='<f8').reshape(-1, 3)
    rows[rows == 0] = 0.0
    return hashlib.sha256(rows.tobytes()).hexdigest()


def make_sample(env, path, attempt_id, num_waypoints=None):
    n = env.config.num_waypoints if num_waypoints is None else num_waypoints
    path = np.asarray(path, dtype=np.float64)
    if (not env.is_path_safe(path) or env.start is None or env.goal is None
            or not np.array_equal(path[0], env.start) or not np.array_equal(path[-1], env.goal)):
        raise ValueError('invalid_expert_path')
    trajectory = resample_path(path, n)
    if not env.is_path_safe(trajectory):
        raise ValueError('unsafe_resampled_path')
    obstacles, mask = encode_obstacles(env)
    return dict(trajectory=trajectory, start=env.start.copy(), goal=env.goal.copy(),
                obstacles=obstacles, obstacle_mask=mask,
                environment_id=layout_id(obstacles, mask), attempt_id=attempt_id)


def split_indices(size, rng, train_fraction=0.8, validation_fraction=0.1):
    """Random partition with largest-remainder rounding; each layout occurs once."""
    fractions = np.array([train_fraction, validation_fraction, 1-train_fraction-validation_fraction])
    if size < 0 or not np.isfinite(fractions).all() or np.any(fractions < -1e-12):
        raise ValueError('Invalid split configuration.')
    quotas = size * np.maximum(fractions, 0)
    counts = np.floor(quotas).astype(int)
    order = np.argsort(-(quotas-counts), kind='stable')
    counts[order[:size-counts.sum()]] += 1
    indices = rng.permutation(size)
    return dict(zip(('train', 'val', 'test'), np.split(indices, np.cumsum(counts)[:2])))


def stack_samples(samples):
    if not samples:
        raise ValueError('No samples to stack.')
    return {key: np.stack([s[key] for s in samples]) for key in samples[0]}


@dataclass
class ExpertDataset:
    """NumPy-only reader for Milestone 4; no PyTorch dependency yet."""
    arrays: dict
    config: Config

    def __len__(self):
        return len(self.arrays['trajectory'])

    def __getitem__(self, index):
        return {k: v[index] for k, v in self.arrays.items()}

    def environment(self, index):
        s = self[index]
        return Environment([Obstacle(*row) for row in s['obstacles'][s['obstacle_mask']]],
                           s['start'], s['goal'], self.config)

    @classmethod
    def load(cls, directory, split='train'):
        if split not in ('train', 'val', 'test'):
            raise ValueError('split must be train, val or test.')
        directory = Path(directory)
        meta = json.loads((directory / 'manifest.json').read_text(encoding='utf-8'))
        if meta.get('schema_version') != 1 or not meta.get('complete'):
            raise ValueError('Incomplete or unsupported dataset.')
        with np.load(directory / f'{split}.npz', allow_pickle=False) as data:
            arrays = {k: data[k] for k in data.files}
        config = Config(**meta['config'])
        ds = cls(arrays, config)
        ds.validate_shapes()
        if len(ds) != meta['split_counts'][split]:
            raise ValueError('Split count differs from manifest.')
        return ds

    def validate_shapes(self):
        n, m, w = len(self), self.config.max_obstacles, self.config.num_waypoints
        expected = {'trajectory': (n,w,2), 'start': (n,2), 'goal': (n,2),
                    'obstacles': (n,m,3), 'obstacle_mask': (n,m),
                    'environment_id': (n,), 'attempt_id': (n,)}
        for key, shape in expected.items():
            if key not in self.arrays or self.arrays[key].shape != shape:
                raise ValueError(f'Invalid shape for {key}; expected {shape}.')
        a = self.arrays
        if a['obstacle_mask'].dtype != np.bool_:
            raise ValueError('Obstacle mask must be Boolean.')
        for key in ('trajectory', 'start', 'goal', 'obstacles'):
            if not np.isfinite(a[key]).all():
                raise ValueError(f'Nonfinite {key}.')
        if (not np.array_equal(a['trajectory'][:,0], a['start']) or
                not np.array_equal(a['trajectory'][:,-1], a['goal'])):
            raise ValueError('Endpoint mismatch.')
        if np.any(a['obstacles'][~a['obstacle_mask']] != 0):
            raise ValueError('Nonzero obstacle padding.')


def validate_dataset(directory):
    """Reopen saved files and check all trajectories and split disjointness."""
    seen = set()
    counts = {}
    for split in ('train', 'val', 'test'):
        ds = ExpertDataset.load(directory, split)
        for i in range(len(ds)):
            s = ds[i]
            key = layout_id(s['obstacles'], s['obstacle_mask'])
            if key != s['environment_id'] or key in seen:
                raise ValueError('Duplicate or mismatched environment ID.')
            seen.add(key)
            env = ds.environment(i)
            canonical, mask = encode_obstacles(env)
            if not np.array_equal(canonical, s['obstacles']) or not np.array_equal(mask, s['obstacle_mask']):
                raise ValueError('Noncanonical obstacle encoding.')
            if not env.is_path_safe(s['trajectory']):
                raise ValueError(f'Unsafe trajectory in {split}[{i}].')
        counts[split] = len(ds)
    return counts
