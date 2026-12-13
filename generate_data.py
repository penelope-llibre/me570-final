"""Generate reproducible A* demonstrations, then save separate NumPy datasets."""
import argparse
from collections import Counter
from dataclasses import asdict, replace
import csv
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from astar import plan_astar
from config import DEFAULT_CONFIG
from dataset import make_sample, split_indices, stack_samples, validate_dataset
from environment import Environment


def generate_dataset(output, num_samples=100, config=DEFAULT_CONFIG,
                     n_obstacles=None, max_attempts=None, progress_every=25):
    if num_samples < 1 or config.num_waypoints < 2 or config.seed < 0:
        raise ValueError('Use positive sample count, >=2 waypoints and nonnegative seed.')
    if n_obstacles is not None and not 1 <= n_obstacles <= config.max_obstacles:
        raise ValueError('Fixed obstacle count must be between 1 and the configured maximum.')
    if not np.isfinite(config.grid_resolution) or config.grid_resolution <= 0:
        raise ValueError('Resolution must be positive and finite.')
    max_attempts = 10*num_samples if max_attempts is None else max_attempts
    if max_attempts < num_samples:
        raise ValueError('Attempt limit cannot be smaller than requested sample count.')
    split_indices(0, np.random.default_rng(0), config.train_fraction, config.validation_fraction)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    env_seed, split_seed = np.random.SeedSequence(config.seed).spawn(2)
    rng = np.random.default_rng(env_seed)
    split_rng = np.random.default_rng(split_seed)
    samples, seen, statuses = [], set(), Counter()
    started = perf_counter()
    meta = dict(schema_version=1, complete=False, config=asdict(config),
                requested_samples=num_samples, fixed_obstacle_count=n_obstacles,
                max_attempts=max_attempts, numpy_version=np.__version__,
                seed_scheme='SeedSequence.spawn(2): environment and split RNGs')

    def write_manifest():
        (output/'manifest.json').write_text(json.dumps(meta, indent=2)+'\n', encoding='utf-8')

    write_manifest()
    with (output/'attempts.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=['attempt_id', 'status', 'obstacle_count',
            'environment_id', 'astar_status', 'raw_waypoints', 'raw_path_length', 'astar_seconds',
            'expanded_nodes', 'start', 'goal', 'obstacles'])
        writer.writeheader()
        for attempt in range(1, max_attempts+1):
            row = {'attempt_id': attempt}
            try:
                env = Environment.random(config, rng=rng, n_obstacles=n_obstacles)
            except RuntimeError:
                status = 'sampling_failed'
            else:
                row.update(obstacle_count=len(env.obstacles), start=json.dumps(env.start.tolist()),
                           goal=json.dumps(env.goal.tolist()),
                           obstacles=json.dumps([[o.x,o.y,o.radius] for o in env.obstacles]))
                result = plan_astar(env)
                row.update(astar_status=result.status, astar_seconds=result.planning_time,
                           expanded_nodes=result.expanded_nodes)
                if not result.success:
                    status = 'astar_'+result.status
                else:
                    row.update(raw_waypoints=len(result.path), raw_path_length=result.path_length)
                    try:
                        sample = make_sample(env, result.path, attempt)
                    except ValueError as exc:
                        if str(exc) not in ('invalid_expert_path', 'unsafe_resampled_path'):
                            raise
                        status = str(exc)
                    else:
                        key = sample['environment_id']
                        row['environment_id'] = key
                        if key in seen:
                            status = 'duplicate_environment'
                        else:
                            samples.append(sample)
                            seen.add(key)
                            status = 'accepted'
            statuses[status] += 1
            row['status'] = status
            writer.writerow(row)
            if progress_every and (attempt % progress_every == 0 or len(samples) == num_samples):
                print(f'Accepted {len(samples)}/{num_samples} | attempts {attempt} | rejected {attempt-len(samples)}', flush=True)
            if len(samples) == num_samples:
                break
    meta.update(attempts=sum(statuses.values()), accepted=len(samples),
                rejected=sum(statuses.values())-len(samples), status_counts=dict(statuses))
    if len(samples) != num_samples:
        meta['generation_seconds'] = perf_counter()-started
        write_manifest()
        raise RuntimeError(f'Attempt limit reached: {len(samples)}/{num_samples} accepted. See {output}/attempts.csv.')
    arrays = stack_samples(samples)
    indices = split_indices(len(samples), split_rng, config.train_fraction, config.validation_fraction)
    for split, idx in indices.items():
        np.savez_compressed(output/f'{split}.npz', **{k:v[idx] for k,v in arrays.items()})
    meta.update(split_counts={k:len(v) for k,v in indices.items()},
                generation_seconds=perf_counter()-started, complete=True)
    write_manifest()
    try:
        counts = validate_dataset(output)
    except Exception:
        meta['complete'] = False
        write_manifest()
        raise
    meta['validated'] = True
    meta['total_seconds'] = perf_counter()-started
    write_manifest()
    print(f'Validated splits: {counts} | rejected: {meta["rejected"]} | {meta["total_seconds"]:.2f} s')
    print(f'Saved to {output.resolve()}')
    return meta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--num-samples', type=int, default=100, help='Accepted demonstrations (default: 100 smoke test; guide: 10000)')
    parser.add_argument('--seed', type=int, default=DEFAULT_CONFIG.seed)
    parser.add_argument('--waypoints', type=int, default=DEFAULT_CONFIG.num_waypoints)
    parser.add_argument('--resolution', type=float, default=DEFAULT_CONFIG.grid_resolution)
    parser.add_argument('--obstacles', type=int, choices=range(1,DEFAULT_CONFIG.max_obstacles+1), default=None)
    parser.add_argument('--min-obstacle-gap', type=float, default=DEFAULT_CONFIG.min_obstacle_gap, help='Minimum gap between inflated obstacle boundaries.')
    parser.add_argument('--max-attempts', type=int, default=None)
    parser.add_argument('--output', type=Path, default=None)
    parser.add_argument('--progress-every', type=int, default=25)
    args = parser.parse_args()
    output = args.output or Path(__file__).resolve().parent/'data'/f'expert_{args.num_samples}_seed{args.seed}'
    config = replace(DEFAULT_CONFIG, seed=args.seed, num_waypoints=args.waypoints,
                     grid_resolution=args.resolution, min_obstacle_gap=args.min_obstacle_gap)
    try:
        generate_dataset(output, args.num_samples, config, args.obstacles,
                         args.max_attempts, args.progress_every)
    except (ValueError, RuntimeError, FileExistsError) as exc:
        parser.exit(1, f'Error: {exc}\n')


if __name__ == '__main__':
    main()
