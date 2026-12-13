"""Milestone 6: unmodified CFM inference (paper Eq. 7).

No clipping, collision repair, A* calls, or CBF corrections. All positions and
velocities use raw workspace units. Flow time is not physical robot time.
"""
import argparse
from dataclasses import dataclass, replace
from pathlib import Path
from time import perf_counter
import json
import hashlib
import numpy as np
from dataset import ExpertDataset, encode_obstacles, layout_id
from environment import Environment
from flow_matching import encode_condition, sample_initial_trajectory


@dataclass(frozen=True)
class PathDiagnostics:
    unsafe_waypoints: int
    unsafe_segments: int
    out_of_bounds_waypoints: int
    obstacle_violating_waypoints: int
    min_barrier: float | None
    path_safe: bool


def diagnose_path(env, path):
    """Exact continuous geometry; unsafe segment count includes unsafe endpoints."""
    p = np.asarray(path, dtype=np.float64)
    if p.ndim != 2 or p.shape[1] != 2 or len(p) < 2 or not np.isfinite(p).all():
        raise ValueError('Expected a finite (N,2) path, N >= 2.')
    bounds = np.array([env.in_bounds(q) for q in p])
    barriers = np.stack([env.barrier_values(q) for q in p])
    obstacle_safe = np.all(barriers >= 0, axis=1)
    point_safe = bounds & obstacle_safe
    segments = np.array([env.is_segment_safe(a, b) for a, b in zip(p[:-1], p[1:])])
    return PathDiagnostics(int((~point_safe).sum()), int((~segments).sum()),
                           int((~bounds).sum()), int((~obstacle_safe).sum()),
                           float(barriers.min()) if barriers.size else None,
                           bool(point_safe.all() and segments.all()))


def check_compatible(model, env):
    """Geometry and model dimensions must match; dataset RNG seed need not."""
    keys = ('x_min', 'x_max', 'y_min', 'y_max', 'safety_margin', 'num_waypoints', 'max_obstacles')
    mismatched = [k for k in keys if getattr(model.config, k) != getattr(env.config, k)]
    if mismatched:
        raise ValueError('Checkpoint/environment mismatch: ' + ', '.join(mismatched))
    if env.start is None or env.goal is None:
        raise ValueError('Environment requires start and goal.')


def environment_condition(env):
    obs, mask = encode_obstacles(env)
    return encode_condition(env.start, env.goal, obs, mask)


@dataclass(frozen=True)
class CFMResult:
    status: str
    path: np.ndarray | None
    initial_trajectory: np.ndarray
    times: np.ndarray
    history: np.ndarray
    condition: np.ndarray
    planning_time: float
    integration_time: float
    diagnostics: PathDiagnostics | None
    path_length: float | None

    @property
    def success(self):
        return self.status == 'success'

    @property
    def completed_steps(self):
        return len(self.times) - 1


def plan_cfm(env, model, *, seed=99, steps=100, initial_trajectory=None):
    """Integrate a trained vector field. Pass the same initial_trajectory to CBF later.

    `history` contains every completed state, including t=0. On numerical
    failure, path=None and history contains only the finite partial rollout.
    On geometric failure, the completed unsafe candidate is returned unchanged.
    Timing includes source preparation, integration and final geometry checks;
    excludes model loading, plotting, serialization and per-frame diagnostics.
    """
    if not isinstance(steps, (int, np.integer)) or steps < 1:
        raise ValueError('steps must be a positive integer.')
    if not isinstance(seed, (int, np.integer)) or seed < 0:
        raise ValueError('seed must be a nonnegative integer.')
    started = perf_counter()
    check_compatible(model, env)
    n = env.config.num_waypoints
    condition = environment_condition(env)
    if initial_trajectory is None:
        p = sample_initial_trajectory(env, np.random.default_rng(seed))
    else:
        p = np.array(initial_trajectory, dtype=np.float64, copy=True)
    if p.shape != (n, 2) or not np.isfinite(p).all():
        raise ValueError(f'Initial trajectory must be finite with shape ({n},2).')
    if not np.array_equal(p[[0, -1]], np.stack([env.start, env.goal])):
        raise ValueError('Initial trajectory endpoints must match environment.')
    if not all(env.is_point_safe(q) for q in p):
        raise ValueError('All initial waypoints must be safe; segments need not be.')
    initial = p.copy()
    history = [initial.copy()]
    times = [0.0]
    horizon = getattr(model, "horizon", 1.0)
    dt = horizon / steps
    status = 'success'
    integration_started = perf_counter()
    for k in range(steps):
        v = np.asarray(model.predict_velocity(p, horizon * k / steps, condition), dtype=np.float64)
        if v.shape != p.shape:
            raise ValueError('Model returned an invalid velocity shape.')
        if not np.isfinite(v).all():
            status = 'nonfinite_velocity'
            break
        candidate = p.copy()
        with np.errstate(over='ignore', invalid='ignore'):
            candidate[1:-1] += dt * v[1:-1]
        if not np.isfinite(candidate).all():
            status = 'nonfinite_state'
            break
        p = candidate
        history.append(p.copy())
        times.append(horizon * (k + 1) / steps)
    integration_time = perf_counter() - integration_started
    diagnostics, length, path = None, None, None
    if status == 'success':
        path = p.copy()
        diagnostics = diagnose_path(env, path)
        with np.errstate(over='ignore', invalid='ignore'):
            length = float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum())
        if not np.isfinite(length):
            length = None
        if not diagnostics.path_safe:
            status = 'unsafe_path'
    return CFMResult(status, path, initial, np.array(times), np.stack(history), condition,
                     perf_counter() - started, integration_time, diagnostics, length)


def save_result(directory, env, result, metadata, expert=None):
    """Save rollout and geometry diagnostics in portable NPZ/CSV/JSON formats."""
    import csv
    from dataclasses import asdict
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    obs, mask = encode_obstacles(env)
    arrays = dict(times=result.times, history=result.history, initial_trajectory=result.initial_trajectory,
                  final_trajectory=result.path if result.path is not None else np.empty((0, 2)),
                  condition=result.condition, start=env.start, goal=env.goal,
                  obstacles=obs, obstacle_mask=mask)
    if expert is not None:
        arrays['expert_trajectory'] = expert
    np.savez_compressed(directory / 'rollout.npz', **arrays)
    rows = [dict(step=k, t=float(t), **asdict(diagnose_path(env, p)))
            for k, (t, p) in enumerate(zip(result.times, result.history))]
    with (directory / 'diagnostics.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = dict(metadata, config=asdict(env.config), environment_id=layout_id(obs, mask),
                   status=result.status, success=result.success, completed_steps=result.completed_steps,
                   planning_time=result.planning_time, integration_time=result.integration_time,
                   path_length=result.path_length, diagnostics=asdict(result.diagnostics) if result.diagnostics else None,
                   initial_diagnostics={k:v for k,v in rows[0].items() if k not in ('step','t')})
    (directory / 'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    return summary


def plot_rollout(env, result, output, expert=None, show=True):
    import matplotlib.pyplot as plt
    from visualization import plot_environment
    last = len(result.history)-1
    indices = [0, last//2, last]
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.6), layout='constrained')
    for i, (ax, k) in enumerate(zip(axes, indices)):
        p = result.history[k]
        d = diagnose_path(env, p)
        plot_environment(env, ax=ax)
        if expert is not None and i == 2:
            ax.plot(*expert.T, '--', color='#23835c', lw=1.6, label='A* reference', zorder=2)
        for a,b in zip(p[:-1], p[1:]):
            safe = env.is_segment_safe(a,b)
            ax.plot([a[0],b[0]],[a[1],b[1]], color='#356ca6' if safe else '#c43c3c', lw=1.15, alpha=.8, zorder=3)
        ax.scatter(*p[1:-1].T, s=10, color='#356ca6', zorder=4)
        title = f't = {result.times[k]:.2f} | {d.unsafe_segments} unsafe segments'
        if i == 2 and result.path is None:
            title += '\nPartial rollout (numerical failure)'
        ax.set_title(title, fontsize=11)
        # Workspace stays visible while final/partial out-of-bounds points are not hidden.
        c = env.config
        lo, hi = p.min(axis=0), p.max(axis=0)
        ax.set_xlim(min(c.x_min,lo[0]),max(c.x_max,hi[0]))
        ax.set_ylim(min(c.y_min,lo[1]),max(c.y_max,hi[1]))
        if d.out_of_bounds_waypoints:
            from matplotlib.patches import Rectangle
            ax.add_patch(Rectangle((c.x_min,c.y_min), c.x_max-c.x_min,c.y_max-c.y_min,fill=False,ec='black',lw=1.3))
        if expert is not None and i == 2:
            ax.text(.5, -.27, 'Green dashed: expert reference (not used by CFM)', transform=ax.transAxes, ha='center', fontsize=9)
    fig.suptitle(f'Unmodified CFM | {result.status} | blue: safe edge, red: unsafe edge', fontweight='bold')
    fig.savefig(output, dpi=160, bbox_inches='tight')
    if show:
        plt.show()
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, default=Path('checkpoints/cfm_seed99/best.pt'))
    parser.add_argument('--data-dir', type=Path, default=Path('data/expert_10000_seed99'))
    parser.add_argument('--split', choices=['train','val','test'], default='val')
    parser.add_argument('--index', type=int, default=0)
    parser.add_argument('--seed', type=int, default=99, help='Initial waypoint seed (also random environment seed unless overridden).')
    parser.add_argument('--steps', type=int, default=100)
    parser.add_argument('--scenario', choices=['dataset','random'], default='dataset')
    parser.add_argument('--environment-seed', type=int, help='Independent random environment seed.')
    parser.add_argument('--obstacles', type=int, help='Fixed obstacle count, random scenario only.')
    parser.add_argument('--min-obstacle-gap', type=float, default=None, help='Override checkpoint gap for random layouts only.')
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--threads', type=int, default=2)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--no-show', action='store_true')
    args = parser.parse_args()
    if args.seed < 0 or args.steps < 1 or args.threads < 1 or args.index < 0 or (args.environment_seed is not None and args.environment_seed < 0):
        parser.error('Require nonnegative seeds/index and positive steps/threads.')
    if args.scenario == 'dataset' and (args.obstacles is not None or args.environment_seed is not None or args.min_obstacle_gap is not None):
        parser.error('--min-obstacle-gap, --obstacles and --environment-seed require --scenario random.')
    import torch
    from model import load_model
    torch.set_num_threads(args.threads)
    if not args.checkpoint.is_file():
        parser.error(f'Checkpoint not found: {args.checkpoint}. Train with --seed 99 or pass --checkpoint.')
    model = load_model(args.checkpoint, device=args.device)
    expert = None
    meta = dict(checkpoint=str(args.checkpoint), checkpoint_sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
                seed=args.seed, steps=args.steps, dt=model.horizon/args.steps, horizon=model.horizon,
                scenario=args.scenario, device=args.device)
    if args.scenario == 'dataset':
        try:
            ds = ExpertDataset.load(args.data_dir, args.split)
        except FileNotFoundError as e:
            parser.error(f'Dataset file missing: {e.filename}. Pass --data-dir.')
        if args.index >= len(ds):
            parser.error('Index outside selected split.')
        env = ds.environment(args.index)
        expert = ds[args.index]['trajectory']
        meta.update(data_dir=str(args.data_dir), split=args.split, index=args.index)
        tag = f'{args.split}_{args.index}'
    else:
        env_seed = args.seed if args.environment_seed is None else args.environment_seed
        # Domain-separated stream: independent of waypoint source RNG even with same seed.
        rng = np.random.default_rng(np.random.SeedSequence([env_seed, 1]))
        config = model.config if args.min_obstacle_gap is None else replace(model.config, min_obstacle_gap=args.min_obstacle_gap)
        env = Environment.random(config, rng=rng, n_obstacles=args.obstacles)
        meta.update(environment_seed=env_seed, obstacles=len(env.obstacles), requested_obstacles=args.obstacles)
        tag = f'random_env{env_seed}_obs{len(env.obstacles)}'
    output = args.output or Path('results') / f'cfm_seed{args.seed}_{tag}_steps{args.steps}'
    if output.exists():
        parser.error(f'Output exists: {output}. Choose a new --output directory.')
    result = plan_cfm(env, model, seed=args.seed, steps=args.steps)
    summary = save_result(output, env, result, meta, expert)
    print(f'Checkpoint: {args.checkpoint} | Inference seed: {args.seed}')
    print(f'Scenario: {args.scenario} | Obstacles: {len(env.obstacles)} | steps: {result.completed_steps}/{args.steps}')
    print('Initial waypoints safe:', summary['initial_diagnostics']['unsafe_waypoints'] == 0)
    print('Initial polyline safe:', summary['initial_diagnostics']['path_safe'])
    print('CFM status:', result.status)
    print(f'Planning time: {result.planning_time:.6f} s')
    if result.diagnostics is not None:
        d = result.diagnostics
        print(f'Final waypoints: {len(result.path)} | Path length: {result.path_length}')
        print('Unsafe waypoints:', d.unsafe_waypoints)
        print('Unsafe segments:', d.unsafe_segments)
        print('Out-of-bounds waypoints:', d.out_of_bounds_waypoints)
        print('Minimum waypoint barrier:', d.min_barrier)
        print('Continuous path safe:', d.path_safe)
    plot_rollout(env, result, output / 'trajectory.png', expert, show=not args.no_show)
    print('Saved:', output)


if __name__ == '__main__':
    main()
