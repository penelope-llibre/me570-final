"""Inspect conditional flow matching pairs from a saved Milestone 3 dataset."""
import argparse
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from dataset import ExpertDataset
from flow_matching import make_flow_batch, interpolate_trajectories
from visualization import plot_environment


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=Path('data/expert_10000_seed99'))
    parser.add_argument('--split', choices=['train', 'val', 'test'], default='train')
    parser.add_argument('--seed', type=int, default=42, help='Source/time RNG seed, independent of dataset seed.')
    parser.add_argument('--batch-size', type=int, default=128)
    parser.add_argument('--index', type=int, default=0, help='Expert sample to visualize.')
    parser.add_argument('--horizon', type=float, default=1.0)
    parser.add_argument('--time', type=float, default=0.5, help='Visualization time only; batch times are random.')
    parser.add_argument('--no-show', action='store_true')
    parser.add_argument('--output', type=Path, default=Path('figures/milestone4_flow.png'))
    args = parser.parse_args()
    if args.seed < 0 or args.batch_size < 1 or not np.isfinite(args.horizon) or args.horizon <= 0 or not 0 <= args.time <= args.horizon:
        parser.error('Require nonnegative seed, positive batch size, and time in [0,horizon].')
    try:
        ds = ExpertDataset.load(args.data_dir, args.split)
    except FileNotFoundError as e:
        parser.error(f'Dataset file missing: {e.filename}. Use --data-dir to point to your existing dataset.')
    if not 0 <= args.index < len(ds):
        parser.error('Index outside the selected split (or split empty).')
    # Separate streams so batch settings do not change the plotted source example.
    rng_select, rng_batch, rng_demo = [np.random.default_rng(s) for s in np.random.SeedSequence(args.seed).spawn(3)]
    indices = rng_select.choice(len(ds), size=min(args.batch_size, len(ds)), replace=False)
    batch = make_flow_batch(ds, indices, rng_batch, horizon=args.horizon)
    for k in ('tau0', 'tau1', 't', 'tau_t', 'u_t', 'condition', 'inputs', 'targets'):
        print(f'{k:12s}: {getattr(batch, k).shape}')
    source_safe = all(all(env.is_point_safe(p) for p in path)
                      for env, path in zip((ds.environment(int(i)) for i in batch.indices), batch.tau0))
    endpoints_fixed = (np.array_equal(batch.tau_t[:, [0, -1]], batch.tau1[:, [0, -1]])
                       and np.all(batch.u_t[:, [0, -1]] == 0))
    endpoints_recovered = (np.array_equal(interpolate_trajectories(batch.tau0, batch.tau1, 0, horizon=args.horizon)[0], batch.tau0)
                           and np.array_equal(interpolate_trajectories(batch.tau0, batch.tau1, args.horizon, horizon=args.horizon)[0], batch.tau1))
    target_correct = np.array_equal(batch.u_t, (batch.tau1 - batch.tau0)/args.horizon)
    print(f'Dataset: {args.data_dir} | {args.split} size: {len(ds)} | dataset seed: {ds.config.seed}')
    print(f'Flow sampling seed: {args.seed} | batch size: {len(indices)}')
    print('Initial waypoints safe:', source_safe)
    print('Endpoints fixed and endpoint velocities zero:', endpoints_fixed)
    print('Interpolation recovers source/expert at t=0/horizon:', endpoints_recovered)
    print('Target velocities correct:', target_correct)
    if not all((source_safe, endpoints_fixed, endpoints_recovered, target_correct)):
        raise RuntimeError('Flow batch validation failed.')
    demo = make_flow_batch(ds, [args.index], rng_demo, t=args.time, horizon=args.horizon)
    env = ds.environment(args.index)
    a, b, mid, velocity = demo.tau0[0], demo.tau1[0], demo.tau_t[0], demo.u_t[0]
    print('Plotted example source polyline safe:', env.is_path_safe(a))
    print('Plotted example intermediate polyline safe:', env.is_path_safe(mid))
    print('Plotted example expert polyline safe:', env.is_path_safe(b))
    fig, axes = plt.subplots(1, 3, figsize=(14, 5.5), layout='constrained')
    for ax, path, label in zip(axes, (a, mid, b), ('Source: t = 0', f'Interpolation: t = {args.time:g}', f'Expert: t = {args.horizon:g}')):
        plot_environment(env, ax=ax)
        ax.plot(*path.T, color='#345b8c', lw=0.9 if ax is not axes[2] else 1.8, alpha=.55 if ax is not axes[2] else .95, zorder=2)
        ax.scatter(*path[1:-1].T, s=13, color='#345b8c', zorder=4)
        ax.set_title(label, fontsize=12, fontweight='bold')
    # Plot a subset of actual target velocity directions, scaled uniformly for clarity.
    j = np.arange(1, len(mid)-1, 6)
    axes[1].quiver(mid[j,0], mid[j,1], velocity[j,0], velocity[j,1], angles='xy',
                   scale_units='xy', scale=4, color='#b34e2b', width=.006, zorder=5)
    axes[1].text(.5, -.27, 'Arrows: target velocities (¼ scale; subset)', transform=axes[1].transAxes, ha='center', fontsize=9)
    fig.suptitle(f'Conditional flow matching | {args.split}[{args.index}] | source seed {args.seed}', fontsize=15, fontweight='bold')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=170, bbox_inches='tight')
    print('Saved:', args.output)
    if not args.no_show:
        plt.show()
    plt.close(fig)


if __name__ == '__main__':
    main()
