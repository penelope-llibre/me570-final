"""Inspect and visualize a saved expert dataset."""
import argparse
from pathlib import Path
import matplotlib.pyplot as plt
from dataset import ExpertDataset, validate_dataset
from visualization import plot_environment


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, required=True)
    parser.add_argument('--split', choices=['train','val','test'], default='train')
    parser.add_argument('--index', type=int, default=0)
    parser.add_argument('--validate-all', action='store_true')
    parser.add_argument('--no-show', action='store_true')
    args = parser.parse_args()
    if args.validate_all:
        print('Validated counts:', validate_dataset(args.data_dir))
    ds = ExpertDataset.load(args.data_dir, args.split)
    for key, values in ds.arrays.items():
        print(f'{key}: {values.shape} ({values.dtype})')
    if not 0 <= args.index < len(ds):
        parser.error('Index outside the selected split.')
    s, env = ds[args.index], ds.environment(args.index)
    path = s['trajectory']
    print('Continuous path safe:', env.is_path_safe(path))
    print('Obstacle count:', s['obstacle_mask'].sum())
    ax = plot_environment(env, path=path, path_label='Resampled A* expert')
    ax.scatter(*path.T, s=9, color='#243d79', zorder=4)
    ax.set_title(f'{args.split}[{args.index}] | {len(path)} waypoints | {len(env.obstacles)} obstacles')
    out = Path(__file__).resolve().parent/'figures'/f'milestone3_{args.split}_{args.index}.png'
    out.parent.mkdir(exist_ok=True)
    ax.figure.savefig(out, dpi=160, bbox_inches='tight')
    print('Saved:', out)
    if not args.no_show:
        plt.show()
    plt.close(ax.figure)


if __name__ == '__main__':
    main()
