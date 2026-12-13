"""ME570 - Flow Matching Steering with Control Barrier Functions.

Run: python mainresults.py
Dependencies: numpy matplotlib torch cvxpy osqp pytest
Use --help for optional training, small tests, and graph regeneration.
"""
import argparse
import shlex
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = 'data/expert_10000_seed99_N50_gap1'
MODEL = 'checkpoints/cfm_seed99_T10_N50_gap1'


def run(script, *args):
    cmd = [sys.executable, script, *map(str, args)]
    print('\n' + shlex.join(cmd), flush=True)
    subprocess.run(cmd, cwd=ROOT, check=True)


def fresh(path):
    """Avoid overwriting prior single-trial or training outputs."""
    candidate = path
    i = 1
    while (ROOT / candidate).exists():
        candidate = f'{path}_{i}'
        i += 1
    return candidate


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--train', action='store_true', help='Generate a new dataset and train a new checkpoint before running results.')
    p.add_argument('--small', action='store_true', help='Run two environments per obstacle count instead of 500.')
    p.add_argument('--all-obstacle-counts', action='store_true', help='Test obstacle counts 1 through 5.')
    p.add_argument('--batch-only', action='store_true', help='Skip the individual demos.')
    p.add_argument('--demos-only', action='store_true', help='Skip the batch experiment.')
    p.add_argument('--plots-only', action='store_true', help='Regenerate graphs from existing batch results.')
    p.add_argument('--output', help='Override the batch output directory.')
    p.add_argument('--show', action='store_true', help='Open demo plots interactively (close each to continue).')
    p.add_argument('--install', action='store_true', help='Install required packages into the current Python environment first.')
    a = p.parse_args()
    if a.batch_only and a.demos_only:
        p.error('--batch-only and --demos-only are mutually exclusive.')
    if a.plots_only and (a.train or a.demos_only):
        p.error('--plots-only cannot be combined with --train or --demos-only.')
    if a.install:
        subprocess.run([sys.executable, '-m', 'pip', 'install', 'numpy', 'matplotlib', 'torch', 'cvxpy', 'osqp', 'pytest'], cwd=ROOT, check=True)
    counts = [1, 2, 3, 4, 5] if a.all_obstacle_counts else [5]
    output = a.output or ('results/segments_test' if a.small else 'results/segments_500') + ('_all_counts' if a.all_obstacle_counts else '')
    if a.plots_only:
        run('batch_experiments_segments.py', '--output', output, '--plots-only')
        return
    checkpoint = MODEL + '/best.pt'
    if a.train:
        data = fresh(DATA + '_new')
        model = fresh(MODEL + '_new')
        run('generate_data.py', '--num-samples', 10000, '--seed', 99, '--waypoints', 50, '--min-obstacle-gap', 1, '--output', data)
        run('train.py', '--data-dir', data, '--output', model, '--horizon', 10, '--epochs', 150, '--batch-size', 128, '--lr', 0.001, '--hidden-width', 512, '--hidden-layers', 4, '--seed', 99, '--threads', 2, '--device', 'cpu')
        checkpoint = model + '/best.pt'
        if not a.output:
            output = fresh(output + '_retrained')
    if not (ROOT / checkpoint).is_file():
        p.error(f'Checkpoint not found: {checkpoint}. Include the supplied checkpoint or use --train.')
    show = [] if a.show else ['--no-show']
    if not a.batch_only:
        run('main.py', '--seed', 7, '--obstacles', 5, *show)
        run('main.py', '--scenario', 'detour', *show)
        run('main.py', '--scenario', 'blocked', *show)
        common = ['--checkpoint', checkpoint, '--scenario', 'random', '--environment-seed', 205, '--obstacles', 5, '--seed', 99, '--steps', 100]
        run('inference.py', *common, '--output', fresh('results/cfm_205'), *show)
        run('safe_inference.py', *common, '--alpha', 2.5, '--velocity-scale', 1.0, '--backend', 'cvxpy', '--output', fresh('results/paired_205'), *show)
    if not a.demos_only:
        run('batch_experiments_segments.py', '--checkpoint', checkpoint, '--trials-per-count', 2 if a.small else 500, '--obstacle-counts', *counts, '--steps', 100, '--alphas', 5, '--gains', 1, '--backend', 'active_set', '--min-obstacle-gap', 1, '--output', output)
    print('\nFinished. See figures/ and results/ (or the specified batch output).', flush=True)


if __name__ == '__main__':
    try:
        main()
    except subprocess.CalledProcessError as exc:
        print(f'Command failed (exit {exc.returncode}): {exc.cmd}', file=sys.stderr)
        sys.exit(exc.returncode)
