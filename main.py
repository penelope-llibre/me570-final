"""Run Milestone 2 (A*) or the original environment demo in VS Code."""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from astar import plan_astar
from config import DEFAULT_CONFIG
from environment import Environment, Obstacle
from visualization import plot_environment


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, default=DEFAULT_CONFIG.seed)
    parser.add_argument('--obstacles', type=int, default=None, choices=range(DEFAULT_CONFIG.max_obstacles+1))
    parser.add_argument('--resolution', type=float, default=DEFAULT_CONFIG.grid_resolution)
    parser.add_argument('--scenario', choices=['random', 'detour', 'blocked'], default='random')
    parser.add_argument('--environment-only', action='store_true', help='Run the Milestone 1 demo')
    parser.add_argument('--no-show', action='store_true', help='Save without opening a plot window')
    parser.add_argument('--velocity-scale',type=float,default=1.5,help='Multiplier for the nominal CFM vector field.')
    args = parser.parse_args()
    if args.scenario == 'detour':
        env = Environment([Obstacle(5, 5, 0.8)], start=[1, 5], goal=[9, 5])
    elif args.scenario == 'blocked':
        # Overlapping inflated circles span both workspace walls.
        env = Environment([Obstacle(5, y, 1.0) for y in (1, 3, 5, 7, 9)], start=[1, 5], goal=[9, 5])
    else:
        env = Environment.random(rng=np.random.default_rng(args.seed), n_obstacles=args.obstacles)
    print(f'Scenario: {args.scenario} | Seed: {args.seed} | Obstacles: {len(env.obstacles)}')
    print(f'Start: {env.start} | Safe: {env.is_point_safe(env.start)}')
    print(f'Goal:  {env.goal} | Safe: {env.is_point_safe(env.goal)}')
    print(f'Direct start-to-goal segment safe: {env.is_segment_safe(env.start, env.goal)}')
    if args.environment_only:
        ax = plot_environment(env)
        filename = 'milestone1_environment.png'
    else:
        result = plan_astar(env, args.resolution)
        print(f'A* status: {result.status}')
        print(f'Expanded grid nodes: {result.expanded_nodes}')
        print(f'Planning time: {result.planning_time:.4f} s')
        if result.success:
            print(f'Waypoints: {len(result.path)}')
            print(f'Path length: {result.path_length:.4f}')
            print(f'Continuous path safe: {env.is_path_safe(result.path)}')
        ax = plot_environment(env, path=result.path, path_label='A* path')
        ax.set_title(f'A* | {len(env.obstacles)} obstacle(s) | {result.status.replace("_", " ")}')
        filename = f'milestone2_{args.scenario}.png'
    out = Path(__file__).resolve().parent / 'figures' / filename
    out.parent.mkdir(exist_ok=True)
    ax.figure.savefig(out, dpi=160, bbox_inches='tight')
    print(f'Saved: {out}')
    if not args.no_show:
        plt.show()
    plt.close(ax.figure)


if __name__ == '__main__':
    main()
