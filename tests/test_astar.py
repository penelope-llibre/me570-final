import heapq
import math
from dataclasses import replace

import numpy as np
import pytest

from astar import OccupancyGrid, plan_astar
from config import DEFAULT_CONFIG
from environment import Environment, Obstacle


def assert_valid(env, result):
    assert result.success, result.status
    np.testing.assert_array_equal(result.path[0], env.start)
    np.testing.assert_array_equal(result.path[-1], env.goal)
    assert env.is_path_safe(result.path)
    assert result.planning_time >= 0


def test_default_grid():
    env = Environment([Obstacle(5, 5, 0.8)])
    grid = OccupancyGrid(env)
    assert grid.occupied.shape == (101, 101)
    assert grid.occupied[50, 50]
    assert grid.occupied[50, 59]  # within safety margin
    assert not grid.occupied[50, 60]  # tangent to inflated circle
    assert not grid.occupied[0, 0]


def test_empty_grid_optimal_diagonal():
    env = Environment(start=[0, 0], goal=[3, 2])
    result = plan_astar(env, 1)
    assert_valid(env, result)
    assert result.path_length == pytest.approx(1 + 2*math.sqrt(2))


def test_detour():
    env = Environment([Obstacle(5, 5, .8)], start=[1, 5], goal=[9, 5])
    assert not env.is_segment_safe(env.start, env.goal)
    result = plan_astar(env)
    assert_valid(env, result)
    assert result.path_length > 8


def test_off_grid_endpoints():
    env = Environment([Obstacle(5, 5, .8)], start=[1.023, 5.013], goal=[9.047, 5.029])
    assert_valid(env, plan_astar(env))


def test_same_endpoint():
    env = Environment(start=[1.25, 2.3], goal=[1.25, 2.3])
    result = plan_astar(env)
    assert_valid(env, result)
    assert result.path.shape == (1, 2)
    assert result.path_length == 0


def test_wall_no_path():
    env = Environment([Obstacle(5, y, 1) for y in (1, 3, 5, 7, 9)], start=[1, 5], goal=[9, 5])
    result = plan_astar(env)
    assert not result.success
    assert result.status == 'no_path'
    assert result.path is None
    assert result.path_length is None


def test_no_corner_cutting():
    c = replace(DEFAULT_CONFIG, safety_margin=0)
    env = Environment([Obstacle(1, 0, .2)], config=c)
    grid = OccupancyGrid(env, 1)
    assert env.is_segment_safe([0, 0], [1, 1])
    assert (1, 1) not in dict(grid.neighbors((0, 0)))


def test_edges_checked_even_with_safe_nodes():
    c = replace(DEFAULT_CONFIG, safety_margin=0)
    env = Environment([Obstacle(.5, 0, .15)], config=c)
    grid = OccupancyGrid(env, 1)
    assert not grid.occupied[0, 0] and not grid.occupied[0, 1]
    assert (0, 1) not in dict(grid.neighbors((0, 0)))


def test_no_endpoint_connection():
    c = replace(DEFAULT_CONFIG, safety_margin=0)
    env = Environment([Obstacle(x, y, .2) for x in (0, 1) for y in (0, 1)], start=[.5,.5], goal=[3,3], config=c)
    assert plan_astar(env, 1).status == 'no_endpoint_connection'


def test_non_divisible_bounds():
    c = replace(DEFAULT_CONFIG, x_min=-1, x_max=2.2, y_min=-.4, y_max=2.1)
    env = Environment(start=[-1,-.4], goal=[2.2,2.1], config=c)
    grid = OccupancyGrid(env, .7)
    assert max(np.diff(grid.x)) <= .7
    assert max(np.diff(grid.y)) <= .7
    assert_valid(env, plan_astar(env, .7))


@pytest.mark.parametrize('resolution', [0, -1, np.nan, np.inf])
def test_bad_resolution(resolution):
    with pytest.raises(ValueError):
        plan_astar(Environment(start=[0,0], goal=[1,1]), resolution)


def test_missing_endpoints():
    with pytest.raises(ValueError):
        plan_astar(Environment())


def test_mutated_invalid_endpoint():
    env = Environment(start=[0,0], goal=[1,1])
    env.start[:] = [-1,0]
    assert plan_astar(env).status == 'invalid_endpoint'


@pytest.mark.parametrize('seed', range(10))
def test_random(seed):
    env = Environment.random(rng=np.random.default_rng(seed), n_obstacles=5)
    result = plan_astar(env)
    if result.success:
        assert_valid(env, result)
    else:
        assert result.status in {'no_path', 'no_endpoint_connection'}
        assert result.path is None


def test_dijkstra_reference():
    # Independent zero-heuristic search on the same graph incl. endpoint edges.
    env = Environment([Obstacle(5,5,.8), Obstacle(4,6,.6)], start=[1.23,4.52], goal=[8.32,6.81])
    grid = OccupancyGrid(env, .3)
    start_links = grid.endpoint_connections(env.start)
    goal_links = grid.endpoint_connections(env.goal)
    goal = (-1,-1)
    best = dict(start_links)
    queue = [(v,k) for k,v in best.items()]
    heapq.heapify(queue)
    while queue:
        cost, node = heapq.heappop(queue)
        if cost != best[node]:
            continue
        if node == goal:
            break
        links = list(grid.neighbors(node))
        if node in goal_links:
            links.append((goal, goal_links[node]))
        for neighbor, weight in links:
            if cost + weight < best.get(neighbor, math.inf):
                best[neighbor] = cost + weight
                heapq.heappush(queue, (best[neighbor], neighbor))
    result = plan_astar(env, .3)
    assert_valid(env, result)
    assert result.path_length == pytest.approx(best[goal])
