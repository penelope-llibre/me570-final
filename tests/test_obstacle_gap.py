from dataclasses import replace
from itertools import combinations
import numpy as np
import pytest
from config import DEFAULT_CONFIG
from environment import Environment

@pytest.mark.parametrize('gap', [0., 1., 1.5])
def test_pairwise_clearance(gap):
    config = replace(DEFAULT_CONFIG, min_obstacle_gap=gap)
    for seed in range(40):
        env = Environment.random(config, np.random.default_rng(seed), 5)
        assert len(env.obstacles) == 5
        for a, b in combinations(env.obstacles, 2):
            assert np.linalg.norm(a.center-b.center) >= a.radius+b.radius+2*config.safety_margin+gap-1e-12

def test_impossible_clearance():
    config = replace(DEFAULT_CONFIG, min_obstacle_gap=100., max_sampling_attempts=10)
    with pytest.raises(RuntimeError, match='separated obstacles'):
        Environment.random(config, n_obstacles=2)

@pytest.mark.parametrize('gap', [-1., float('nan')])
def test_invalid_clearance(gap):
    with pytest.raises(ValueError):
        Environment.random(replace(DEFAULT_CONFIG, min_obstacle_gap=gap))
