import numpy as np
import pytest
from environment import Environment, Obstacle
from config import DEFAULT_CONFIG


@pytest.fixture
def env():
    # Inflated radius = 1.0 exactly; center at (5, 5).
    return Environment([Obstacle(5, 5, 0.8)])


@pytest.mark.parametrize("point, expected", [
    ([5, 5], False), ([5.9, 5], False), ([6, 5], True),
    ([6.1, 5], True), ([0, 0], True), ([10, 10], True),
    ([-0.01, 5], False), ([10.01, 5], False),
    ([5, -0.01], False), ([5, 10.01], False),
])
def test_point(env, point, expected):
    assert env.is_point_safe(point) == expected


@pytest.mark.parametrize("a, b, expected", [
    ([2, 5], [8, 5], False),  # endpoints safe, segment intersects obstacle
    ([2, 5.9], [8, 5.9], False),  # margin only
    ([2, 6], [8, 6], True),  # tangency: h = 0
    ([2, 6.1], [8, 6.1], True),
    ([2, 5], [3, 5], True),  # closest point on extension is not on segment
    ([5, 5], [8, 5], False),
    ([0, 0], [0, 10], True),
    ([-1, 0], [0, 0], False),
    ([2, 2], [2, 2], True),
    ([5, 5], [5, 5], False),
])
def test_segment(env, a, b, expected):
    assert env.is_segment_safe(a, b) == expected
    assert env.is_segment_safe(b, a) == expected


def test_barriers(env):
    np.testing.assert_allclose(env.barrier_values([5, 5]), [-1])
    np.testing.assert_allclose(env.barrier_values([6, 5]), [0])
    np.testing.assert_allclose(env.barrier_values([7, 5]), [3])


def test_path(env):
    assert env.is_path_safe([[2, 5], [2, 7], [8, 7], [8, 5]])
    assert not env.is_path_safe([[2, 5], [8, 5]])
    assert not env.is_path_safe([])
    assert not env.is_path_safe([[np.nan, 5]])
    assert env.is_path_safe([[2, 2]])


def test_multiple_obstacles():
    env = Environment([Obstacle(3, 3, 0.8), Obstacle(7, 7, 0.8)])
    assert not env.is_segment_safe([5, 7], [9, 7])
    assert env.is_segment_safe([0, 5], [10, 5])
    assert not env.is_point_safe([3, 3])
    assert not env.is_point_safe([7, 7])


def test_no_obstacles():
    env = Environment()
    assert env.is_segment_safe([0, 0], [10, 10])
    assert not env.is_segment_safe([0, 0], [11, 10])


def test_random_environments():
    rng = np.random.default_rng(42)
    counts = set()
    for _ in range(100):
        env = Environment.random(rng=rng)
        counts.add(len(env.obstacles))
        assert env.is_point_safe(env.start)
        assert env.is_point_safe(env.goal)
        assert not np.array_equal(env.start, env.goal)
        for o in env.obstacles:
            assert 0.3 <= o.radius <= 1.0
            r = o.inflated_radius(DEFAULT_CONFIG.safety_margin)
            assert r <= o.x <= 10 - r
            assert r <= o.y <= 10 - r
    assert counts == set(range(1, 6))


def test_reproducible():
    a, b = Environment.random(), Environment.random()
    assert a.obstacles == b.obstacles
    np.testing.assert_array_equal(a.start, b.start)
    np.testing.assert_array_equal(a.goal, b.goal)


def test_invalid_points(env):
    with pytest.raises(ValueError):
        env.is_point_safe([np.nan, 0])
    with pytest.raises(ValueError):
        env.is_segment_safe([1, 2, 3], [0, 0])
    with pytest.raises(ValueError):
        Environment(env.obstacles, start=[5, 5])
