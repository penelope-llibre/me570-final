"""Tests for the paper's conditional flow matching formulation."""
from dataclasses import replace
import numpy as np
import pytest
from config import DEFAULT_CONFIG
from dataset import ExpertDataset, make_sample, stack_samples
from environment import Environment, Obstacle
from flow_matching import (sample_initial_trajectory, interpolate_trajectories,
                           encode_condition, make_flow_batch)


@pytest.fixture(scope='module')
def ds():
    # Self-contained, valid expert paths: obstacles are above the paths.
    samples = []
    for i in range(8):
        e = Environment([Obstacle(4+i/10, 7, .7), Obstacle(7, 8, .5)],
                        [1, 1+i/10], [9, 2])
        samples.append(make_sample(e, np.array([e.start, e.goal]), i))
    data = ExpertDataset(stack_samples(samples), DEFAULT_CONFIG)
    data.validate_shapes()
    return data


@pytest.fixture
def env():
    return Environment([Obstacle(5, 5, 1)], [1, 1], [9, 9])


@pytest.fixture
def pair():
    return (np.array([[1.,1.],[2.,8.],[9.,9.]]),
            np.array([[1.,1.],[8.,2.],[9.,9.]]))


@pytest.mark.parametrize('n', [2, 3, 64, 128])
def test_source_waypoint_safety(env, n):
    a = sample_initial_trajectory(env, np.random.default_rng(99), n)
    assert a.shape == (n, 2)
    np.testing.assert_array_equal(a[[0,-1]], [env.start, env.goal])
    assert all(env.is_point_safe(p) for p in a)


def test_no_obstacles():
    e = Environment([], [0,0], [10,10])
    a = sample_initial_trajectory(e, np.random.default_rng(1))
    assert all(e.is_point_safe(p) for p in a)


def test_reproducibility_and_fresh_draw(env):
    r = np.random.default_rng(3)
    a = sample_initial_trajectory(env, r)
    np.testing.assert_array_equal(a, sample_initial_trajectory(env, np.random.default_rng(3)))
    assert not np.array_equal(a, sample_initial_trajectory(env, r))


def test_missing_endpoints():
    with pytest.raises(ValueError, match='start and goal'):
        sample_initial_trajectory(Environment(), np.random.default_rng(1))


def test_bad_waypoint_count(env):
    with pytest.raises(ValueError):
        sample_initial_trajectory(env, np.random.default_rng(1), 1)


def test_attempt_limit():
    # A deterministic test RNG always draws the unsafe obstacle center.
    class BadRng:
        def uniform(self, low, high, size):
            return np.full(size, 5.)
    e = Environment([Obstacle(5,5,1)], [1,1], [9,9], replace(DEFAULT_CONFIG, max_sampling_attempts=2))
    with pytest.raises(RuntimeError, match='attempt limit'):
        sample_initial_trajectory(e, BadRng())


def test_source_not_required_to_have_safe_segments(env):
    a = sample_initial_trajectory(env, np.random.default_rng(42))
    assert all(env.is_point_safe(p) for p in a)
    assert not env.is_path_safe(a)


@pytest.mark.parametrize('t', [0, .25, .5, 1])
def test_interpolation_and_fixed_endpoints(pair, t):
    a,b = pair
    mid,u = interpolate_trajectories(a,b,t)
    np.testing.assert_allclose(mid, (1-t)*a+t*b)
    np.testing.assert_array_equal(mid[[0,-1]], a[[0,-1]])
    np.testing.assert_array_equal(u, b-a)
    np.testing.assert_array_equal(u[[0,-1]], 0)
    if t == 0: np.testing.assert_array_equal(mid,a)
    if t == 1: np.testing.assert_array_equal(mid,b)


def test_constant_velocity_and_finite_difference(pair):
    a,b = pair
    p,u = interpolate_trajectories(a,b,.4)
    q,v = interpolate_trajectories(a,b,.40001)
    np.testing.assert_array_equal(u,v)
    np.testing.assert_allclose((q-p)/.00001,u,atol=1e-8)


@pytest.mark.parametrize('times', [[0,1], [[0],[1]]])
def test_per_example_time(pair,times):
    a,b = pair
    a,b = np.stack([a,a]),np.stack([b,b])
    mid,u = interpolate_trajectories(a,b,times)
    np.testing.assert_array_equal(mid[0],a[0])
    np.testing.assert_array_equal(mid[1],b[1])
    np.testing.assert_array_equal(u,b-a)


@pytest.mark.parametrize('t', [-.01,1.01,np.nan,np.inf,[.5]])
def test_invalid_time(pair,t):
    with pytest.raises(ValueError):
        interpolate_trajectories(*pair,t)


def test_endpoint_mismatch(pair):
    a,b = pair
    b[0,0] += .01
    with pytest.raises(ValueError, match='endpoints'):
        interpolate_trajectories(a,b,.5)


def test_bad_trajectory_shape(pair):
    a,b = pair
    with pytest.raises(ValueError):
        interpolate_trajectories(a,b[:-1],.5)


def test_condition_order(ds):
    s = ds[0]
    c = encode_condition(s['start'],s['goal'],s['obstacles'],s['obstacle_mask'])
    assert c.shape == (24,)
    np.testing.assert_array_equal(c[:2],s['start'])
    np.testing.assert_array_equal(c[2:4],s['goal'])
    np.testing.assert_array_equal(c[4:19],s['obstacles'].ravel())
    np.testing.assert_array_equal(c[19:],s['obstacle_mask'])


def test_bad_condition_mask(ds):
    s = ds[0]
    with pytest.raises(ValueError):
        encode_condition(s['start'],s['goal'],s['obstacles'],s['obstacle_mask'].astype(int))


def test_condition_zero_obstacle_capacity():
    c = encode_condition([1,2],[3,4],np.empty((0,3)),np.empty(0,dtype=bool))
    np.testing.assert_array_equal(c,[1,2,3,4])


def test_full_batch_shapes_and_semantics(ds):
    rng = np.random.default_rng(99)
    indices = rng.integers(0,len(ds),128)
    b = make_flow_batch(ds,indices,rng)
    for a in (b.tau0,b.tau1,b.tau_t,b.u_t):
        assert a.shape == (128,64,2)
        assert np.isfinite(a).all()
    assert b.t.shape == (128,1) and np.all((b.t >= 0) & (b.t < 1))
    assert len(np.unique(b.t)) == 128
    assert b.condition.shape == (128,24)
    assert b.inputs.shape == (128,149)
    assert b.targets.shape == (128,124)
    np.testing.assert_array_equal(b.tau1,ds.arrays['trajectory'][indices])
    np.testing.assert_array_equal(b.tau0[:,[0,-1]],b.tau1[:,[0,-1]])
    np.testing.assert_array_equal(b.tau_t[:,[0,-1]],b.tau1[:,[0,-1]])
    np.testing.assert_array_equal(b.u_t[:,[0,-1]],0)
    np.testing.assert_array_equal(b.u_t,b.tau1-b.tau0)
    np.testing.assert_array_equal(b.inputs[:,:124],b.tau_t[:,1:-1].reshape(128,124))
    np.testing.assert_array_equal(b.inputs[:,124:125],b.t)
    np.testing.assert_array_equal(b.inputs[:,125:],b.condition)
    np.testing.assert_array_equal(b.targets,b.u_t[:,1:-1].reshape(128,124))
    for i,path in zip(indices,b.tau0):
        env = ds.environment(i)
        assert all(env.is_point_safe(p) for p in path)


def test_batch_reproducible_and_does_not_modify_dataset(ds):
    before = {k:v.copy() for k,v in ds.arrays.items()}
    rng = np.random.default_rng(12)
    a = make_flow_batch(ds,[1,2,3],rng)
    b = make_flow_batch(ds,[1,2,3],np.random.default_rng(12))
    for name in a.__dataclass_fields__:
        np.testing.assert_array_equal(getattr(a,name),getattr(b,name))
    c = make_flow_batch(ds,[1,2,3],rng)
    assert not np.array_equal(a.tau0,c.tau0)
    for k,v in ds.arrays.items(): np.testing.assert_array_equal(v,before[k])


@pytest.mark.parametrize('t', [0,1])
def test_fixed_batch_times(ds,t):
    b = make_flow_batch(ds,[0,1],np.random.default_rng(3),t=t)
    np.testing.assert_array_equal(b.tau_t,b.tau0 if t == 0 else b.tau1)


@pytest.mark.parametrize('indices', [[],[-1],[9999],[1.2],[[1]]])
def test_invalid_indices(ds,indices):
    with pytest.raises(ValueError):
        make_flow_batch(ds,indices,np.random.default_rng(0))


def test_interpolation_can_enter_obstacle():
    e = Environment([Obstacle(5,5,1)], [1,1], [9,9])
    a = np.array([[1.,1.],[3.,5.],[9.,9.]])
    b = np.array([[1.,1.],[7.,5.],[9.,9.]])
    assert all(e.is_point_safe(p) for p in a) and all(e.is_point_safe(p) for p in b)
    mid,_ = interpolate_trajectories(a,b,.5)
    assert not e.is_point_safe(mid[1])
