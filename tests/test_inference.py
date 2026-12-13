from dataclasses import replace
import json
import numpy as np
import pytest
from config import DEFAULT_CONFIG
from environment import Environment, Obstacle
from inference import plan_cfm, diagnose_path, environment_condition, save_result


class Field:
    def __init__(self, config, function):
        self.config, self.function = config, function
        self.calls = []

    def predict_velocity(self, p, t, c):
        self.calls.append(t)
        return self.function(p, t, c)


def setup(obstacles=()):
    c = replace(DEFAULT_CONFIG, num_waypoints=4)
    env = Environment(obstacles, [1,1], [9,1], c)
    return env, np.array([[1.,1.],[3.,1.],[7.,1.],[9.,1.]])


def test_euler_constant_field_and_fixed_endpoints():
    env, p = setup()
    model = Field(env.config, lambda p,t,c: np.ones_like(p))
    r = plan_cfm(env, model, initial_trajectory=p, steps=100)
    assert r.success and r.completed_steps == 100
    assert r.history.shape == (101,4,2)
    assert np.allclose(r.path[1:-1], p[1:-1]+1)
    assert np.array_equal(r.history[:,[0,-1]], np.broadcast_to(p[[0,-1]],(101,2,2)))
    assert np.array_equal(r.times,np.linspace(0,1,101)) or np.allclose(r.times,np.linspace(0,1,101))
    assert np.allclose(model.calls,np.arange(100)/100)
    assert np.array_equal(r.initial_trajectory,p)


def test_state_dependent_euler():
    env, p = setup()
    model = Field(env.config, lambda p,t,c: .1*p)
    r = plan_cfm(env, model, initial_trajectory=p, steps=5)
    assert np.allclose(r.path[1:-1],p[1:-1]*(1+.1/5)**5)


def test_safe_points_unsafe_segment_preserved():
    env, p = setup([Obstacle(5,1,.5)])
    r = plan_cfm(env, Field(env.config,lambda p,t,c: np.zeros_like(p)), initial_trajectory=p)
    assert r.status == 'unsafe_path' and not r.success
    assert r.diagnostics.unsafe_waypoints == 0
    assert r.diagnostics.unsafe_segments == 1
    assert np.array_equal(r.path,p)


def test_obstacle_waypoint_violation():
    env, p = setup([Obstacle(5,1,.5)])
    p[1] = [5,1]
    d = diagnose_path(env,p)
    assert d.obstacle_violating_waypoints == 1 and d.min_barrier < 0
    assert not d.path_safe


def test_out_of_bounds_not_clipped():
    env,p = setup()
    r = plan_cfm(env,Field(env.config,lambda p,t,c: np.full_like(p,20)),initial_trajectory=p,steps=2)
    assert r.status == 'unsafe_path' and r.diagnostics.out_of_bounds_waypoints == 2
    assert np.allclose(r.path[1:-1],p[1:-1]+20)
    assert r.diagnostics.min_barrier is None


def test_seed_reproducible():
    env,_ = setup()
    m = Field(env.config,lambda p,t,c: np.zeros_like(p))
    a,b = (plan_cfm(env,m,seed=99,steps=2) for _ in range(2))
    assert np.array_equal(a.history,b.history)
    assert not np.array_equal(a.history,plan_cfm(env,m,seed=98,steps=2).history)


def test_nonfinite_failure_keeps_partial_history(tmp_path):
    env,p = setup()
    m = Field(env.config,lambda p,t,c: np.zeros_like(p) if t==0 else np.full_like(p,np.nan))
    r = plan_cfm(env,m,initial_trajectory=p,steps=4)
    assert r.status == 'nonfinite_velocity' and r.path is None and r.completed_steps == 1
    save_result(tmp_path/'run',env,r,{'seed':99})
    data = np.load(tmp_path/'run'/'rollout.npz',allow_pickle=False)
    assert data['final_trajectory'].shape == (0,2)
    assert json.loads((tmp_path/'run'/'summary.json').read_text())['status'] == r.status


def test_saved_successful_rollout(tmp_path):
    env,p=setup()
    r=plan_cfm(env,Field(env.config,lambda p,t,c: np.zeros_like(p)),initial_trajectory=p,steps=3)
    save_result(tmp_path/'run',env,r,{'seed':99})
    with np.load(tmp_path/'run'/'rollout.npz',allow_pickle=False) as data:
        assert np.array_equal(data['history'],r.history)
        assert np.array_equal(data['initial_trajectory'],p)
        assert np.array_equal(data['final_trajectory'],r.path)
    assert len((tmp_path/'run'/'diagnostics.csv').read_text().splitlines()) == 5
    with pytest.raises(FileExistsError):
        save_result(tmp_path/'run',env,r,{})


def test_condition_canonical_order():
    env,_=setup([Obstacle(7,7,.4),Obstacle(2,2,.3)])
    c=environment_condition(env)
    assert np.array_equal(c[:10],[1,1,9,1,2,2,.3,7,7,.4])
    assert np.array_equal(c[-5:],[1,1,0,0,0])


@pytest.mark.parametrize('steps',[0,-1,1.5])
def test_bad_steps(steps):
    env,p=setup()
    with pytest.raises(ValueError):
        plan_cfm(env,Field(env.config,lambda p,t,c: p),steps=steps)


def test_reject_incompatible_model():
    env,p=setup()
    with pytest.raises(ValueError,match='mismatch'):
        plan_cfm(env,Field(replace(env.config,safety_margin=.4),lambda p,t,c: p))


def test_invalid_initial():
    env,p=setup()
    m=Field(env.config,lambda p,t,c: p)
    p[1]=[-1,1]
    with pytest.raises(ValueError,match='initial waypoints'):
        plan_cfm(env,m,initial_trajectory=p)
