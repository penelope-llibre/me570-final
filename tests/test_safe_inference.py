from dataclasses import replace
import json
import numpy as np
import pytest
from config import DEFAULT_CONFIG
from environment import Environment, Obstacle
from inference import plan_cfm
from safe_inference import plan_safe_cfm, save_comparison
from cbf import CBFResult, CBFController


class Field:
    def __init__(self,config,func): self.config,self.func=config,func
    def predict_velocity(self,p,t,c): return self.func(p,t,c)


def setup(obstacles=()):
    c=replace(DEFAULT_CONFIG,num_waypoints=4)
    return Environment(obstacles,[1,1],[9,1],c),np.array([[1.,1.],[3.,1.],[7.,1.],[9.,1.]])


def safe(env,m,**kwargs): return plan_safe_cfm(env,m,backend='active_set',**kwargs)


def test_no_obstacle_matches_baseline():
    env,p=setup(); m=Field(env.config,lambda p,t,c:np.ones_like(p))
    a=plan_cfm(env,m,initial_trajectory=p); b=safe(env,m,initial_trajectory=p)
    assert np.array_equal(a.history,b.history) and b.success and b.solver_calls==0
    assert np.array_equal(b.history[:,[0,-1]],a.history[:,[0,-1]])


def test_cbf_avoids_waypoint_violation():
    env,p=setup([Obstacle(5,5,.8)]); p[1]=[6.,5.]
    def field(p,t,c):
        v=np.zeros_like(p); v[1]=[-2,0]; return v
    m=Field(env.config,field)
    a=plan_cfm(env,m,initial_trajectory=p); b=safe(env,m,initial_trajectory=p)
    assert a.diagnostics.obstacle_violating_waypoints==1
    assert b.completed_steps==100 and b.diagnostics.obstacle_violating_waypoints==0
    assert b.solver_calls==100 and b.solver_failures==0
    assert np.min([env.barrier_values(q).min() for state in b.history for q in state])>=-1e-7
    np.testing.assert_allclose(b.path[1],p[1])
    assert np.array_equal(b.initial_trajectory,a.initial_trajectory)


def test_segment_collision_still_possible():
    env,p=setup([Obstacle(5,1,.5)]); m=Field(env.config,lambda p,t,c:np.zeros_like(p))
    b=safe(env,m,initial_trajectory=p)
    assert b.status=='unsafe_path' and b.diagnostics.unsafe_segments==1 and b.diagnostics.unsafe_waypoints==0


def test_walls_not_enforced():
    env,p=setup(); b=safe(env,Field(env.config,lambda p,t,c:np.full_like(p,20)),initial_trajectory=p,steps=2)
    assert b.status=='unsafe_path' and b.diagnostics.out_of_bounds_waypoints==2


def test_qp_failure_aborts_entire_step(monkeypatch):
    env,p=setup([Obstacle(5,5,.8)])
    monkeypatch.setattr(CBFController,'solve',lambda *a:CBFResult(None,'solver_failure',None,None,True,'infeasible'))
    b=safe(env,Field(env.config,lambda p,t,c:np.ones_like(p)),initial_trajectory=p)
    assert b.status=='cbf_solver_failure' and b.path is None and b.completed_steps==0
    assert b.solver_failures==1 and b.corrections[0].failed_waypoint==1
    assert np.array_equal(b.history[0],p)


def test_nonfinite_velocity_stops():
    env,p=setup(); b=safe(env,Field(env.config,lambda p,t,c:np.full_like(p,np.nan)),initial_trajectory=p)
    assert b.status=='nonfinite_velocity' and b.path is None


def test_seed_99_and_saved_comparison(tmp_path):
    env,p=setup(); m=Field(env.config,lambda p,t,c:np.zeros_like(p))
    a=plan_cfm(env,m,seed=99,steps=3); b=safe(env,m,seed=99,steps=3)
    assert np.array_equal(a.history,b.history)
    output=tmp_path/'run'; summary=save_comparison(output,env,a,b,{'steps':3,'seed':99})
    assert summary['identical_initial'] and summary['solver_failures']==0
    assert json.loads((output/'comparison.json').read_text())['alpha']==5
    assert len((output/'corrections.csv').read_text().splitlines())==4
    with pytest.raises(FileExistsError): save_comparison(output,env,a,b,{'steps':3})
