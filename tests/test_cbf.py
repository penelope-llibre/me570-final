import numpy as np
import pytest
from cbf import barrier_terms, CBFController, correct_velocity
from environment import Environment, Obstacle


def env1():
    return Environment([Obstacle(5,5,.8)])


def test_barrier_gradient():
    env=env1(); p=np.array([6.5,5.3]); h,g=barrier_terms(p,env)
    np.testing.assert_allclose(h,env.barrier_values(p))
    for j in range(2):
        d=np.eye(2)[j]*1e-5
        np.testing.assert_allclose(g[:,j],(barrier_terms(p+d,env)[0]-barrier_terms(p-d,env)[0])/2e-5,rtol=1e-8)


@pytest.mark.parametrize('v,expected', [([1,2],[1,2]),([0,2],[0,2]),([-3,2],[0,2]),([-3,0],[0,0])])
def test_boundary_projection(v,expected):
    r=correct_velocity([6,5],v,env1(),backend='active_set')
    assert r.success and r.min_residual>=-1e-7
    np.testing.assert_allclose(r.velocity,expected,atol=1e-12)
    assert r.solver_called == (v[0]<0)


@pytest.mark.parametrize('alpha',[.5,1,5,10])
def test_alpha_and_distance(alpha):
    r=correct_velocity([7,5],[-20,2],env1(),alpha,backend='active_set')
    np.testing.assert_allclose(r.velocity,[-3*alpha/4,2])


def test_two_active_constraints():
    env=Environment([Obstacle(5,5,.8),Obstacle(6,4,.8)])
    r=correct_velocity([6,5],[-3,-4],env,backend='active_set')
    np.testing.assert_allclose(r.velocity,[0,0],atol=1e-10)
    assert r.min_residual>=-1e-7


def test_no_obstacles():
    r=correct_velocity([1,1],[-4,8],Environment(),backend='active_set')
    assert r.success and r.min_residual is None and r.correction_norm==0


def test_infeasible_at_obstacle_center():
    r=correct_velocity([5,5],[1,2],env1(),backend='active_set')
    assert not r.success and r.velocity is None


@pytest.mark.parametrize('alpha',[0,-1,np.nan,np.inf])
def test_invalid_alpha(alpha):
    with pytest.raises(ValueError): CBFController(env1(),alpha,backend='active_set')


def test_random_qps_against_scipy():
    scipy=pytest.importorskip('scipy.optimize')
    rng=np.random.default_rng(99)
    env=Environment([Obstacle(3,4,.9),Obstacle(5,5,.8),Obstacle(7,7,.6)])
    ctl=CBFController(env,backend='active_set')
    for _ in range(50):
        p=env.sample_free_point(rng); v=rng.normal(0,20,2)
        h,A=barrier_terms(p,env); b=5*h
        r=ctl.solve(p,v)
        ref=scipy.minimize(lambda u:.5*np.sum((u-v)**2),np.zeros(2),jac=lambda u:u-v,
                           constraints=[{'type':'ineq','fun':lambda u:A@u+b,'jac':lambda u:A}],
                           method='SLSQP',options={'ftol':1e-10,'maxiter':200})
        assert r.success and r.min_residual>=-1e-7
        assert np.min(A@ref.x+b)>=-1e-5
        np.testing.assert_allclose(r.velocity,ref.x,atol=1e-5)


def test_cvxpy_osqp_agrees_with_active_set():
    cp=pytest.importorskip('cvxpy')
    if 'OSQP' not in cp.installed_solvers(): pytest.skip('OSQP unavailable')
    env=Environment([Obstacle(5,5,.8),Obstacle(6,4,.8)])
    a=CBFController(env,backend='active_set'); b=CBFController(env,backend='cvxpy')
    for v in [[1,2],[-3,-4],[-2,3],[3,-2]]:
        r,s=a.solve([6,5],v),b.solve([6,5],v)
        assert r.success and s.success
        np.testing.assert_allclose(r.velocity,s.velocity,atol=1e-6)
