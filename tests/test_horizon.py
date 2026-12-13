from pathlib import Path
import numpy as np
import pytest
from dataset import ExpertDataset
from flow_matching import interpolate_trajectories, make_flow_batch
from model import load_model
from train import parser, train
from inference import plan_cfm
from safe_inference import plan_safe_cfm, save_comparison
from animate_rollout import load_run

ROOT = Path(__file__).resolve().parents[1]

def test_interpolation_two():
    a = np.array([[0.,0.],[1.,2.],[4.,4.]])
    b = np.array([[0.,0.],[3.,4.],[4.,4.]])
    for t in (0.,1.,2.):
        p,v = interpolate_trajectories(a,b,t,horizon=2)
        np.testing.assert_allclose(p,a+t*(b-a)/2)
        np.testing.assert_allclose(v,(b-a)/2)
    with pytest.raises(ValueError):
        interpolate_trajectories(a,b,2.1,horizon=2)

def test_train_and_rollout_two(tmp_path):
    data = ROOT/'data'/'smoke100'
    ds = ExpertDataset.load(data,'val')
    batch = make_flow_batch(ds,np.arange(len(ds)),np.random.default_rng(99),horizon=2)
    assert np.any(batch.t > 1)
    np.testing.assert_allclose(batch.u_t,(batch.tau1-batch.tau0)/2)
    out = tmp_path/'train'
    train(parser().parse_args(['--data-dir',str(data),'--output',str(out),'--horizon','2','--epochs','1','--hidden-width','32','--skip-overfit']))
    model = load_model(out/'best.pt')
    assert model.horizon == 2
    env = ds.environment(0)
    class ZeroField:
        config = model.config
        horizon = model.horizon
        def predict_velocity(self,p,t,c):
            assert 0 <= t <= 2
            return np.zeros_like(p)
    field = ZeroField()
    a = plan_cfm(env,field,steps=4)
    b = plan_safe_cfm(env,field,steps=4,backend='active_set',alpha=1,initial_trajectory=a.initial_trajectory)
    np.testing.assert_allclose(a.times,np.linspace(0,2,5))
    np.testing.assert_allclose(b.times,a.times)
    assert b.corrections[-1].t == 1.5
    target = tmp_path/'run'
    summary = save_comparison(target,env,a,b,{'steps':4,'horizon':2,'dt':.5})
    assert summary['alpha_dt'] == .5
    assert load_run(target/'cfm')['horizon'] == 2
    result = plan_cfm(env,model,steps=4)
    assert result.times[-1] == 2
