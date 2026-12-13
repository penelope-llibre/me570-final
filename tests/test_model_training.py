from dataclasses import replace
from pathlib import Path
import json
import numpy as np
import pytest
import torch
from config import DEFAULT_CONFIG
from dataset import ExpertDataset
from flow_matching import make_flow_batch
from model import FlowMatchingModel, load_model
from train import parser, train, run_epoch, tensors, overfit_check, fixed_pairs

ROOT = Path(__file__).resolve().parents[1]

@pytest.fixture(scope='module')
def dataset():
    return ExpertDataset.load(ROOT/'data/smoke100', 'train')

@pytest.fixture(scope='module', autouse=True)
def threads():
    old = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(old)


def test_default_dimensions_and_parameters():
    m = FlowMatchingModel(DEFAULT_CONFIG)
    assert m.input_dim == 149 and m.output_dim == 124
    assert sum(p.numel() for p in m.parameters()) == 201852
    assert m(torch.zeros(8,149)).shape == (8,124)


def test_normalization():
    m = FlowMatchingModel(DEFAULT_CONFIG)
    x = torch.zeros(149)
    x[:124] = 5
    x[124] = .6
    x[125:129] = 10
    x[129:132] = torch.tensor([4,6,1])
    x[144] = 1
    y = m.normalize_inputs(x)
    torch.testing.assert_close(y[:124], torch.full((124,), .5))
    torch.testing.assert_close(y[124:132], torch.tensor([.6,1,1,1,1,.4,.6,.1]))
    torch.testing.assert_close(y[132:], x[132:])


def test_shifted_workspace_padding():
    m = FlowMatchingModel(replace(DEFAULT_CONFIG, x_min=2, x_max=12, y_min=-3,y_max=7))
    x = torch.zeros(149)
    y = m.normalize_inputs(x)
    assert torch.all(y[129:144] == 0)


def test_bad_dimensions():
    with pytest.raises(ValueError):
        FlowMatchingModel(DEFAULT_CONFIG)(torch.zeros(148))


def test_velocity_reconstruction(dataset):
    b = make_flow_batch(dataset, [0], np.random.default_rng(8))
    m = FlowMatchingModel(dataset.config)
    v = m.predict_velocity(b.tau_t[0], b.t[0,0], b.condition[0])
    assert v.shape == (64,2)
    np.testing.assert_array_equal(v[[0,-1]], 0)
    expected = m(torch.tensor(b.inputs, dtype=torch.float32)).detach().numpy().reshape(-1,2)
    np.testing.assert_allclose(v[1:-1],expected, atol=1e-6)


def test_fixed_validation_pairs(dataset):
    a = fixed_pairs(dataset, 10, 32)
    b = fixed_pairs(dataset, 10, 32)
    for (x,y),(xx,yy) in zip(a,b):
        assert torch.equal(x,xx) and torch.equal(y,yy)


def test_weighted_loss():
    m = FlowMatchingModel(DEFAULT_CONFIG)
    for p in m.parameters():
        p.data.zero_()
    pairs = [(torch.zeros(2,149), torch.ones(2,124)),(torch.zeros(1,149),torch.full((1,124),2.))]
    assert run_epoch(m,pairs) == pytest.approx(2.)


def test_tiny_overfit(dataset):
    torch.manual_seed(42)
    pair = tensors(make_flow_batch(dataset,np.arange(16),np.random.default_rng(42)), 'cpu')
    check = overfit_check(dataset.config,[pair])
    assert check['passed'] and check['final_mse'] < check['initial_mse']*.1


def test_train_and_reload(tmp_path):
    out = tmp_path/'run'
    args = parser().parse_args(['--data-dir',str(ROOT/'data/smoke100'),'--output',str(out),'--epochs','3','--skip-overfit'])
    summary = train(args)
    assert summary['best_val_mse'] < summary['initial_val_mse']
    for name in ['best.pt','last.pt','history.csv','training_config.json','summary.json','loss.png','initial_validation.json']:
        assert (out/name).exists()
    m = load_model(out/'best.pt')
    checkpoint = torch.load(out/'best.pt',weights_only=True)
    settings = json.loads((out/'training_config.json').read_text())
    val = ExpertDataset.load(ROOT/'data/smoke100','val')
    pairs = fixed_pairs(val, settings['validation_pair_seed'], settings['batch_size'])
    assert run_epoch(m,pairs) == pytest.approx(checkpoint['best_val_mse'])
    assert checkpoint['epoch'] == summary['best_epoch']
    assert 'test.npz' not in settings['dataset_sha256']
    with pytest.raises(FileExistsError):
        train(args)
