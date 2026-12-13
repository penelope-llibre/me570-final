import csv
from dataclasses import replace
import json

import numpy as np
import pytest

from astar import AStarResult
from config import DEFAULT_CONFIG
from dataset import (ExpertDataset, encode_obstacles, layout_id, make_sample,
                     resample_path, split_indices, validate_dataset)
from environment import Environment, Obstacle
from generate_data import generate_dataset


def test_straight_resampling():
    path = resample_path([[1, 2], [2, 2], [9, 2]], 64)
    assert path.shape == (64, 2)
    np.testing.assert_allclose(path[:,0], np.linspace(1,9,64))
    np.testing.assert_array_equal(path[[0,-1]], [[1,2],[9,2]])


def test_arc_length_not_waypoint_index():
    out = resample_path([[0,0],[1,0],[1,3]], 5)
    np.testing.assert_array_equal(out, [[0,0],[1,0],[1,1],[1,2],[1,3]])


def test_duplicate_points():
    out = resample_path([[1,1],[1,1],[3,1],[3,1]], 3)
    np.testing.assert_array_equal(out, [[1,1],[2,1],[3,1]])


def test_zero_length():
    np.testing.assert_array_equal(resample_path([[2,3]], 64), np.tile([2,3], (64,1)))


@pytest.mark.parametrize('path,n', [([],64), ([[1,2,3]],64), ([[np.nan,2]],64), ([[1,2]],1)])
def test_bad_resampling_inputs(path,n):
    with pytest.raises(ValueError):
        resample_path(path,n)


def test_resampling_unsafe_corner_rejected():
    env = Environment([Obstacle(5,5,.8)], [3,5], [7,5])
    raw = np.array([[3,5],[3,7],[7,7],[7,5]])
    assert env.is_path_safe(raw)
    assert not env.is_path_safe(resample_path(raw,2))
    with pytest.raises(ValueError, match='unsafe_resampled_path'):
        make_sample(env, raw, 1, 2)


def test_invalid_expert_rejected():
    env = Environment([], [0,0], [1,1])
    with pytest.raises(ValueError, match='invalid_expert_path'):
        make_sample(env, [[0,0],[2,2]], 1)


def test_mask_padding_order_and_layout_id():
    a, b = Obstacle(6,6,.5), Obstacle(2,2,.9)
    env = Environment([a,b], [0,0], [10,10])
    rows, mask = encode_obstacles(env)
    np.testing.assert_array_equal(rows, [[2,2,.9],[6,6,.5],[0,0,0],[0,0,0],[0,0,0]])
    np.testing.assert_array_equal(mask, [True,True,False,False,False])
    other, other_mask = encode_obstacles(Environment([b,a], [0,1], [10,9]))
    assert layout_id(rows, mask) == layout_id(other, other_mask)
    assert layout_id(rows, mask) != layout_id(rows[:1], np.array([True]))


def test_no_obstacles():
    rows, mask = encode_obstacles(Environment())
    assert rows.shape == (5,3) and not mask.any() and not rows.any()


def test_capacity_error():
    with pytest.raises(ValueError):
        encode_obstacles(Environment([Obstacle(3,3,.5)]), 0)


@pytest.mark.parametrize('size,counts', [(100,(80,10,10)), (10000,(8000,1000,1000)), (1,(1,0,0)), (17,(13,2,2)), (0,(0,0,0))])
def test_split_partition(size,counts):
    splits = split_indices(size, np.random.default_rng(42))
    assert tuple(map(len,splits.values())) == counts
    np.testing.assert_array_equal(np.sort(np.concatenate(list(splits.values()))), np.arange(size))


def test_reproducible_roundtrip(tmp_path):
    a,b = tmp_path/'a',tmp_path/'b'
    c = replace(DEFAULT_CONFIG, seed=17, grid_resolution=.2)
    ma = generate_dataset(a,10,c,progress_every=0)
    mb = generate_dataset(b,10,c,progress_every=0)
    assert ma['status_counts'] == mb['status_counts']
    assert validate_dataset(a) == {'train':8,'val':1,'test':1}
    for split in ('train','val','test'):
        x,y = ExpertDataset.load(a,split),ExpertDataset.load(b,split)
        for k in x.arrays:
            np.testing.assert_array_equal(x.arrays[k], y.arrays[k])
        assert x.environment(0).is_path_safe(x[0]['trajectory'])
    with pytest.raises(FileExistsError):
        generate_dataset(a,10,c)


def test_empty_split_shape(tmp_path):
    out = tmp_path/'single'
    generate_dataset(out,1,progress_every=0)
    assert ExpertDataset.load(out,'val').arrays['trajectory'].shape == (0,64,2)


def test_attempt_limit_and_failure_log(tmp_path, monkeypatch):
    monkeypatch.setattr('generate_data.plan_astar', lambda env: AStarResult(None,'no_path',1,.001))
    out = tmp_path/'failed'
    with pytest.raises(RuntimeError, match='Attempt limit'):
        generate_dataset(out,2,max_attempts=3,progress_every=0)
    meta = json.loads((out/'manifest.json').read_text())
    assert not meta['complete'] and meta['status_counts'] == {'astar_no_path':3}
    with (out/'attempts.csv').open() as f:
        assert len(list(csv.DictReader(f))) == 3
    with pytest.raises(ValueError, match='Incomplete'):
        ExpertDataset.load(out)


def test_duplicate_layout_not_accepted(tmp_path, monkeypatch):
    env = Environment([Obstacle(5,5,.5)],[1,1],[2,1])
    monkeypatch.setattr('generate_data.Environment.random', lambda *args,**kwargs: env)
    monkeypatch.setattr('generate_data.plan_astar', lambda env: AStarResult(np.array([env.start,env.goal]),'success',1,.001))
    out = tmp_path/'dup'
    with pytest.raises(RuntimeError,match='Attempt limit'):
        generate_dataset(out,2,max_attempts=3,progress_every=0)
    meta = json.loads((out/'manifest.json').read_text())
    assert meta['status_counts'] == {'accepted':1,'duplicate_environment':2}


def test_unsafe_resampled_logged(tmp_path, monkeypatch):
    c = replace(DEFAULT_CONFIG,num_waypoints=2)
    env = Environment([Obstacle(5,5,.8)],[3,5],[7,5],c)
    monkeypatch.setattr('generate_data.Environment.random', lambda *args,**kwargs: env)
    monkeypatch.setattr('generate_data.plan_astar', lambda env: AStarResult(np.array([[3,5],[3,7],[7,7],[7,5]]),'success',1,.001))
    out = tmp_path/'unsafe'
    with pytest.raises(RuntimeError,match='Attempt limit'):
        generate_dataset(out,1,c,max_attempts=1,progress_every=0)
    assert json.loads((out/'manifest.json').read_text())['status_counts'] == {'unsafe_resampled_path':1}


def test_cross_split_leakage_detected(tmp_path):
    out = tmp_path/'leak'
    generate_dataset(out,10,progress_every=0)
    train = ExpertDataset.load(out,'train').arrays
    np.savez_compressed(out/'test.npz', **{k:v[:1] for k,v in train.items()})
    with pytest.raises(ValueError, match='Duplicate'):
        validate_dataset(out)
