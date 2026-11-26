from hashlib import sha256
from itertools import combinations

import numpy as np
import pytest
import torch

from research.data import DATA, MatchingData
from research.experiment import RUNS, load_model, pool, validation
from research.models import Team

torch.set_num_threads(1)
torch.backends.mkldnn.enabled = False


def test_hard_channel_and_private_weights():
    torch.manual_seed(5)
    model = Team(8,3)
    left,right = model
    assert not {p.data_ptr() for p in left.parameters()} & {p.data_ptr() for p in right.parameters()}
    for direction in (0,1):
        caller,callee = model[direction],model[1-direction]
        sensor = torch.randn(8,3,128)
        choices = torch.randn(8,4,3,128)
        symbols,ids = caller.emit(caller.encode(sensor),.8)
        assert symbols.shape==(8,3,8)
        assert torch.equal(symbols,torch.nn.functional.one_hot(ids,8).float())
        loss = torch.nn.functional.cross_entropy(callee.choose(callee.encode(choices),symbols),torch.arange(8)%4)
        loss.backward()
        assert caller.policy.weight.grad.abs().sum()>0
        assert callee.incoming[0].weight.grad.abs().sum()>0
    model.eval()
    e = left.encode(sensor)
    assert torch.equal(left.emit(e)[1],left.emit(e)[1])


@pytest.mark.skipif(not DATA.exists(),reason="prepare the original UCI archive first")
def test_aligned_data_subjects_and_balanced_candidate_construction():
    with np.load(DATA) as data:
        signals = data["signals"]
        assert signals.shape==(5155,2,3,128)
        assert np.isfinite(signals).all()
        assert np.max(np.abs(signals[data["splits"]==0].mean(axis=(0,3))))<1e-4
        subjects = [set(data["subjects"][data["splits"]==i]) for i in range(3)]
        assert all(not a&b for a,b in combinations(subjects,2))
        assert subjects[2]=={2,4,9,10,12,13,18,20,24}
        halves = [sha256(window[...,start:start+64].tobytes()).hexdigest() for window in signals for start in (0,64)]
        assert len(set(halves))==len(halves)
    samples = MatchingData()
    for split in range(3):
        for hard,rows in zip((False,True),pool(samples,split,81701)):
            target,options,answer = rows
            assert np.array_equal(target,options[np.arange(len(target)),answer])
            assert all(len(set(row))==4 for row in options)
            assert (samples.subjects[options]==samples.subjects[target,None]).all()
            count = np.bincount(answer,minlength=4)
            assert max(count)-min(count)<=1
            active = samples.activities[options]
            if hard:
                assert (active==active[:,:1]).all()
            else:
                assert all(len(set(row))==4 for row in active)
            tensors = samples.input(options[:4],1)
            assert tensors.shape==(4,4,3,128)
    assert all(np.array_equal(a,b) for a,b in zip(samples.episodes(2,True,47),samples.episodes(2,True,47)))


@pytest.mark.skipif(not (RUNS/"main-17"/"best.pt").exists(),reason="train main seed 17 first")
def test_checkpoint_reloads_with_identical_validation():
    data = MatchingData()
    checkpoint = RUNS/"main-17"/"best.pt"
    episodes = pool(data,1,81701)
    first = validation(load_model(checkpoint,"cpu"),data,episodes,True)
    second = validation(load_model(checkpoint,"cpu"),data,episodes,True)
    assert first==second
