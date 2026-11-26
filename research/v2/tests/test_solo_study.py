import json

import pytest
import torch

from research.v2.agents import build_agent_pair
from research.v2.solo import Action, OBSERVATION_SIZE, SoloEpisode, map_splits
from research.v2.solo_study import evaluate, main, train


def test_random_evaluation_replays_against_the_same_map():
    _, maps = map_splits()
    results = evaluate(None, maps[:3], seed=9)
    assert results == evaluate(None, maps[:3], seed=9)
    episode = SoloEpisode(maps[0])
    for recorded in results["example"]["steps"]:
        step = episode.step(Action[recorded["action"]])
        assert list(step.position) == recorded["position"]
        assert step.blocked == recorded["blocked"]
        assert step.reward == recorded["reward"]
        assert step.outcome == recorded["outcome"]
    assert episode.outcome in ("success", "timeout")
    assert results["episodes"] == 3


def test_trial_and_error_updates_one_agent_without_touching_its_peer():
    maps, _ = map_splits()
    agent, peer = build_agent_pair(OBSERVATION_SIZE, len(Action), seeds=(17, 41))
    original = [parameter.detach().clone() for parameter in agent.parameters()]
    peer_before = [parameter.detach().clone() for parameter in peer.parameters()]

    stats = train(agent, maps[:4], seed=20, updates=1, batch_size=4)

    assert len(stats) == 1
    assert any(
        not torch.equal(before, after)
        for before, after in zip(original, agent.parameters(), strict=True)
    )
    for before, after in zip(peer_before, peer.parameters(), strict=True):
        torch.testing.assert_close(before, after, rtol=0, atol=0)


def test_cli_records_paired_controls_and_a_checkpoint_per_agent(tmp_path):
    output = tmp_path / "solo"
    original_threads = torch.get_num_threads()
    try:
        main(["--output", str(output), "--updates", "1", "--batch-size", "4"])
    finally:
        torch.set_num_threads(original_threads)

    report = json.loads((output / "report.json").read_text(encoding="utf-8"))
    assert report["provenance"] == "recorded"
    assert report["random"]["episodes"] == 96
    assert len(report["heldOutMaps"]) == 96
    for label, result in report["agents"].items():
        assert result["before"]["episodes"] == result["after"]["episodes"] == 96
        assert result["after"]["example"]["mapIndex"] == report["random"]["example"]["mapIndex"]
        assert result["checkpoint"] == f"{label}.pt"
        assert (output / result["checkpoint"]).is_file()
    with pytest.raises(FileExistsError):
        main(["--output", str(output), "--updates", "1"])
