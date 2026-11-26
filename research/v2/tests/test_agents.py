import torch

from research.v2.agents import build_agent_pair


def test_pair_reconstructs_from_seeds_without_advancing_global_rng():
    rng_before = torch.random.get_rng_state()
    first, second = build_agent_pair(5, 3, seeds=(17, 41))
    assert torch.equal(torch.random.get_rng_state(), rng_before)

    repeat_first, repeat_second = build_agent_pair(5, 3, seeds=(17, 41))
    for original, repeat in ((first, repeat_first), (second, repeat_second)):
        for parameter, expected in zip(original.parameters(), repeat.parameters(), strict=True):
            torch.testing.assert_close(parameter, expected, rtol=0, atol=0)
    assert any(
        not torch.equal(left, right)
        for left, right in zip(first.parameters(), second.parameters(), strict=True)
    )


def test_memory_is_explicit_and_resets_with_a_new_episode():
    agent, peer = build_agent_pair(5, 3, seeds=(17, 41))
    observation = torch.zeros(2, 5)
    with torch.no_grad():
        reset_logits, reset_memory = agent(observation)
        peer_logits, peer_memory = peer(observation)
        _, history = agent(torch.ones_like(observation))
        carried_logits, carried_memory = agent(observation, history)
        restarted_logits, restarted_memory = agent(observation)
        fresh_peer_logits, fresh_peer_memory = peer(observation)

    assert reset_logits.shape == (2, 3)
    assert reset_memory.shape == (2, 64)
    assert not torch.allclose(carried_logits, reset_logits)
    assert not torch.allclose(carried_memory, reset_memory)
    torch.testing.assert_close(restarted_logits, reset_logits)
    torch.testing.assert_close(restarted_memory, reset_memory)
    torch.testing.assert_close(fresh_peer_logits, peer_logits)
    torch.testing.assert_close(fresh_peer_memory, peer_memory)


def test_one_agent_can_take_an_optimizer_step_in_isolation():
    agent, peer = build_agent_pair(5, 3, seeds=(17, 41), hidden_size=8)
    optimizer = torch.optim.SGD(agent.parameters(), lr=0.1)
    observation = torch.ones(5)
    with torch.no_grad():
        agent_before, memory = agent(observation)
        peer_before, _ = peer(observation)

    logits, _ = agent(observation, memory)
    logits[0].backward()
    optimizer.step()

    with torch.no_grad():
        agent_after, _ = agent(observation)
        peer_after, _ = peer(observation)
    assert memory.shape == (8,)
    assert not torch.allclose(agent_after, agent_before)
    torch.testing.assert_close(peer_after, peer_before, rtol=0, atol=0)
    assert all(parameter.grad is None for parameter in peer.parameters())
