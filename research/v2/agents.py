"""Recurrent PyTorch policies for discrete-action scenarios."""

import torch
from torch import Tensor, nn


class RecurrentAgent(nn.Module):
    """Map a local observation and private episode memory to action logits."""

    def __init__(self, observation_size: int, action_count: int, hidden_size: int = 64):
        super().__init__()
        self.recurrence = nn.GRUCell(observation_size, hidden_size)
        self.action_head = nn.Linear(hidden_size, action_count)

    def forward(self, observation: Tensor, memory: Tensor | None = None) -> tuple[Tensor, Tensor]:
        """Return logits and next memory for one observation or a batch.

        Pass None at reset and carry the returned memory only within the same
        agent's episode. The policy keeps no per-episode state internally.
        """
        next_memory = self.recurrence(observation, memory)
        return self.action_head(next_memory), next_memory


def build_agent_pair(
    observation_size: int,
    action_count: int,
    *,
    seeds: tuple[int, int],
    hidden_size: int = 64,
) -> tuple[RecurrentAgent, RecurrentAgent]:
    """Initialize two separately seeded CPU policies before starting rollout workers."""
    seed_a, seed_b = seeds
    with torch.random.fork_rng(devices=[]), torch.device("cpu"):
        torch.random.default_generator.manual_seed(seed_a)
        agent_a = RecurrentAgent(observation_size, action_count, hidden_size)
        torch.random.default_generator.manual_seed(seed_b)
        agent_b = RecurrentAgent(observation_size, action_count, hidden_size)
    return agent_a, agent_b
