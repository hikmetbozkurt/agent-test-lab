"""Run a CPU pilot comparing solo GRU navigation against untrained controls."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from statistics import fmean

import torch
from torch import Tensor

from .agents import RecurrentAgent, build_agent_pair
from .solo import Action, Grid, HORIZON, OBSERVATION_SIZE, SoloEpisode, Step, map_splits

DISCOUNT = 0.98
SHAPING_WEIGHT = 0.12
ENTROPY_WEIGHT = 0.01
LEARNING_RATE = 0.003
AGENT_SEEDS = (17, 41)
MAP_SEED = 704
RANDOM_SEED = 972


def _observations(episodes: list[SoloEpisode]) -> Tensor:
    return torch.tensor([episode.observation() for episode in episodes], dtype=torch.float32)


def _train_batch(agent: RecurrentAgent, episodes: list[SoloEpisode], rng: torch.Generator) -> Tensor:
    memory = None
    rewards, active_steps, log_probabilities, entropies = [], [], [], []
    for _ in range(HORIZON):
        active = [episode.outcome is None for episode in episodes]
        if not any(active):
            break
        logits, memory = agent(_observations(episodes), memory)
        log_probs = logits.log_softmax(dim=-1)
        probabilities = log_probs.exp()
        choices = torch.multinomial(probabilities.detach(), 1, generator=rng)
        log_probabilities.append(log_probs.gather(1, choices).squeeze(1))
        entropies.append(-(probabilities * log_probs).sum(dim=1))
        active_steps.append(torch.tensor(active))

        turn_rewards = []
        for episode, action, running in zip(episodes, choices.flatten().tolist(), active, strict=True):
            if not running:
                turn_rewards.append(0.0)
                continue
            distances = episode.grid.distances()
            prior_potential = -distances[episode.position]
            step = episode.step(Action(action))
            next_potential = -distances[step.position] if step.outcome is None else 0
            turn_rewards.append(step.reward + SHAPING_WEIGHT * (DISCOUNT * next_potential - prior_potential))
        rewards.append(torch.tensor(turn_rewards, dtype=torch.float32))

    discounted = torch.zeros_like(rewards[-1])
    returns = []
    for reward in reversed(rewards):
        discounted = reward + DISCOUNT * discounted
        returns.append(discounted)
    active_mask = torch.stack(active_steps)
    values = torch.stack(list(reversed(returns)))[active_mask]
    advantages = (values - values.mean()) / values.std(unbiased=False).clamp_min(1e-8)
    policy_loss = -(torch.stack(log_probabilities)[active_mask] * advantages).mean()
    return policy_loss - ENTROPY_WEIGHT * torch.stack(entropies)[active_mask].mean()


def train(
    agent: RecurrentAgent, maps: tuple[Grid, ...], *, seed: int, updates: int, batch_size: int
) -> list[float]:
    """Optimize one agent from sampled actions and shaped training rewards."""
    if not maps or updates < 1 or batch_size < 1:
        raise ValueError("training requires maps, positive updates and positive batch size")
    map_rng = Random(seed)
    action_rng = torch.Generator(device="cpu").manual_seed(seed)
    optimizer = torch.optim.AdamW(agent.parameters(), lr=LEARNING_RATE)
    successes = []
    for _ in range(updates):
        episodes = [SoloEpisode(grid) for grid in map_rng.choices(maps, k=batch_size)]
        optimizer.zero_grad()
        loss = _train_batch(agent, episodes, action_rng)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(agent.parameters(), 1.0)
        optimizer.step()
        successes.append(fmean(episode.outcome == "success" for episode in episodes))
    return successes


def _step_record(step: Step) -> dict:
    return {
        "step": step.step,
        "action": step.action.name,
        "position": list(step.position),
        "blocked": step.blocked,
        "reward": step.reward,
        "outcome": step.outcome,
    }


@torch.inference_mode()
def evaluate(agent: RecurrentAgent | None, maps: tuple[Grid, ...], *, seed: int) -> dict:
    """Score frozen greedy logits or uniform random actions on the same episodes."""
    if not maps:
        raise ValueError("evaluation requires at least one map")
    rng = Random(seed)
    episodes = [SoloEpisode(grid) for grid in maps]
    trajectories: list[list[Step]] = [[] for _ in episodes]
    memory = None
    for _ in range(HORIZON):
        if all(episode.outcome is not None for episode in episodes):
            break
        if agent is None:
            actions = [rng.choice(tuple(Action)) for _ in episodes]
        else:
            logits, memory = agent(_observations(episodes), memory)
            actions = logits.argmax(dim=-1).tolist()
        for episode, action, trajectory in zip(episodes, actions, trajectories, strict=True):
            if episode.outcome is None:
                trajectory.append(episode.step(Action(action)))

    scores = [
        {
            "mapIndex": index,
            "outcome": episode.outcome,
            "steps": episode.steps,
            "blockedMoves": sum(step.blocked for step in trajectory),
            "reward": sum(step.reward for step in trajectory),
        }
        for index, (episode, trajectory) in enumerate(zip(episodes, trajectories, strict=True))
    ]
    return {
        "episodes": len(episodes),
        "successRate": fmean(episode.outcome == "success" for episode in episodes),
        "meanReward": fmean(score["reward"] for score in scores),
        "meanSteps": fmean(episode.steps for episode in episodes),
        "scores": scores,
        "example": {
            "mapIndex": 0,
            "steps": [_step_record(step) for step in trajectories[0]],
        },
    }


def _map_record(grid: Grid) -> dict:
    return {"start": grid.start, "goal": grid.goal, "walls": sorted(grid.walls)}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New directory for report and checkpoints")
    parser.add_argument("--updates", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=48)
    args = parser.parse_args(argv)
    if args.updates < 1 or args.batch_size < 1:
        parser.error("updates and batch-size must be positive")
    args.output.mkdir(parents=True)

    torch.set_num_threads(1)
    train_maps, held_out = map_splits(MAP_SEED)
    policies = build_agent_pair(OBSERVATION_SIZE, len(Action), seeds=AGENT_SEEDS)
    report = {
        "schemaVersion": 1,
        "experiment": "solo-navigation-pilot",
        "provenance": "recorded",
        "runId": args.output.name,
        "config": {
            "updates": args.updates,
            "batchSize": args.batch_size,
            "mapSeed": MAP_SEED,
            "randomSeed": RANDOM_SEED,
            "horizon": HORIZON,
            "actionOrder": [action.name for action in Action],
            "hiddenSize": policies[0].recurrence.hidden_size,
            "discount": DISCOUNT,
            "shapingWeight": SHAPING_WEIGHT,
            "entropyWeight": ENTROPY_WEIGHT,
            "learningRate": LEARNING_RATE,
            "torchVersion": str(torch.__version__),
            "device": "cpu",
        },
        "trainMaps": [_map_record(grid) for grid in train_maps],
        "heldOutMaps": [_map_record(grid) for grid in held_out],
        "random": evaluate(None, held_out, seed=RANDOM_SEED),
        "agents": {},
    }

    for index, (policy, seed) in enumerate(zip(policies, AGENT_SEEDS, strict=True), start=1):
        label = f"agent-{index}"
        before = evaluate(policy, held_out, seed=RANDOM_SEED)
        training_seed = seed + 1000
        wins = train(policy, train_maps, seed=training_seed, updates=args.updates, batch_size=args.batch_size)
        after = evaluate(policy, held_out, seed=RANDOM_SEED)
        checkpoint = args.output / f"{label}.pt"
        torch.save(policy.state_dict(), checkpoint)
        report["agents"][label] = {
            "seed": seed,
            "trainingSeed": training_seed,
            "trainingSuccessRateByUpdate": wins,
            "before": before,
            "after": after,
            "checkpoint": checkpoint.name,
            "checkpointSha256": sha256(checkpoint.read_bytes()).hexdigest(),
        }

    report_path = args.output / "report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Uniform random: {report['random']['successRate']:.1%} ({len(held_out)} maps)")
    for label, result in report["agents"].items():
        print(f"{label}: {result['before']['successRate']:.1%} before, {result['after']['successRate']:.1%} after")
    print(report_path)


if __name__ == "__main__":
    main()
