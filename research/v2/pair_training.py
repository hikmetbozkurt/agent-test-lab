"""Fit and package task heads locally. The verified solo checkpoints stay frozen."""

import argparse
from pathlib import Path
from random import Random

import torch
from torch import nn

from .lab_manifest import load_manifest, study_inputs
from .pair_live import (
    encoded, message_input, movement_context, movement_features, navigation_input, new_heads,
)
from .scenario_rules import Walk
from .solo import Action, CELLS, Grid
from .solo_live import load_pilot, load_policy


def train_movement(head, encoder, layouts, seed):
    rng = Random(seed)
    observations, contexts, actions = [], [], []
    shuffled = list(layouts)
    rng.shuffle(shuffled)
    for grid in shuffled:
        distances = grid.distances()
        for position in sorted(distances):
            observations.append(navigation_input(grid.walls, grid.goal, position))
            contexts.append(movement_context(grid.walls, grid.goal, position))
            choices = tuple(Action)
            if position == grid.goal:
                actions.append(Walk.WAIT)
            else:
                actions.append(min(choices, key=lambda action: distances[grid.move(position, action)]))
    features = movement_features(encoder, torch.tensor(observations, dtype=torch.float32),
                                 torch.tensor(contexts, dtype=torch.float32))
    targets = torch.tensor(actions, dtype=torch.long)
    optimizer = torch.optim.AdamW(head.parameters(), lr=0.02)
    generator = torch.Generator().manual_seed(seed)
    for _ in range(20):
        for indices in torch.randperm(len(features), generator=generator).split(512):
            loss = nn.functional.cross_entropy(head(features[indices]), targets[indices])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()


def train_channel(heads, encoders):
    sender = encoded(encoders[0], torch.tensor([message_input(i) for i in range(2)], dtype=torch.float32))
    receiver = encoded(encoders[1], torch.tensor([message_input(i) for i in range(5)], dtype=torch.float32))
    optimizer = torch.optim.AdamW([*heads["sender"].parameters(), *heads["receiver"].parameters()], lr=0.035)
    for _ in range(160):
        sent = heads["sender"](sender).softmax(dim=-1)
        response = heads["receiver"](receiver).softmax(dim=-1)
        # Optimize the exact expected shared reward for balanced private targets.
        # No symbol is assigned a meaning by the training objective.
        clean = (sent * response[1:].T).sum(dim=1).mean()
        erased = response[0].mean()
        loss = -(0.8 * clean + 0.2 * erased)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()


def movement_layouts(seed):
    manifest, _ = load_manifest()
    reserved_walls = {frozenset(map(tuple, layout["walls"]))
                      for layout in manifest["scenarios"]["cooperation"]["initial"]["layouts"]}
    train_walls = set()
    for grid in study_inputs("solo")["train"]:
        obstacles = sorted(grid.walls)
        for count in (0, 1, 2, 3):
            train_walls.add(frozenset(obstacles[:count]))
    rng = Random(seed)
    layouts = []
    for walls in sorted(train_walls - reserved_walls, key=lambda shape: (len(shape), sorted(shape))):
        free = [cell for cell in CELLS if cell not in walls]
        goals = free if not walls else rng.sample(free, 6)
        for goal in goals:
            for start in free:
                if start == goal:
                    continue
                try:
                    layouts.append(Grid(start, goal, walls))
                except ValueError:  # A wall configuration can isolate a free cell.
                    continue
                break
    return layouts


def train_heads(pilot, seed):
    encoders = tuple(load_policy(pilot, role) for role in range(2))
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        heads = new_heads(pilot.hidden_size)
    layouts = movement_layouts(seed)
    for index, encoder in enumerate(encoders):
        train_movement(heads[f"movement_{index + 1}"], encoder, layouts, seed + index)
    train_channel(heads, encoders)
    return {"version": 3, "seed": seed, "encoders": [item.digest for item in pilot.checkpoints],
            "heads": heads.state_dict()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--solo-pilot", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()
    torch.set_num_threads(1)
    pilot = load_pilot(args.solo_pilot)
    if args.output.exists():
        parser.error("Output exists. Choose a new path.")
    adapters = train_heads(pilot, args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as handle:
        torch.save(adapters, handle)
    print(args.output)


if __name__ == "__main__":
    main()
