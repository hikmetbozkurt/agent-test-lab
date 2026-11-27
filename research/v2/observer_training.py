"""Fit observation heads on training-only schedules with frozen solo encoders."""

import argparse
from pathlib import Path
from random import Random

import torch
from torch import nn

from .lab_manifest import study_inputs
from .observer_live import (
    detection_features, displacement, new_observation_heads, pad_features, prediction_features, presence_episode,
)
from .observer_protocol import read_protocol
from .pair_live import encoded, load_adapters
from .scenario_rules import CooperationView, Modeling, Walk
from .solo import CELLS, Grid
from .solo_live import load_pilot


def assignment_examples(rng, protocol):
    train = study_inputs("solo")["train"]
    reserved = {(frozenset(map(tuple, case["walls"])), frozenset(map(tuple, case["starts"])),
                 frozenset(map(tuple, case["pads"]))) for case in protocol["cooperation"]["layouts"]}
    for _ in range(2500):
        walls = rng.choice(train).walls
        walls = frozenset(rng.sample(sorted(walls), k=rng.randrange(len(walls) + 1)))
        first, second, a, b = rng.sample([cell for cell in CELLS if cell not in walls], 4)
        starts, pads = (first, second), (a, b)
        if (walls, frozenset(starts), frozenset(pads)) in reserved:
            continue
        try:
            distances = (Grid(b, a, walls).distances(), Grid(a, b, walls).distances())
        except ValueError:
            continue
        if any(pos not in metric for pos in starts for metric in distances):
            continue
        costs = (distances[0][first] + distances[1][second], distances[1][first] + distances[0][second])
        label = int(costs[1] < costs[0])
        yield CooperationView(walls, starts, pads, 12), distances, (label, 1 - label)


def detection_examples(rng):
    for _ in range(384):
        probe, replay = rng.randrange(4), rng.randrange(4)
        mirrored = rng.choice((False, True))
        trial = {"mirrored": mirrored, "donorMoves": tuple(
            ("SOUTH" if mirrored else "NORTH") if t == replay else "WAIT" for t in range(4)
        )}
        for condition in ("responsive", "yoked", "inert"):
            episode = presence_episode(condition, trial)
            observed = []
            view = episode.observe()
            for turn in range(4):
                next_view = episode.probe(Walk.EAST if turn == probe else Walk.WAIT)
                observed.append((turn == probe, next_view.positions[1] != view.positions[1]))
                view = next_view
            yield detection_features(view, observed), int(condition == "responsive")


def prediction_examples(rng, config):
    directions = [Walk[name] for name in config["modelingTrainingDirections"]]
    for _ in range(320):
        starts = tuple(rng.sample(CELLS, 2))
        episode = Modeling(walls=frozenset(), starts=starts, change_after=rng.randrange(3, 8),
                           affected_role=rng.randrange(2), disabled=rng.choice([None, *directions]))
        for _ in range(12):
            view = episode.observe()
            actions = tuple(rng.choice(tuple(Walk)) for _ in range(2))
            observed = [prediction_features(view, role, action, include_history=rng.random() >= 0.25)
                        for role, action in enumerate(actions)]
            last_predictions = tuple((view.positions[role], view.positions[1 - role]) for role in range(2))
            result = episode.step(actions, last_predictions)
            labels = tuple(displacement(old, new) for old, new in zip(view.positions, result.positions, strict=True))
            for role in range(2):
                yield role, observed[role], (labels[role], labels[1 - role])


def fit(head, encoder, rows, seed, task):
    observations = torch.tensor([row[0][0] for row in rows], dtype=torch.float32)
    context = torch.tensor([row[0][1] for row in rows], dtype=torch.float32)
    features = torch.cat((encoded(encoder, observations), context), dim=-1)
    labels = torch.tensor([row[1] for row in rows], dtype=torch.long)
    optimizer = torch.optim.AdamW(head.parameters(), lr=0.006)
    rng = torch.Generator().manual_seed(seed)
    for _ in range(26):
        for group in torch.randperm(len(rows), generator=rng).split(256):
            logits = head(features[group])
            expected = labels[group]
            if task == "predict":
                logits = logits.reshape(-1, 5)
                expected = expected.reshape(-1)
            loss = nn.functional.cross_entropy(logits, expected)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()


def train(pair):
    protocol, digest = read_protocol()
    rng = Random(pair.seed + protocol["policies"]["presenceSplitSeed"])
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(pair.seed + 9000)
        heads = new_observation_heads(pair.encoders[0].recurrence.hidden_size)
    pads = list(assignment_examples(rng, protocol))
    detections = list(detection_examples(rng))
    predictions = list(prediction_examples(rng, protocol["policies"]))
    for role, encoder in enumerate(pair.encoders):
        pad_rows = [(pad_features(view, role, distances=distances), labels[role]) for view, distances, labels in pads]
        prediction_rows = [(item, label) for actor, item, label in predictions if actor == role]
        for task, rows in (("pad", pad_rows), ("detect", detections), ("predict", prediction_rows)):
            fit(heads[f"{task}_{role}"], encoder, rows, pair.seed + role, task)
    return {"version": 1, "pair": pair.digest, "protocol": digest, "seed": pair.seed, "heads": heads.state_dict()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--solo-pilot", type=Path, required=True)
    parser.add_argument("--pair-adapters", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new checkpoint path.")
    torch.set_num_threads(1)
    pair = load_adapters(args.pair_adapters, load_pilot(args.solo_pilot))
    checkpoint = train(pair)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as handle:
        torch.save(checkpoint, handle)
    print(args.output)


if __name__ == "__main__":
    main()
