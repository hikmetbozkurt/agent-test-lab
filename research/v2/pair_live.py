"""Frozen solo encoders with independently fitted task heads for the two-agent lab."""

from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
from pathlib import Path

from .lab_frames import frame
from .scenario_rules import Channel, Communication, Walk
from .solo import CELLS, OBSERVATION_SIZE, OFFSETS, SIDE
from .solo_live import load_policy

PAIR_CASES = {
    "cooperation": {"agent-pair-cooperation": "Agent 1 + Agent 2 · learned navigation heads",
                    "agent-pair-cooperation-swapped": "Agent 1 + Agent 2 · swapped roles"},
    "communication": {"agent-pair-clean": "Agent 1 + Agent 2 · clean channel",
                      "agent-pair-erased": "Agent 1 + Agent 2 · erased channel"},
}


def navigation_input(walls, goal, position):
    return tuple(cell in walls for cell in CELLS) + tuple(cell == goal for cell in CELLS) + tuple(
        cell == position for cell in CELLS
    )


def movement_context(walls, goal, position):
    row, column = position
    return ((goal[0] - row) / (SIDE - 1), (goal[1] - column) / (SIDE - 1), position == goal,
            *((row + dr, column + dc) in CELLS and (row + dr, column + dc) not in walls for dr, dc in OFFSETS))


def movement_features(policy, observations, context):
    import torch

    return torch.cat((encoded(policy, observations), context), dim=-1)


def message_input(index):
    return tuple(position == index for position in range(OBSERVATION_SIZE))


def encoded(policy, observations):
    import torch

    with torch.no_grad():
        _, hidden = policy(observations)
    return torch.cat((observations, hidden), dim=-1)


def new_heads(hidden_size, version=3):
    from torch import nn

    width = OBSERVATION_SIZE + hidden_size
    def movement():
        if version == 1:
            return nn.Linear(width, len(Walk))
        return nn.Sequential(nn.Linear(width + (7 if version >= 3 else 0), 96), nn.ReLU(), nn.Linear(96, len(Walk)))

    return nn.ModuleDict({
        "movement_1": movement(),
        "movement_2": movement(),
        "sender": nn.Linear(width, 4),
        "receiver": nn.Linear(width, 2),
    })


@dataclass(frozen=True)
class PairedPolicies:
    encoders: tuple
    heads: object
    digest: str
    seed: int
    version: int

    def _choice(self, role, head, observation, context=None):
        import torch

        with torch.inference_mode():
            tensor = torch.tensor(observation, dtype=torch.float32)
            if context is None:
                features = encoded(self.encoders[role], tensor)
            else:
                features = movement_features(self.encoders[role], tensor, torch.tensor(context, dtype=torch.float32))
            return self.heads[head](features).argmax().item()

    def move(self, role, view, goal):
        position = view.positions[role]
        context = movement_context(view.walls, goal, position) if self.version >= 3 else None
        return Walk(self._choice(role, f"movement_{role + 1}", navigation_input(view.walls, goal, position), context))

    def send(self, target):
        return self._choice(0, "sender", message_input(target))

    def receive(self, delivered):
        return self._choice(1, "receiver", message_input(0 if delivered is None else delivered + 1))


def load_adapters(path: Path, pilot):
    import torch

    raw = path.read_bytes()
    checkpoint = torch.load(BytesIO(raw), map_location="cpu", weights_only=True)
    expected = [record.digest for record in pilot.checkpoints]
    if (checkpoint["version"] not in (1, 2, 3) or checkpoint["encoders"] != expected or
            type(checkpoint["seed"]) is not int):
        raise ValueError("Task heads do not match the selected solo pair.")
    with torch.random.fork_rng(devices=[]):
        heads = new_heads(pilot.hidden_size, checkpoint["version"])
    heads.load_state_dict(checkpoint["heads"])
    return PairedPolicies(tuple(load_policy(pilot, role) for role in range(2)), heads.eval(),
                          sha256(raw).hexdigest(), checkpoint["seed"], checkpoint["version"])


def message_trial(pair, candidates, target, condition):
    channel = Channel(condition)
    episode = Communication(candidates, target=target, channel=channel)
    episode.send(None if channel is Channel.FIXED else pair.send(episode.observe_sender()))
    delivered = episode.observe_receiver().symbol
    choice = delivered if channel is Channel.FIXED else pair.receive(delivered)
    return {"target": target, "sent": episode.wire.sent, "received": delivered, "bits": episode.wire.bits,
            "choice": choice, "score": episode.commit(choice)}


def pair_message_steps(pair, candidates, target, condition):
    positions = ((2, 0), (2, 4))
    episode = Communication(candidates, target=target, channel=Channel(condition))
    yield frame(positions, "Private target assigned", "Only Agent 1 receives the target.", 0, "correct choices")
    episode.send(pair.send(episode.observe_sender()))
    wire = episode.wire
    delivered = episode.observe_receiver().symbol
    token = {} if delivered is None else {"token": {"from": "sender", "text": f"T{delivered}"}}
    yield frame(positions, "Message erased" if delivered is None else "Message delivered",
                f"Agent 1 sent T{wire.sent} · Agent 2 received " + ("nothing." if delivered is None else f"T{delivered}."),
                0, "correct choices", **token)
    choice = pair.receive(delivered)
    score = episode.commit(choice)
    yield frame((positions[0], candidates[choice]), "Choice scored",
                f"Agent 2 chose {'AB'[choice]} · target was {'AB'[target]}.",
                score, "correct choices", "correct" if score else "incorrect")
