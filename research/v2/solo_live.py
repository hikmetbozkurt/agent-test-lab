"""Validated CPU inference from the archived, independently trained solo pair."""

from collections.abc import Iterator
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

from .lab_manifest import load_manifest, study_inputs
from .solo import Action, Grid, HORIZON, OBSERVATION_SIZE, SoloEpisode

SOLO_CASES = {"agent-1-live": "Agent 1", "agent-2-live": "Agent 2"}


@dataclass(frozen=True)
class SoloCheckpoint:
    model_bytes: bytes
    digest: str
    seed: int
    training_seed: int


@dataclass(frozen=True)
class SoloPilot:
    maps: tuple[Grid, ...]
    checkpoints: tuple[SoloCheckpoint, SoloCheckpoint]
    hidden_size: int

    def select_map(self, seed: int) -> tuple[str, Grid]:
        index = (seed - 17) % len(self.maps)
        return f"solo-evaluation-{index + 1:02}", self.maps[index]


def load_pilot(directory: Path) -> SoloPilot:
    """Verify the training record and both hashes without importing PyTorch."""
    report = json.loads((directory / "report.json").read_text(encoding="utf-8"))
    config = report["config"]
    manifest, _ = load_manifest()
    if (
        report["experiment"] != "solo-navigation-pilot"
        or config["mapSeed"] != manifest["seeds"]["layout"]
        or config["actionOrder"] != [action.name for action in Action]
        or config["horizon"] != HORIZON
        or config["hiddenSize"] != 64
    ):
        raise ValueError("Checkpoint configuration does not match the solo scenario.")

    checkpoints = []
    for index in range(1, 3):
        agent_id = f"agent-{index}"
        record = report["agents"][agent_id]
        name = f"{agent_id}.pt"
        model_bytes = (directory / name).read_bytes()
        digest = sha256(model_bytes).hexdigest()
        if record["checkpoint"] != name or record["checkpointSha256"] != digest:
            raise ValueError(f"{agent_id} checkpoint hash does not match the pilot report.")
        checkpoints.append(SoloCheckpoint(model_bytes, digest, record["seed"], record["trainingSeed"]))
    for field in ("digest", "seed", "training_seed"):
        if getattr(checkpoints[0], field) == getattr(checkpoints[1], field):
            raise ValueError(f"Pilot policies must have distinct {field} values.")

    maps = study_inputs("solo")["evaluation"]
    exposed = {Grid(tuple(record["start"]), tuple(record["goal"]), frozenset(map(tuple, record["walls"])))
               for record in report["trainMaps"] + report["heldOutMaps"]}
    if set(maps) & exposed:
        raise ValueError("An evaluation map overlaps the pilot report.")
    return SoloPilot(maps, tuple(checkpoints), config["hiddenSize"])


def load_policy(pilot: SoloPilot, index: int):
    import torch

    from .agents import RecurrentAgent

    weights = torch.load(BytesIO(pilot.checkpoints[index].model_bytes), map_location="cpu", weights_only=True)
    with torch.random.fork_rng(devices=[]):
        policy = RecurrentAgent(OBSERVATION_SIZE, len(Action), pilot.hidden_size)
    policy.load_state_dict(weights)
    return policy.eval()


def agent_actions(pilot: SoloPilot, episode: SoloEpisode, index: int) -> Iterator[Action]:
    """Keep private recurrent memory local to one run."""
    import torch

    policy = load_policy(pilot, index)
    memory = None
    while episode.outcome is None:
        with torch.inference_mode():
            observation = torch.tensor(episode.observation(), dtype=torch.float32)
            logits, memory = policy(observation, memory)
            action = Action(logits.argmax().item())
        yield action
