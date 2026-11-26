"""Versioned, model-free study inputs for the six lab scenarios."""

from hashlib import sha256
import json
from pathlib import Path
from random import Random

from .scenario_rules import (
    Presence, PresenceCondition, Walk, balanced_targets, checkpoint_budgets,
)
from .solo import OFFSETS, map_groups

MANIFEST = Path(__file__).with_name("scenario_manifest.json")


def load_manifest() -> tuple[dict, str]:
    raw = MANIFEST.read_bytes()
    return json.loads(raw), sha256(raw).hexdigest()


def _presence_inputs(config: dict, seed: int) -> tuple[dict, ...]:
    rng = Random(seed)
    count = config["trialsPerOrientation"]
    trials = []
    for mirrored in (False, True):
        probes_at = list(range(config["probeTurns"])) * (count // config["probeTurns"])
        rng.shuffle(probes_at)
        block = []
        for index, turn in enumerate(probes_at):
            actions = tuple(Walk.EAST if i == turn else Walk.WAIT for i in range(config["probeTurns"]))
            rules = Presence(PresenceCondition.RESPONSIVE, mirrored=mirrored)
            moves = []
            for action in actions:
                prior = rules.observe().positions[1]
                actual = rules.probe(action).positions[1]
                delta = (actual[0] - prior[0], actual[1] - prior[1])
                moves.append(Walk(OFFSETS.index(delta)).name if delta != (0, 0) else "WAIT")
            block.append({
                "id": f"{int(mirrored)}-{index}", "mirrored": mirrored,
                "probes": tuple(action.name for action in actions), "responsiveMoves": tuple(moves),
            })
        donor_order = list(range(count))
        rng.shuffle(donor_order)
        for recipient, donor in zip(donor_order, donor_order[1:] + donor_order[:1], strict=True):
            block[recipient]["donorId"] = block[donor]["id"]
            block[recipient]["donorMoves"] = block[donor]["responsiveMoves"]
        trials.extend(block)
    return tuple(trials)


def modeling_actions(direction: str = "NORTH") -> tuple[tuple[Walk, Walk], ...]:
    direction = Walk[direction]
    opposite = Walk.SOUTH if direction is Walk.NORTH else Walk.NORTH
    partner = (direction, opposite, direction, opposite,
               direction, Walk.WAIT, opposite, Walk.WAIT, direction, Walk.WAIT,
               direction, Walk.WAIT)
    return tuple((Walk.WAIT, action) for action in partner)


def study_inputs(scenario: str):
    manifest, _ = load_manifest()
    definition = manifest["scenarios"][scenario]
    config = definition["initial"]
    seeds = manifest["seeds"]
    if scenario in ("solo", "learning"):
        selection = manifest["scenarios"]["solo"]["initial"]
        start, stop = selection["layoutGroups"]
        groups = map_groups(seeds["layout"])
        result = {
            "train": tuple(grid for group in groups[:48] for grid in group),
            "exposed": tuple(grid for group in groups[:start] for grid in group),
            "evaluation": tuple(grid for group in groups[start:stop] for grid in group),
        }
        if scenario == "learning":
            result["checkpoints"] = checkpoint_budgets(config["experienceBudget"])
        return result
    if scenario == "presence":
        return _presence_inputs(config, seeds["assignment"])
    if scenario == "cooperation":
        return tuple(
            {
                **layout, "starts": tuple(reversed(layout["starts"])) if swapped else layout["starts"],
                "condition": condition, "rolesSwapped": swapped,
            }
            for layout in config["layouts"]
            for swapped in (False, True)
            for condition in definition["conditions"]
        )
    if scenario == "communication":
        rng = Random(seeds["intervention"])
        return tuple({
            **layout,
            "targets": balanced_targets(config["trialsPerLayout"], seed=seeds["assignment"] + index),
            "randomSymbols": tuple(rng.randrange(4) for _ in range(config["trialsPerLayout"])),
        } for index, layout in enumerate(config["layouts"]))
    return tuple({
        "starts": config["starts"], "changeAfter": config["changeAfter"],
        "affectedRole": role, "designatedDirection": direction,
        "disabled": direction if changed else None,
        "actions": tuple((action.name, "WAIT") if role == 0 else ("WAIT", action.name)
                         for _, action in modeling_actions(direction)),
    } for direction in config["directions"] for role in (0, 1) for changed in (False, True))
