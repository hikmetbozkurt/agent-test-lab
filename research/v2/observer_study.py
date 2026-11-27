"""Reproduce independent learning and frozen cross-play evaluations."""

import argparse
import json
from pathlib import Path
from random import Random
from statistics import fmean

from .lab_manifest import load_manifest, study_inputs
from .observer_protocol import read_protocol
from .pair_live import load_adapters
from .pair_study import feedback_trace
from .scenario_rules import balanced_targets, shuffle_feedback, shuffled_symbols
from .solo import map_groups
from .solo_live import load_pilot


def learning_layouts():
    protocol, _ = read_protocol()
    manifest, _ = load_manifest()
    start, end = protocol["learning"]["layoutGroups"]
    return map_groups(manifest["seeds"]["layout"])[start:end]


def paired_interval(matrix, samples, seed):
    """Resample policy seeds and whole layout blocks, keeping contrasts paired."""
    rng = Random(seed)
    seed_count, block_count = len(matrix), len(matrix[0])
    estimates = []
    for _ in range(samples):
        rows = rng.choices(range(seed_count), k=seed_count)
        cols = rng.choices(range(block_count), k=block_count)
        estimates.append(fmean(matrix[row][col] for row in rows for col in cols))
    estimates.sort()
    return [estimates[int((samples - 1) * p)] for p in (0.025, 0.975)]


def learning_replication(config):
    groups = learning_layouts()
    maps = tuple(grid for group in groups for grid in group)
    train = study_inputs("learning")["train"]
    budgets, seeds = config["budgets"], config["seeds"]
    task = [feedback_trace(train, maps, seed, budgets) for seed in seeds]
    donors = shuffle_feedback(tuple(trace for trace, _ in task), seed=config["bootstrapSeed"] + 1)
    rows, deltas = [], []
    early, late = (budgets.index(budget) for budget in config["primaryContrast"])
    for index, seed in enumerate(seeds):
        curve = task[index][1]
        paired = [
            int(b["outcome"] == "success") - int(a["outcome"] == "success")
            for a, b in zip(curve[early]["scores"], curve[late]["scores"], strict=True)
        ]
        deltas.append([fmean(paired[j:j + 4]) for j in range(0, len(paired), 4)])
        rows.append({
            "seed": seed, "taskFeedback": curve, "delta": fmean(paired),
            "frozen": feedback_trace(train, maps, seed, budgets, frozen=True)[1],
            "shuffled": feedback_trace(train, maps, seed, budgets, donor=donors[index])[1],
        })
    return {
        "budgets": budgets, "evaluationMaps": len(maps), "layoutGroups": len(groups), "seeds": rows,
        "meanContrast": fmean(row["delta"] for row in rows),
        "seedsDeclining": sum(row["delta"] < 0 for row in rows),
        "pairedBootstrap95": paired_interval(deltas, config["bootstrapReplicates"], config["bootstrapSeed"]),
    }


def cross_play(pairs, config):
    from .observer_live import scored_message

    records = []
    for sender in pairs:
        for receiver in pairs:
            for index, layout in enumerate(config["layouts"]):
                candidates = tuple(map(tuple, layout["candidates"]))
                seed = config["layoutSeed"] + index
                targets = balanced_targets(config["repetitionsPerLayout"], seed=seed)
                rng = Random(seed)
                emissions = tuple((layout["id"], sender.send(target)) for target in targets)
                shuffled = shuffled_symbols(emissions, seed=seed + 100)
                random_symbols = tuple(rng.randrange(4) for _ in targets)
                for trial, target in enumerate(targets):
                    for condition in config["conditions"]:
                        replacement = {"random": random_symbols[trial], "shuffled": shuffled[trial]}.get(condition)
                        row = scored_message(sender, receiver, candidates, target, condition, replacement)
                        records.append({
                            "senderSeed": sender.seed, "receiverSeed": receiver.seed, "layout": layout["id"],
                            "trial": trial, "condition": condition, **row,
                        })
    summaries = {}
    for condition in config["conditions"]:
        by_partner = {}
        for same in (True, False):
            rows = [row for row in records if row["condition"] == condition and
                    (row["senderSeed"] == row["receiverSeed"]) == same]
            by_partner["same" if same else "cross"] = {
                "trials": len(rows), "successRate": fmean(row["score"] for row in rows),
                "unchangedPayloadRate": fmean(row["sent"] == row["received"] for row in rows),
            }
        summaries[condition] = by_partner
    return {"summary": summaries, "trials": records}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--solo-pilot", type=Path)
    parser.add_argument("--partner-directory", type=Path)
    parser.add_argument("--observer-directory", type=Path)
    args = parser.parse_args()
    if (args.partner_directory or args.observer_directory) and args.solo_pilot is None:
        parser.error("Model directories require --solo-pilot.")
    if args.observer_directory and not args.partner_directory:
        parser.error("The observation heads require a movement and channel checkpoint for each seed.")
    if args.output.exists():
        parser.error("Choose a new report path.")
    protocol, digest = read_protocol()
    _, scenario_digest = load_manifest()
    report = {"protocol": digest, "scenarioManifest": scenario_digest, "learning": learning_replication(protocol["learning"])}
    if args.partner_directory:
        import torch

        torch.set_num_threads(1)
        pilot = load_pilot(args.solo_pilot)
        seeds = protocol["policies"]["seeds"]
        pairs = [load_adapters(args.partner_directory / f"heads-{seed}.pt", pilot) for seed in seeds]
        if [pair.seed for pair in pairs] != seeds:
            raise ValueError("Partner checkpoint seeds do not match the protocol.")
        report["communication"] = cross_play(pairs, protocol["communication"])
        if args.observer_directory:
            from .observer_evaluation import evaluate_observers

            report.update(evaluate_observers(pairs, args.observer_directory, protocol))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, separators=(",", ":"), allow_nan=False)
        handle.write("\n")
    print(args.output)


if __name__ == "__main__":
    main()
