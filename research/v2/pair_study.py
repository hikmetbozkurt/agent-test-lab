"""Run paired solo and feedback studies on the frozen evaluation split."""

import argparse
import json
from pathlib import Path
from random import Random
from statistics import fmean

from .lab_manifest import load_manifest, study_inputs
from .live_lab import cooperation_layout
from .pair_live import load_adapters, message_trial
from .navigation_learning import NavigationLearner
from .scenario_rules import shortest_path_action, shuffle_feedback
from .solo import Action, SoloEpisode
from .solo_live import load_pilot, load_policy


def summarize_navigation(scores):
    wins = [row for row in scores if row["outcome"] == "success"]
    blocked = sum(row["blockedMoves"] for row in scores)
    return {
        "episodes": len(scores),
        "successRate": len(wins) / len(scores),
        "timeoutRate": sum(row["outcome"] == "timeout" for row in scores) / len(scores),
        "meanBlockedMoves": blocked / len(scores),
        "blockedActionRate": blocked / sum(row["steps"] for row in scores),
        "meanExcessMovesOnSuccess": fmean(row["steps"] - row["shortestPath"] for row in wins) if wins else None,
    }


def evaluate_navigation(maps, choose):
    scores = []
    for index, grid in enumerate(maps):
        episode = SoloEpisode(grid)
        blocked = 0
        while episode.outcome is None:
            blocked += episode.step(choose(episode)).blocked
        scores.append({
            "mapIndex": index, "outcome": episode.outcome, "steps": episode.steps,
            "blockedMoves": blocked, "shortestPath": grid.distances()[grid.start],
        })
    return {**summarize_navigation(scores), "scores": scores}


def compare_solo(pilot, seeds):
    from .solo_study import evaluate

    models = {}
    for index, checkpoint in enumerate(pilot.checkpoints):
        results = evaluate(load_policy(pilot, index), pilot.maps, seed=seeds[0])
        scores = [{**row, "shortestPath": grid.distances()[grid.start]}
                  for row, grid in zip(results["scores"], pilot.maps, strict=True)]
        models[f"agent-{index + 1}"] = {
            "seed": checkpoint.seed, "trainingSeed": checkpoint.training_seed, "checkpoint": checkpoint.digest,
            **summarize_navigation(scores), "scores": scores,
        }
    baseline = []
    for seed in seeds:
        rng = Random(seed)
        baseline.append({"seed": seed, **evaluate_navigation(pilot.maps, lambda _: rng.choice(tuple(Action)))})
    wins_a, wins_b = (tuple(row["outcome"] == "success" for row in model["scores"]) for model in models.values())
    return {
        "maps": [{"id": f"solo-evaluation-{index + 1:02}", "start": grid.start, "goal": grid.goal,
                  "walls": sorted(grid.walls)} for index, grid in enumerate(pilot.maps)],
        "agents": models, "uniform": baseline, "shortestPath": evaluate_navigation(pilot.maps, shortest_path_action),
        "paired": {"both": sum(a and b for a, b in zip(wins_a, wins_b, strict=True)),
                   "agent1Only": sum(a and not b for a, b in zip(wins_a, wins_b, strict=True)),
                   "agent2Only": sum(b and not a for a, b in zip(wins_a, wins_b, strict=True)),
                   "neither": sum(not a and not b for a, b in zip(wins_a, wins_b, strict=True))},
    }


def feedback_trace(train_maps, eval_maps, seed, budgets, *, donor=None, frozen=False):
    learner = NavigationLearner()
    layouts, actions = Random(seed), Random(seed + 1000)
    episode = SoloEpisode(layouts.choice(train_maps))
    trace, checkpoints = [], []
    for budget in budgets:
        while len(trace) < budget:
            observation = learner.observation(episode)
            action = learner.choose(episode, actions, exploration=0.25)
            step = episode.step(action)
            if not frozen:
                reward = donor[len(trace)] if donor is not None else step.reward
                learner.update(observation, episode, action, reward)
            trace.append(step.reward)
            if episode.outcome:
                episode = SoloEpisode(layouts.choice(train_maps))
        eval_rng = Random(seed + 2000)
        checkpoints.append({"transitions": budget, **evaluate_navigation(
            eval_maps, lambda episode: learner.choose(episode, eval_rng)
        )})
    return tuple(trace), checkpoints


def evaluate_learning(seeds):
    inputs = study_inputs("learning")
    train, held_out, budgets = (inputs[key] for key in ("train", "evaluation", "checkpoints"))
    real = [feedback_trace(train, held_out, seed, budgets) for seed in seeds]
    manifest, _ = load_manifest()
    donors = shuffle_feedback(tuple(trace for trace, _ in real), seed=manifest["seeds"]["assignment"])
    return {
        "trainingMaps": len(train), "evaluationMaps": len(held_out), "budgets": budgets,
        "replications": [
            {"seed": seed, "taskFeedback": real[index][1],
             "frozen": feedback_trace(train, held_out, seed, budgets, frozen=True)[1],
             "shuffledFeedback": feedback_trace(train, held_out, seed, budgets, donor=donors[index])[1]}
            for index, seed in enumerate(seeds)
        ],
    }


def compare_collaboration(pilot, adapters, seeds):
    manifest, _ = load_manifest()
    layouts = manifest["scenarios"]["cooperation"]["initial"]["layouts"]

    def cooperation_scores(case, pair=None):
        rows = []
        for layout in layouts:
            for swap in (False, True):
                _, steps = cooperation_layout(layout, case, swap, pair)
                frames = list(steps)
                rounds = [frame["movement"] for frame in frames[1:]]
                rows.append({
                    "layout": layout["id"], "rolesSwapped": swap,
                    "outcome": frames[-1]["status"], "turns": len(rounds),
                    "blockedChoices": sum(turn["blocked"] for turn in rounds),
                    "choices": sum(turn["choices"] for turn in rounds),
                    "collisions": sum(turn["collision"] for turn in rounds),
                })
        return {
            "successRate": fmean(row["outcome"] == "success" for row in rows),
            "timeoutRate": fmean(row["outcome"] == "timeout" for row in rows),
            "blockedChoiceRate": sum(row["blockedChoices"] for row in rows) / sum(row["choices"] for row in rows),
            "collisionTurnRate": sum(row["collisions"] for row in rows) / sum(row["turns"] for row in rows),
            "trials": rows,
        }

    def communication_scores(pair, condition):
        rows = []
        for layout in study_inputs("communication"):
            candidates = tuple(map(tuple, layout["candidates"]))
            for index, target in enumerate(layout["targets"]):
                row = message_trial(pair, candidates, target, condition)
                rows.append({"layout": layout["id"], "trial": index, **row})
        return {"successRate": fmean(row["score"] for row in rows),
                "errorRate": fmean(not row["score"] for row in rows), "trials": rows}

    replications = []
    for seed in seeds:
        pair = load_adapters(adapters / f"heads-{seed}.pt", pilot)
        if pair.seed != seed:
            raise ValueError(f"Task-head training seed does not match filename: {seed}")
        clean = communication_scores(pair, "clean")
        erased = communication_scores(pair, "erased")
        replications.append({
            "headTrainingSeed": seed, "checkpoint": pair.digest,
            "cooperation": cooperation_scores("agent-pair-cooperation", pair),
            "communication": {"clean": clean, "erased": erased,
                              "pairedSuccessDifference": clean["successRate"] - erased["successRate"]},
        })
    return {
        "replications": replications,
        "cooperationControls": {case: cooperation_scores(case) for case in ("assigned", "independent", "solo-control")},
        "communicationControls": {"fixed": communication_scores(None, "fixed")},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--solo-pilot", type=Path, required=True)
    parser.add_argument("--adapter-directory", type=Path, help="Five task-head checkpoints named heads-SEED.pt")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    import torch

    torch.set_num_threads(1)
    manifest, digest = load_manifest()
    seeds = manifest["seeds"]["policy"]
    pilot = load_pilot(args.solo_pilot)
    result = {"manifest": digest, "seeds": seeds, "solo": compare_solo(pilot, seeds),
              "learning": evaluate_learning(seeds)}
    if args.adapter_directory:
        result["collaboration"] = compare_collaboration(pilot, args.adapter_directory, seeds)
    if args.output.exists():
        parser.error("Output already exists. Choose a new report path.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(result, handle, separators=(",", ":"), allow_nan=False)
        handle.write("\n")
    print(args.output)


if __name__ == "__main__":
    main()
