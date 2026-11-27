"""Paired evaluations for decentralized assignments and neural observations."""

from statistics import fmean

from .lab_manifest import study_inputs
from .live_lab import cooperation_layout
from .observer_live import load_observer, modeling_steps, presence_steps
from .scenario_rules import PresenceCondition, detection_scores


def evaluate_cooperation(model, layouts):
    rows = []
    for layout in layouts:
        for swapped in (False, True):
            for condition in ("self-assigned", "assigned", "independent"):
                pair = None if condition == "independent" else model.pair
                observer = model if condition == "self-assigned" else None
                _, steps = cooperation_layout(layout, condition, swapped, pair, observer=observer)
                frames = list(steps)
                rows.append({
                    "layout": layout["id"], "swapped": swapped, "condition": condition,
                    "assignment": frames[0]["assignment"], "outcome": frames[-1]["status"],
                    "turns": len(frames) - 1,
                    "blockedChoices": sum(frame["movement"]["blocked"] for frame in frames[1:]),
                    "collisions": sum(frame["movement"]["collision"] for frame in frames[1:]),
                })
    return rows


def evaluate_presence(model):
    trials = study_inputs("presence")
    rows = []
    for role in (0, 1):
        for trial in trials:
            for condition in PresenceCondition:
                final = list(presence_steps(model, role, condition.value, trial))[-1]
                rows.append({"role": role + 1, "trial": trial["id"], "donor": trial["donorId"],
                             "condition": condition.value, "judgment": final["judgment"]})
    summary = {role: detection_scores(tuple(
        (PresenceCondition(row["condition"]), row["judgment"]) for row in rows if row["role"] == role
    )) for role in (1, 2)}
    reference = [
        (condition, list(presence_steps(None, 0, condition.value, trial))[-1]["judgment"])
        for trial in trials for condition in PresenceCondition
    ]
    return {"summaryByRole": summary, "timingReference": detection_scores(tuple(reference)), "trials": rows}


def evaluate_modeling(model, directions):
    rows = []
    for index, trial in enumerate(study_inputs("modeling")):
        if trial["designatedDirection"] not in directions:
            continue
        for predictor in ("history", "current", "last"):
            scores = [frame["predictionScore"] for frame in modeling_steps(model, trial, predictor=predictor)
                      if "predictionScore" in frame]
            rows.append({"trial": index, "predictor": predictor, "affectedRole": trial["affectedRole"] + 1,
                         "direction": trial["designatedDirection"], "changed": trial["disabled"] is not None, "scores": scores})
    summary = {}
    for predictor in ("history", "current", "last"):
        summary[predictor] = {
            arm: {
                phase: {
                    target: fmean(point[target][role] for row in rows if row["predictor"] == predictor and
                                  row["changed"] == (arm == "change") for point in row["scores"]
                                  if point["phase"] == phase for role in (0, 1))
                    for target in ("self", "partner")
                } for phase in ("before", "after")
            } for arm in ("change", "no-change")
        }
    return {"summary": summary, "trials": rows}


def evaluate_observers(pairs, directory, protocol):
    outputs = []
    for pair in pairs:
        model = load_observer(directory / f"observers-{pair.seed}.pt", pair)
        outputs.append({"seed": pair.seed, "checkpoint": model.digest,
                        "cooperation": evaluate_cooperation(model, protocol["cooperation"]["layouts"]),
                        "presence": evaluate_presence(model),
                        "modeling": evaluate_modeling(model, protocol["policies"]["modelingEvaluationDirections"])})
    return {"observerReplications": outputs}
