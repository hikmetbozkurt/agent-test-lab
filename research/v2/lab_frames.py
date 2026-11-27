"""Shared board and frame serialization for the laboratory."""


def board(walls, *markers):
    return {"walls": sorted(walls), "markers": [
        {"cell": cell, "label": label, "kind": kind} for cell, label, kind in markers
    ]}


def frame(positions, label, detail, value, unit, status="running", **extras):
    return {
        "actors": dict(zip(("sender", "receiver"), positions)),
        "label": label, "detail": detail, "status": status,
        "score": {"value": round(value, 6), "unit": unit}, **extras,
    }


def navigation_steps(episode, actions, *, index=0, agent=None):
    total = 0
    blocked_moves = 0
    shortest = episode.grid.distances()[episode.grid.start]
    detail = f"{agent} starts on a held-out map." if agent else "Starting position and visible goal."
    yield frame((episode.grid.start,), f"Attempt {index + 1}", detail, 0, "reward",
                navigation={"moves": 0, "blockedMoves": 0, "shortestPath": shortest},
                **({"reset": True} if index else {}))
    for action in actions:
        step = episode.step(action)
        total += step.reward
        blocked_moves += step.blocked
        name = action.name.lower()
        label = "Goal reached" if step.outcome == "success" else "Timeout" if step.outcome else (
            "Move blocked" if step.blocked else f"Move {name}"
        )
        prefix = f"{agent} chose {name}" if agent else name.capitalize()
        detail = f"{prefix} · step {step.step} · reward {step.reward:+.2f}"
        if step.blocked:
            detail += " · blocked by wall or boundary"
        yield frame((step.position,), label, detail, total, "reward", step.outcome or "running",
                    navigation={"moves": step.step, "blockedMoves": blocked_moves, "shortestPath": shortest})
        if step.outcome:
            return
