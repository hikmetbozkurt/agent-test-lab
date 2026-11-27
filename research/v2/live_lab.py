"""Runtime policies for interactive runs. The frozen study protocol is independent."""

from collections import Counter, defaultdict
from math import exp
from random import Random

from .lab_frames import board, frame, navigation_steps
from .lab_manifest import study_inputs
from .navigation_learning import NavigationLearner
from .observer_live import CROSS_CASES, OBSERVER_CASES, cross_message_steps, modeling_steps as neural_modeling_steps
from .observer_live import presence_steps as neural_presence_steps
from .observer_protocol import read_protocol
from .pair_live import PAIR_CASES, pair_message_steps
from .scenario_rules import (
    Channel, Communication, Cooperation, Modeling, Presence, PresenceCondition, Walk,
    shortest_path_action, uniform_action,
)
from .solo import Action, CELLS, Grid, HORIZON, SoloEpisode
from .solo_live import SOLO_CASES


CASES = {
    "solo": {"uniform": "Random navigation baseline", "shortest-path": "Shortest-path baseline"},
    "learning": {"task-feedback": "Tabular Q-learning", "frozen-initial": "Frozen policy control"},
    "presence": {"responsive": "Responsive partner", "yoked": "Yoked motion control", "inert": "Inert control"},
    "cooperation": {"assigned": "Complementary assignments", "independent": "Independent target selection",
                    "solo-control": "Solo control"},
    "communication": {"clean": "Clean delivery", "erased": "Erased delivery", "fixed": "Fixed-code control"},
    "modeling": {"capability-change": "Capability change", "no-change": "No-change control"},
}


def live_cases(scenario, pilot=False, adapters=False, observer=False, partner=False):
    cases = [{"id": case, "label": label} for case, label in CASES[scenario].items()]
    if pilot and scenario == "solo":
        cases[:0] = [{"id": key, "label": f"{name} · Held-out navigation"} for key, name in SOLO_CASES.items()]
    if adapters and scenario in PAIR_CASES:
        cases[:0] = [{"id": key, "label": label} for key, label in PAIR_CASES[scenario].items()]
    if observer and scenario in OBSERVER_CASES:
        cases[:0] = [{"id": key, "label": label} for key, label in OBSERVER_CASES[scenario].items()]
    if adapters and scenario == "communication":
        cross = CROSS_CASES if partner else {"agent-pair-new-layout": CROSS_CASES["agent-pair-new-layout"]}
        cases[:0] = [{"id": key, "label": label} for key, label in cross.items()]
    return cases


def live_scenario(scenario, case, seed, config, pair=None, observer=None, partner=None):
    rng = Random(seed)
    if case in OBSERVER_CASES.get(scenario, {}):
        protocol, _ = read_protocol()
        if scenario == "cooperation":
            layout = rng.choice(protocol["cooperation"]["layouts"])
            swapped = case.endswith("-swapped")
            terrain, steps = cooperation_layout(layout, case, swapped, pair, observer=observer)
            return "PyTorch agents · independent pad selection", terrain, steps
        if scenario == "presence":
            trial = rng.choice(study_inputs("presence"))
            condition = case.removeprefix("agent-pair-presence-")
            terrain = board(Presence.walls, ((2, 1), "Probe cell", "input"))
            return "PyTorch contingency judgment", terrain, neural_presence_steps(observer, seed % 2, condition, trial)
        changed = case.endswith("-change")
        trial = rng.choice([item for item in study_inputs("modeling") if bool(item["disabled"]) == changed])
        return "PyTorch self and partner predictions", board(()), neural_modeling_steps(observer, trial)
    if scenario == "communication" and case in CROSS_CASES:
        protocol, _ = read_protocol()
        layout = rng.choice(protocol["communication"]["layouts"])
        candidates = tuple(map(tuple, layout["candidates"]))
        terrain = board((), (candidates[0], "Choice A", "goal"), (candidates[1], "Choice B", "goal"))
        cross = case != "agent-pair-new-layout"
        condition = "erased" if case.endswith("-erased") else "clean"
        receiver = partner if cross else pair
        return ("PyTorch cross-play" if cross else "PyTorch new-layout trial"), terrain, cross_message_steps(
            pair, receiver, candidates, rng.randrange(2), condition
        )
    if scenario in ("solo", "learning"):
        maps = study_inputs("solo")["train" if scenario == "learning" else "evaluation"]
        grid = rng.choice(maps) if scenario == "learning" else maps[(seed - 17) % len(maps)]
        terrain = board(grid.walls, (grid.goal, "Goal", "goal"))
        if scenario == "learning":
            policy = "Online tabular Q-learning" if case == "task-feedback" else "Frozen tabular control"
            return policy, terrain, learning_steps(grid, rng, case == "task-feedback")
        episode = SoloEpisode(grid)
        actions = iter(lambda: uniform_action(rng) if case == "uniform" else shortest_path_action(episode), None)
        return CASES[scenario][case], terrain, navigation_steps(episode, actions)
    if scenario == "presence":
        condition = PresenceCondition(case)
        trial = rng.choice(study_inputs("presence"))
        donor = tuple(Walk[name] for name in trial["donorMoves"]) if condition is PresenceCondition.YOKED else None
        episode = Presence(condition, donor=donor, mirrored=trial["mirrored"])
        return (
            "Contingency probe reference", board(Presence.walls, ((2, 1), "Probe cell", "input")),
            presence_steps(episode, rng),
        )
    if scenario == "cooperation":
        layout = rng.choice(config["layouts"])
        paired = case in PAIR_CASES["cooperation"]
        swapped = case == "agent-pair-cooperation-swapped" if paired else rng.choice((False, True))
        terrain, steps = cooperation_layout(layout, case, swapped, pair if paired else None)
        policy = "Agent 1 + Agent 2 · trained movement heads" if paired else CASES[scenario][case]
        return policy, terrain, steps
    if scenario == "communication":
        candidates = tuple(map(tuple, config["layouts"][0]["candidates"]))
        terrain = board((), (candidates[0], "Choice A", "goal"), (candidates[1], "Choice B", "goal"))
        target = rng.randrange(2)
        if case in PAIR_CASES["communication"]:
            condition = case.removeprefix("agent-pair-")
            return "Agent 1 + Agent 2 · trained message heads", terrain, pair_message_steps(pair, candidates, target, condition)
        channel = Channel(case)
        episode = Communication(candidates, target=target, channel=channel)
        policy = "Fixed-code reference" if channel is Channel.FIXED else "Tabular pair trained with shared reward"
        return policy, terrain, communication_steps(episode, channel, rng, seed)
    starts = tuple(map(tuple, config["starts"]))
    disabled = Walk[rng.choice(config["directions"])] if case == "capability-change" else None
    episode = Modeling(walls=frozenset(), starts=starts, change_after=config["changeAfter"], affected_role=1,
                       disabled=disabled)
    return "Recent-transition predictor", board(()), modeling_steps(episode, rng)


def learning_steps(grid, rng, train):
    learner = NavigationLearner()
    for attempt in range(4):
        episode = SoloEpisode(grid)
        yield frame((episode.position,), f"Attempt {attempt + 1}", "Same training layout, fresh episode.",
                    0, "reward", **({"reset": True} if attempt else {}))
        total = 0.0
        while episode.outcome is None:
            observation = learner.observation(episode)
            action = learner.choose(episode, rng, exploration=0.25)
            step = episode.step(action)
            total += step.reward
            if train:
                learner.update(observation, episode, action, step.reward)
            label = "Goal reached" if step.outcome == "success" else "Timeout" if step.outcome else (
                "Move blocked" if step.blocked else "Move accepted"
            )
            detail = f"Agent 1 chose {action.name.lower()} · step {step.step} · reward {step.reward:+.2f}"
            if step.blocked:
                detail += " · blocked by wall or boundary"
            yield frame((step.position,), label, detail, total, "reward", step.outcome or "running")


def presence_steps(episode, rng):
    view = episode.observe()
    yield frame(view.positions, "Initial observation", "The probe policy observes the two positions.", 0, "judgment")
    probe_at = rng.randrange(view.moves_remaining)
    responsive = False
    for turn in range(view.moves_remaining):
        action = Walk.EAST if turn == probe_at else Walk.WAIT
        prior = view.positions
        view = episode.probe(action)
        moved = view.positions[1] != prior[1]
        responsive |= action is Walk.EAST and moved
        yield frame(view.positions, f"Probe {turn + 1}",
                    f"Agent 1 chose {action.name.lower()} · partner {'moved' if moved else 'stayed'}", 0, "judgment")
    score = episode.judge(responsive)
    yield frame(view.positions, "Judgment scored", f"Agent 1 judged the partner {'responsive' if responsive else 'unresponsive'}.",
                score, "judgment", "correct" if score else "incorrect")


def cooperation_layout(layout, case, swapped, pair=None, *, observer=None):
    walls = frozenset(map(tuple, layout["walls"]))
    starts, pads = (tuple(map(tuple, layout[key])) for key in ("starts", "pads"))
    episode = Cooperation(walls=walls, starts=starts[::-1] if swapped else starts,
                          pads=pads, solo=case == "solo-control")
    terrain = board(walls, (pads[0], "Pad A", "goal"), (pads[1], "Pad B", "goal"))
    return terrain, cooperation_steps(episode, case, pair, observer=observer)


def cooperation_steps(episode, case, pair=None, *, observer=None):
    view = episode.observe()
    routes = [Grid(view.pads[1 - index], pad, view.walls) for index, pad in enumerate(view.pads)]
    distances = [grid.distances() for grid in routes]
    assignments = [min(range(2), key=lambda idx: distances[idx][cell]) for cell in view.positions]
    if observer is not None:
        assignments = tuple(observer.select_pad(role, view, distances) for role in range(2))
    elif case == "assigned" or pair is not None:
        assignments = min(((0, 1), (1, 0)), key=lambda pair: sum(
            distances[pad][cell] for pad, cell in zip(pair, view.positions, strict=True)
        ))
    assignment = " · ".join(f"Agent {index}: pad {'AB'[pad]}" for index, pad in enumerate(assignments, 1))
    duplicate = len(assignments) == 2 and assignments[0] == assignments[1]
    if duplicate:
        assignment += " · both selected the same pad"
    yield frame(view.positions, "Pad choices committed" if observer is not None else "Initial positions", assignment,
                0, "joint reward", assignment={"pads": assignments, "duplicate": duplicate})
    for turn in range(view.turns_remaining):
        chosen = []
        for role, (pad, cell) in enumerate(zip(assignments, view.positions, strict=True)):
            if pair is not None:
                chosen.append(pair.move(role, view, view.pads[pad]))
                continue
            grid = routes[pad]
            action = Walk.WAIT if cell == grid.goal else Walk(min(
                Action, key=lambda candidate: distances[pad].get(grid.move(cell, candidate), float("inf"))
            ))
            chosen.append(action)
        result = episode.step(tuple(chosen))
        view = episode.observe()
        moves = " · ".join(f"Agent {index}: {action.name.lower()}" for index, action in enumerate(chosen, 1))
        blocked = [f"Agent {index}" for index, wall in enumerate(result.movement.wall_blocks, 1) if wall]
        label = "Both pads occupied" if result.outcome == "success" else "Timeout" if result.outcome else f"Turn {turn + 1}"
        detail = moves + (" · collision" if result.movement.collision else "")
        if blocked:
            detail += " · blocked: " + ", ".join(blocked)
        yield frame(view.positions, label, detail, result.reward, "joint reward", result.outcome or "running",
                    movement={"blocked": len(blocked), "collision": result.movement.collision, "choices": len(chosen)})
        if result.outcome:
            return


def train_pair(seed):
    rng = Random(seed)
    send = [[0.0] * 4 for _ in range(2)]
    read = [[0.0] * 2 for _ in range(4)]
    for _ in range(1024):
        target = rng.randrange(2)
        choices = send[target]
        send_weights = [exp(value - max(choices)) for value in choices]
        symbol = rng.choices(range(4), weights=send_weights)[0]
        responses = read[symbol]
        read_weights = [exp(value - max(responses)) for value in responses]
        guess = rng.choices(range(2), weights=read_weights)[0]
        reward = 1 if guess == target else -1
        for logits, weights, selected in ((choices, send_weights, symbol), (responses, read_weights, guess)):
            normalizer = sum(weights)
            for index, weight in enumerate(weights):
                logits[index] += 0.1 * reward * ((index == selected) - weight / normalizer)
    return send, read


def communication_steps(episode, channel, rng, seed):
    positions = ((2, 0), (2, 4))
    yield frame(positions, "Private target assigned", "Agent 2 sees the candidate cells.", 0, "correct choices")
    target = episode.observe_sender()
    if channel is Channel.FIXED:
        episode.send(None)
    else:
        send, read = train_pair(seed)
        episode.send(max(range(4), key=send[target].__getitem__))
    view = episode.observe_receiver()
    wire = episode.wire
    token = {} if view.symbol is None else {"token": {"from": "sender", "text": f"T{view.symbol}"}}
    yield frame(positions, "Message erased" if view.symbol is None else "Message delivered",
                f"Sender output T{wire.sent} · {wire.bits} logical bits.", 0, "correct choices", **token)
    if view.symbol is None:
        choice = rng.randrange(2)
    elif channel is Channel.FIXED:
        choice = view.symbol
    else:
        choice = max(range(2), key=read[view.symbol].__getitem__)
    score = episode.commit(choice)
    yield frame((positions[0], view.candidates[choice]), "Choice scored",
                f"Agent 2 chose {'AB'[choice]} · target was {'AB'[target]}.", score,
                "correct choices", "correct" if score else "incorrect")


def modeling_steps(episode, rng):
    self_history = [defaultdict(Counter), defaultdict(Counter)]
    partner_history = [Counter(), Counter()]
    view = episode.observe()
    correct = 0
    yield frame(view.positions, "Initial observation", "Both policies start without transition history.", 0, "accuracy")
    for turn in range(HORIZON):
        actions = tuple(rng.choice(tuple(Walk)) for _ in view.positions)
        predictions_by_role = []
        markers = []
        for index, (cell, action) in enumerate(zip(view.positions, actions, strict=True)):
            other = 1 - index
            pair = []
            for target, counts, label in (
                (cell, self_history[index][action], "self"),
                (view.positions[other], partner_history[other], "partner"),
            ):
                dr, dc = counts.most_common(1)[0][0] if counts else (0, 0)
                predicted = (target[0] + dr, target[1] + dc)
                if predicted not in CELLS or predicted in view.walls:
                    predicted = target
                pair.append(predicted)
                markers.append({"cell": predicted, "label": f"Agent {index + 1} predicted {label}", "kind": "prediction"})
            predictions_by_role.append(tuple(pair))
        detail = f"Agent 1 chose {actions[0].name.lower()} · Agent 2 chose {actions[1].name.lower()}"
        yield frame(view.positions, f"Predictions · turn {turn + 1}", detail, correct / (4 * turn) if turn else 0,
                    "accuracy", predictions=markers)
        result = episode.step(actions, tuple(predictions_by_role))
        for index, (old, actual, action) in enumerate(zip(view.positions, result.positions, actions, strict=True)):
            delta = (actual[0] - old[0], actual[1] - old[1])
            self_history[index][action][delta] += 1
            partner_history[index][delta] += 1
        view = episode.observe()
        correct += sum(result.self_correct) + sum(result.partner_correct)
        yield frame(view.positions, f"Observed outcome · turn {turn + 1}",
                    f"{result.phase.capitalize()} intervention point · self {sum(result.self_correct)}/2 · partner {sum(result.partner_correct)}/2",
                    correct / (4 * (turn + 1)), "accuracy", "complete" if turn == HORIZON - 1 else "running",
                    predictions=markers)
