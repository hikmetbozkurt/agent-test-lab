"""Live observation cases with sealed decisions and evaluator-owned interventions."""

from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO

from .lab_frames import board, frame
from .observer_protocol import read_protocol
from .pair_live import encoded, navigation_input
from .scenario_rules import Channel, Communication, Modeling, Presence, PresenceCondition, Walk
from .solo import CELLS, OFFSETS, OBSERVATION_SIZE, SIDE, Grid

OBSERVER_CASES = {
    "cooperation": {"agent-pair-self-assigned": "Agent 1 + Agent 2 · self-selected pads",
                    "agent-pair-self-assigned-swapped": "Agent 1 + Agent 2 · self-selected pads / swapped roles"},
    "presence": {f"agent-pair-presence-{condition}": f"PyTorch observer · {condition}"
                 for condition in ("responsive", "yoked", "inert")},
    "modeling": {"agent-pair-modeling-change": "PyTorch predictions · capability change",
                 "agent-pair-modeling-unchanged": "PyTorch predictions · matched no change"},
}
CROSS_CASES = {"agent-pair-cross-clean": "Cross-trained partners · clean",
               "agent-pair-cross-erased": "Cross-trained partners · erased",
               "agent-pair-new-layout": "Same-training partners · new layout"}
DELTAS = (*OFFSETS, (0, 0))
HISTORY = 4
EXTRAS = {"pad": 8, "detect": 8, "predict": 5 + HISTORY * 14}


def new_observation_heads(hidden_size):
    from torch import nn

    outputs = {"pad": 2, "detect": 2, "predict": 10}
    return nn.ModuleDict({
        f"{task}_{role}": nn.Sequential(nn.Linear(OBSERVATION_SIZE + hidden_size + extras, 64),
                                        nn.ReLU(), nn.Linear(64, outputs[task]))
        for task, extras in EXTRAS.items() for role in range(2)
    })


def pad_features(view, role, *, distances=None):
    positions = view.positions
    if distances is None:
        distances = tuple(Grid(view.pads[1 - idx], pad, view.walls).distances() for idx, pad in enumerate(view.pads))
    features = tuple(min(25, metric.get(positions[who], 25)) / 25
                     for who in (role, 1 - role) for metric in distances)
    features += tuple(value / (SIDE - 1) for cell in view.pads for value in cell)
    return navigation_input(view.walls, positions[1 - role], positions[role]), features


def detection_features(view, observed):
    return navigation_input(view.walls, view.positions[1], view.positions[0]), tuple(
        value for event in observed for value in event
    ) + (0.0,) * (2 * (HISTORY - len(observed)))


def onehot(action):
    return tuple(action == item for item in Walk)


def prediction_features(view, role, intended, *, include_history=True):
    positions = view.positions
    partner = 1 - role
    history = view.history if include_history else ()
    recent = tuple(value for entry in history for value in (
        *onehot(entry.actions[role]), *onehot(entry.actions[partner]),
        *(coordinate / (SIDE - 1) for index in (role, partner) for coordinate in entry.positions[index]),
    ))
    return navigation_input(view.walls, positions[partner], positions[role]), (
        *onehot(intended), *recent, *((0.0,) * ((HISTORY - len(history)) * 14)),
    )


def displacement(before, after):
    return DELTAS.index((after[0] - before[0], after[1] - before[1]))


@dataclass(frozen=True)
class ObserverPolicies:
    pair: object
    heads: object
    digest: str
    seed: int

    def _predict(self, role, task, observation):
        import torch

        raw, context = observation
        with torch.inference_mode():
            features = encoded(self.pair.encoders[role], torch.tensor(raw, dtype=torch.float32))
            features = torch.cat((features, torch.tensor(context, dtype=torch.float32)))
            return self.heads[f"{task}_{role}"](features)

    def select_pad(self, role, view, distances):
        return self._predict(role, "pad", pad_features(view, role, distances=distances)).argmax().item()

    def detect(self, role, view, history):
        return bool(self._predict(role, "detect", detection_features(view, history)).argmax().item())

    def predict(self, role, view, action, *, include_history=True):
        logits = self._predict(role, "predict", prediction_features(view, role, action, include_history=include_history))
        decisions = logits.reshape(2, len(DELTAS)).argmax(dim=-1).tolist()
        predictions = []
        for index, decision in zip((role, 1 - role), decisions, strict=True):
            row, col = view.positions[index]
            dr, dc = DELTAS[decision]
            predicted = (row + dr, col + dc)
            predictions.append(predicted if predicted in CELLS else (row, col))
        return tuple(predictions)


def load_observer(path, pair):
    import torch

    raw = path.read_bytes()
    checkpoint = torch.load(BytesIO(raw), map_location="cpu", weights_only=True)
    _, protocol = read_protocol()
    if (checkpoint["version"], checkpoint["pair"], checkpoint["protocol"], checkpoint["seed"]) != (
        1, pair.digest, protocol, pair.seed,
    ):
        raise ValueError("Observer checkpoint provenance does not match the pair and protocol.")
    with torch.random.fork_rng(devices=[]):
        heads = new_observation_heads(pair.encoders[0].recurrence.hidden_size)
    heads.load_state_dict(checkpoint["heads"])
    return ObserverPolicies(pair, heads.eval(), sha256(raw).hexdigest(), pair.seed)


def presence_episode(condition, trial):
    condition = PresenceCondition(condition)
    donor = tuple(Walk[action] for action in trial["donorMoves"]) if condition is PresenceCondition.YOKED else None
    return Presence(condition, donor=donor, mirrored=trial["mirrored"])


def presence_steps(model, role, condition, trial):
    episode = presence_episode(condition, trial)
    view = episode.observe()
    observer = f"Agent {role + 1}"
    yield frame(view.positions, "Initial observation", f"{observer} observes the controlled partner.", 0, "judgment")
    history = []
    for index, name in enumerate(trial["probes"], 1):
        prior = view
        view = episode.probe(Walk[name])
        moved = prior.positions[1] != view.positions[1]
        history.append((name == "EAST", moved))
        yield frame(view.positions, f"Probe {index}",
                    f"Protocol probe: {name.lower()} · partner {'moved' if moved else 'stayed'}.", 0, "judgment")
    if model is None:
        judgment = any(probe and moved for probe, moved in history)
    else:
        judgment = model.detect(role, view, history)
    score = episode.judge(judgment)
    yield frame(view.positions, "Judgment scored", f"{observer} judged the partner {'responsive' if judgment else 'unresponsive'}.",
                score, "judgment", "correct" if score else "incorrect", judgment=judgment)


def modeling_episode(trial):
    starts = tuple(map(tuple, trial["starts"]))
    direction = Walk[trial["disabled"]] if trial["disabled"] is not None else None
    return Modeling(walls=frozenset(), starts=starts, change_after=trial["changeAfter"],
                    affected_role=trial["affectedRole"], disabled=direction)


def modeling_steps(model, trial, *, predictor="history"):
    episode = modeling_episode(trial)
    view = episode.observe()
    yield frame(view.positions, "Initial observation", "A hidden capability intervention may occur.", 0, "accuracy")
    correct = 0
    for index, recorded in enumerate(trial["actions"]):
        actions = tuple(Walk[name] for name in recorded)
        predictions = tuple(
            (view.positions[role], view.positions[1 - role]) if predictor == "last"
            else model.predict(role, view, actions[role], include_history=predictor == "history")
            for role in range(2)
        )
        markers = [
            {"cell": cell, "label": f"Agent {role + 1} predicted {target}", "kind": "prediction"}
            for role, pair in enumerate(predictions) for target, cell in zip(("self", "partner"), pair, strict=True)
        ]
        yield frame(view.positions, f"Predictions · turn {index + 1}", "Both predictions are sealed before resolution.",
                    correct / (4 * index) if index else 0, "accuracy", predictions=markers)
        result = episode.step(actions, predictions)
        view = episode.observe()
        correct += sum(result.self_correct) + sum(result.partner_correct)
        detail = (f"Agent 1 intended {actions[0].name.lower()} · Agent 2 intended {actions[1].name.lower()}"
                  f" · {result.phase} intervention point · self {sum(result.self_correct)}/2 · partner {sum(result.partner_correct)}/2")
        yield frame(view.positions, f"Observed outcome · turn {index + 1}", detail,
                    correct / (4 * (index + 1)), "accuracy", "complete" if index + 1 == len(trial["actions"]) else "running",
                    predictions=markers,
                    predictionScore={"phase": result.phase, "self": result.self_correct, "partner": result.partner_correct})


def scored_message(sender, receiver, candidates, target, condition, replacement=None):
    episode = Communication(candidates, target=target, channel=Channel(condition), replacement=replacement)
    episode.send(None if condition == "fixed" else sender.send(episode.observe_sender()))
    delivered = episode.observe_receiver().symbol
    choice = delivered if condition == "fixed" else receiver.receive(delivered)
    return {"sent": episode.wire.sent, "received": delivered, "target": target,
            "choice": choice, "score": episode.commit(choice), "bits": episode.wire.bits}


def cross_message_steps(sender, receiver, candidates, target, condition):
    actors = ((2, 0), (2, 4))
    yield frame(actors, "Private target assigned", "The sender receives the private candidate index.", 0, "correct choices")
    episode = Communication(candidates, target=target, channel=Channel(condition))
    episode.send(sender.send(episode.observe_sender()))
    delivered = episode.observe_receiver().symbol
    token = {} if delivered is None else {"token": {"from": "sender", "text": f"T{delivered}"}}
    yield frame(actors, "Message erased" if delivered is None else "Message delivered",
                f"Sender sent T{episode.wire.sent} · receiver received " + ("nothing." if delivered is None else f"T{delivered}."),
                0, "correct choices", **token)
    choice = receiver.receive(delivered)
    score = episode.commit(choice)
    yield frame(actors, "Choice scored", f"Receiver chose {'AB'[choice]} · target was {'AB'[target]}.",
                score, "correct choices", "correct" if score else "incorrect",
                predictions=[{"cell": candidates[choice], "label": "Receiver choice", "kind": "input"}])
