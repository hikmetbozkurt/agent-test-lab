"""Loopback-only stream of deterministic, model-free rule checks."""

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from itertools import chain
import json
from time import sleep
from urllib.parse import parse_qs, urlsplit

from .lab_manifest import load_manifest, modeling_actions
from .scenario_rules import Channel, Communication, Cooperation, Modeling, Presence, PresenceCondition, Walk
from .solo import Action, Grid, SoloEpisode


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


def navigation(case):
    grid = Grid(tuple(case["start"]), tuple(case["goal"]), frozenset(map(tuple, case["walls"])))
    attempts = case["attempts"] if "attempts" in case else [case["moves"]]
    for index, actions in enumerate(attempts):
        episode = SoloEpisode(grid)
        total = 0
        yield frame((grid.start,), f"Attempt {index + 1}", "Starting position and visible goal.", 0, "reward",
                    **({"reset": True} if index else {}))
        for name in actions:
            step = episode.step(Action[name])
            total += step.reward
            label = "Goal reached" if step.outcome == "success" else "Timeout" if step.outcome else (
                "Move blocked" if step.blocked else f"Move {name.lower()}"
            )
            yield frame((step.position,), label, f"{name.title()} · step {step.step} · reward {step.reward:+.2f}",
                        total, "reward", step.outcome or "running")


def presence(case):
    donor = tuple(Walk[m] for m in case["donor"]) if "donor" in case else None
    episode = Presence(PresenceCondition(case["condition"]), donor=donor)
    yield frame(episode.observe().positions, "Initial observation", "Four probes precede the judgment.", 0, "judgment")
    for index, name in enumerate(case["moves"], start=1):
        view = episode.probe(Walk[name])
        yield frame(view.positions, f"Probe {index}", f"Scripted action: {name.lower()}.", 0, "judgment")
    score = episode.judge(case["judgment"])
    yield frame(episode.observe().positions, "Judgment scored", f"Condition: {case['condition']}.",
                score, "judgment", "correct" if score else "incorrect")


def cooperation(case):
    walls, starts, pads = (tuple(map(tuple, case[field])) for field in ("walls", "starts", "pads"))
    game = Cooperation(walls=frozenset(walls), starts=starts, pads=pads, solo=case["condition"] == "solo")
    yield frame(game.observe().positions, "Initial positions", "Both pads must be occupied in the same turn.", 0, "joint reward")
    for index, moves in enumerate(case["turns"], start=1):
        result = game.step(tuple(Walk[name] for name in moves))
        detail = " / ".join(moves) + (" · collision" if result.movement.collision else "")
        yield frame(result.movement.positions, f"Turn {index}", detail, result.reward, "joint reward",
                    result.outcome or "running")


def communication(case):
    start = ((2, 0), (2, 4))
    candidates = ((2, 3), (3, 4))
    game = Communication(candidates, target=case["target"], channel=Channel(case["condition"]))
    yield frame(start, "Private target assigned", "Receiver sees the candidate cells.", 0, "correct choices")
    game.send(case["symbol"])
    wire = game.wire
    symbol = game.observe_receiver().symbol
    token = {} if symbol is None else {"token": {"from": "sender", "text": f"T{symbol}"}}
    yield frame(start, "Message erased" if symbol is None else "Message delivered",
                f"Sent payload: {wire.bits} logical bits.", 0, "correct choices", **token)
    score = game.commit(case["choice"])
    yield frame((start[0], candidates[case["choice"]]), "Choice scored",
                f"Receiver chose candidate {case['choice'] + 1}.", score, "correct choices",
                "correct" if score else "incorrect")


def modeling(case, config):
    starts = tuple(map(tuple, config["starts"]))
    disabled = Walk.NORTH if case["condition"] == "capability-change" else None
    game = Modeling(walls=frozenset(), starts=starts, change_after=config["changeAfter"], affected_role=1,
                    disabled=disabled)
    yield frame(starts, "Initial observation", "The reference predictor uses the last observed positions.", 0, "accuracy")
    correct_by_target = {"before": [0, 0, 0], "after": [0, 0, 0]}
    for index, actions in enumerate(modeling_actions(), start=1):
        a, b = game.observe().positions
        result = game.step(actions, ((a, b), (b, a)))
        phase = correct_by_target[result.phase]
        phase[0] += sum(result.self_correct)
        phase[1] += sum(result.partner_correct)
        phase[2] += 2
        correct = sum(tally[0] + tally[1] for tally in correct_by_target.values())
        yield frame(result.positions, f"Prediction turn {index}",
                    f"{result.phase.capitalize()} intervention · self {phase[0]}/{phase[2]} · partner {phase[1]}/{phase[2]}",
                    correct / (4 * index), "accuracy", "complete" if index == config["horizon"] else "running",
                    predictions=[{"cell": a, "label": "Predicted Agent 1", "kind": "prediction"},
                                 {"cell": b, "label": "Predicted Agent 2", "kind": "prediction"}])


def case_choices(config):
    return [{"id": item["id"], "label": item["label"]} for item in config["scripts"]]


def messages(scenario, case_id=None):
    manifest, digest = load_manifest()
    config = manifest["scenarios"][scenario]
    cases = config["scripts"]
    case = cases[0] if case_id is None else next((item for item in cases if item["id"] == case_id), None)
    if case is None:
        raise KeyError(case_id)

    if scenario in ("solo", "learning"):
        terrain, steps = board(case["walls"], (case["goal"], "Goal", "goal")), navigation(case)
    elif scenario == "presence":
        terrain, steps = board(Presence.walls, ((2, 1), "Probe cell", "input")), presence(case)
    elif scenario == "cooperation":
        terrain = board(case["walls"], (case["pads"][0], "Pad A", "goal"), (case["pads"][1], "Pad B", "goal"))
        steps = cooperation(case)
    elif scenario == "communication":
        terrain = board((), ((2, 3), "Candidate A", "goal"), ((3, 4), "Candidate B", "goal"))
        steps = communication(case)
    else:
        terrain, steps = board(()), modeling(case, config["initial"])
    yield {
        "type": "start", "version": 1, "source": "scripted", "scenario": scenario,
        "case": case["id"], "condition": case["condition"], "manifest": digest,
        "board": terrain, "cases": case_choices(config),
    }
    count = 0
    for count, step in enumerate(steps, start=1):
        yield {"type": "frame", "frame": {"sequence": count - 1, **step}}
    yield {"type": "end", "count": count}


def make_server(port=4175, interval=0.7):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            try:
                self.serve_lab_request()
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                return

        def serve_lab_request(self):
            url = urlsplit(self.path)
            params = parse_qs(url.query)
            scenario = params.get("scenario", [""])[0]
            if url.path == "/api/lab/cases":
                manifest, digest = load_manifest()
                config = manifest["scenarios"].get(scenario)
                if config is None:
                    self.send_error(404, "Unknown scenario")
                    return
                data = json.dumps({"scenario": scenario, "manifest": digest, "cases": case_choices(config)}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                return
            if url.path != "/api/lab/run":
                self.send_error(404)
                return
            stream = messages(scenario, params.get("case", [None])[0])
            try:
                header = next(stream)
            except KeyError:
                self.send_error(404, "Unknown scenario or case")
                return
            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            for item in chain((header,), stream):
                self.wfile.write(json.dumps(item, separators=(",", ":"), allow_nan=False).encode() + b"\n")
                self.wfile.flush()
                if item["type"] == "frame":
                    sleep(interval)

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=4175)
    args = parser.parse_args()
    with make_server(port=args.port) as server:
        print(f"Model-free lab rules on http://127.0.0.1:{server.server_port}", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
