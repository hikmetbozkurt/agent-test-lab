"""Loopback-only streams for live policies and deterministic rule fixtures."""

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from itertools import chain
import json
from pathlib import Path
from time import sleep
from urllib.parse import parse_qs, urlsplit

from .lab_frames import board, frame, navigation_steps
from .live_lab import live_cases, live_scenario
from .observer_live import CROSS_CASES, OBSERVER_CASES, load_observer
from .observer_protocol import read_protocol
from .pair_live import PAIR_CASES, PairedPolicies, load_adapters
from .lab_manifest import load_manifest, modeling_actions
from .scenario_rules import Channel, Communication, Cooperation, Modeling, Presence, PresenceCondition, Walk
from .solo import Action, Grid, SoloEpisode
from .solo_live import SOLO_CASES, SoloPilot, agent_actions, load_pilot


def navigation(case):
    grid = Grid(tuple(case["start"]), tuple(case["goal"]), frozenset(map(tuple, case["walls"])))
    attempts = case["attempts"] if "attempts" in case else [case["moves"]]
    for index, actions in enumerate(attempts):
        yield from navigation_steps(SoloEpisode(grid), (Action[name] for name in actions), index=index)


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


def case_choices(config, pilot=None):
    choices = [{"id": item["id"], "label": item["label"]} for item in config["scripts"]]
    if pilot is not None:
        choices.extend({"id": key, "label": f"{name} · Held-out navigation"} for key, name in SOLO_CASES.items())
    return choices


def messages(scenario, case_id=None, pilot=None, *, seed=17, live_only=False, adapters=None, observer=None, partner=None):
    manifest, digest = load_manifest()
    config = manifest["scenarios"][scenario]
    pilot = pilot if scenario == "solo" else None
    live = case_id in SOLO_CASES and pilot is not None
    choices = live_cases(scenario, pilot is not None, adapters is not None, observer is not None, partner is not None) if live_only else case_choices(config, pilot)
    if live_only and case_id is None:
        case_id = choices[0]["id"]
        live = case_id in SOLO_CASES
    cases = [] if live_only else config["scripts"]
    case = (cases[0] if cases else None) if case_id is None else next((item for item in cases if item["id"] == case_id), None)
    policy_case = live_only and any(entry["id"] == case_id for entry in choices) and not live
    if case is None and not live and not policy_case:
        raise KeyError(case_id)
    provenance = {"source": "scripted"}
    if live:
        case = {"id": case_id, "condition": "policy"}
        index = tuple(SOLO_CASES).index(case_id)
        policy = SOLO_CASES[case_id]
        map_id, grid = pilot.select_map(seed)
        provenance = {"source": "inference-generated", "checkpoint": pilot.checkpoints[index].digest,
                      "map": map_id, "policy": policy, "agentId": index + 1, "seed": seed}
        terrain = board(grid.walls, (grid.goal, "Goal", "goal"))
        episode = SoloEpisode(grid)
        steps = navigation_steps(episode, agent_actions(pilot, episode, index), agent=policy)
    elif policy_case:
        case = {"id": case_id, "condition": case_id}
        policy, terrain, steps = live_scenario(scenario, case_id, seed, config["initial"], adapters, observer, partner)
        provenance = {"source": "live-policy", "policy": policy, "seed": seed}
        if case_id in PAIR_CASES.get(scenario, {}):
            provenance.update(source="inference-generated", checkpoint=adapters.digest, trainingSeed=adapters.seed)
        if case_id in OBSERVER_CASES.get(scenario, {}) or (scenario == "communication" and case_id in CROSS_CASES):
            observed = case_id in OBSERVER_CASES.get(scenario, {})
            checkpoint = observer if observed else adapters
            _, protocol = read_protocol()
            provenance.update(source="inference-generated", checkpoint=checkpoint.digest,
                              trainingSeed=checkpoint.seed, observationProtocol=protocol)
            if scenario == "presence" and seed % 2:
                provenance["roleOrderReversed"] = True
            if scenario == "communication" and case_id != "agent-pair-new-layout":
                provenance.update(partnerSeed=partner.seed, partnerCheckpoint=partner.digest)
    elif scenario in ("solo", "learning"):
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
        "type": "start", "version": 1, **provenance, "scenario": scenario,
        "case": case["id"], "condition": case["condition"], "manifest": digest,
        "board": terrain, "cases": choices,
    }
    count = 0
    for count, step in enumerate(steps, start=1):
        yield {"type": "frame", "frame": {"sequence": count - 1, **step}}
    yield {"type": "end", "count": count}


def make_server(port=4175, interval=0.7, pilot: SoloPilot | None = None, adapters: PairedPolicies | None = None, *,
                observer=None, partner=None):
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
            live_only = params.get("mode") == ["live"]
            if url.path == "/api/lab/cases":
                manifest, digest = load_manifest()
                config = manifest["scenarios"].get(scenario)
                if config is None:
                    self.send_error(404, "Unknown scenario")
                    return
                solo_pilot = pilot if scenario == "solo" else None
                choices = live_cases(scenario, solo_pilot is not None, adapters is not None, observer is not None, partner is not None) if live_only else case_choices(config, solo_pilot)
                data = json.dumps({"scenario": scenario, "manifest": digest, "cases": choices}).encode()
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
            try:
                seed = int(params.get("seed", ["17"])[0])
                if not 0 <= seed <= 2147483647:
                    raise ValueError
            except ValueError:
                self.send_error(400, "Seed must be an integer from 0 to 2147483647")
                return
            stream = messages(scenario, params.get("case", [None])[0], pilot, seed=seed, live_only=live_only, adapters=adapters, observer=observer, partner=partner)
            try:
                header = next(stream)
            except KeyError:
                self.send_error(404, "Unknown scenario or case")
                return
            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            try:
                for item in chain((header,), stream):
                    self.wfile.write(json.dumps(item, separators=(",", ":"), allow_nan=False).encode() + b"\n")
                    self.wfile.flush()
                    if item["type"] == "frame":
                        sleep(interval)
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                return
            except (ImportError, RuntimeError, OSError, ValueError) as error:
                self.log_error("Lab run failed: %s", str(error))
                self.wfile.write(b'{"type":"error","message":"The policy run failed. Check the lab service terminal."}\n')
                self.wfile.flush()

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=4175)
    parser.add_argument("--solo-pilot", "--agent-1-pilot", dest="solo_pilot", type=Path,
                        help="Enable the two archived policies from a local pilot directory")
    parser.add_argument("--pair-adapters", type=Path, help="Task heads fitted against the same two solo checkpoints")
    parser.add_argument("--observer-heads", type=Path, help="Observation heads trained on the selected pair")
    parser.add_argument("--cross-partner", type=Path, help="Differently trained partner checkpoint for cross-play")
    args = parser.parse_args()
    if (args.observer_heads or args.cross_partner) and not args.pair_adapters:
        parser.error("--observer-heads and --cross-partner require --pair-adapters.")
    if args.pair_adapters and not args.solo_pilot:
        parser.error("--pair-adapters requires --solo-pilot.")
    try:
        pilot = load_pilot(args.solo_pilot) if args.solo_pilot else None
        adapters = load_adapters(args.pair_adapters, pilot) if args.pair_adapters else None
        observer = load_observer(args.observer_heads, adapters) if args.observer_heads else None
        partner = load_adapters(args.cross_partner, pilot) if args.cross_partner else None
        if partner is not None and partner.seed == adapters.seed:
            raise ValueError("Cross-play requires different head-training seeds.")
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, ImportError) as error:
        parser.error(f"Could not verify model artifacts: {error}")
    with make_server(port=args.port, pilot=pilot, adapters=adapters, observer=observer, partner=partner) as server:
        mode = "Archived pair enabled for manual solo runs" if pilot else "live reference policies"
        print(f"Lab rule service on http://127.0.0.1:{server.server_port} ({mode})", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
