import json
from urllib.request import urlopen
from threading import Thread

from research.v2.lab_manifest import load_manifest, study_inputs
from research.v2.scripted_lab import messages, make_server


def test_frozen_study_design_has_complete_controls_and_disjoint_navigation_groups():
    design, digest = load_manifest()
    ids = ("solo", "learning", "presence", "cooperation", "communication", "modeling")
    assert tuple(design["scenarios"]) == ids
    assert len(digest) == 64
    for scenario in ids:
        definition = design["scenarios"][scenario]
        assert len(definition["conditions"]) >= 2
        assert definition["primary"] and definition["acceptance"]
        assert study_inputs(scenario) == study_inputs(scenario)
    solo = study_inputs("solo")
    assert set(solo["evaluation"]).isdisjoint(solo["exposed"])
    assert len(solo["evaluation"]) == 96
    assert study_inputs("learning")["checkpoints"] == (0, 4096, 8192, 16384)


def test_frozen_presence_and_communication_control_inputs():
    trials = study_inputs("presence")
    by_id = {trial["id"]: trial for trial in trials}
    for trial in trials:
        donor = by_id[trial["donorId"]]
        assert trial["id"] != donor["id"]
        assert trial["mirrored"] == donor["mirrored"]
        assert trial["donorMoves"] == donor["responsiveMoves"]
    for layout in study_inputs("communication"):
        assert layout["targets"].count(0) == layout["targets"].count(1) == 16
        assert len(layout["randomSymbols"]) == 32


def test_each_script_ends_with_a_real_rule_score():
    design, _ = load_manifest()
    for scenario, definition in design["scenarios"].items():
        for case in definition["scripts"]:
            stream = list(messages(scenario, case["id"]))
            assert stream[0]["source"] == "scripted"
            frames = [item["frame"] for item in stream[1:-1]]
            assert [frame["sequence"] for frame in frames] == list(range(len(frames)))
            assert stream[-1] == {"type": "end", "count": len(frames)}
            assert frames[-1]["score"]["value"] == case["expected"]
            assert frames[-1]["status"] == case["outcome"]
            assert type(frames[-1]["score"]["value"]) in (int, float)


def test_http_stream_matches_the_local_rule_output():
    with make_server(port=0, interval=0) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with urlopen(f"http://127.0.0.1:{server.server_port}/api/lab/cases?scenario=solo") as response:
                catalog = json.load(response)
            assert catalog["scenario"] == "solo"
            assert [item["id"] for item in catalog["cases"]] == ["detour", "timeout"]
            with urlopen(f"http://127.0.0.1:{server.server_port}/api/lab/run?scenario=solo&case=detour") as response:
                assert response.headers.get_content_type() == "application/x-ndjson"
                rows = [json.loads(line) for line in response]
            expected = [json.loads(json.dumps(item)) for item in messages("solo", "detour")]
            assert rows == expected
            assert rows[0]["cases"] == catalog["cases"]
            assert rows[0]["manifest"] == catalog["manifest"]
            assert rows[2]["frame"]["actors"] == rows[1]["frame"]["actors"]
            assert rows[-2]["frame"]["score"]["value"] == 0.84
        finally:
            server.shutdown()
            thread.join()


def test_live_catalog_and_stream_for_every_scenario():
    from research.v2.live_lab import live_cases

    design, _ = load_manifest()
    for scenario in design["scenarios"]:
        cases = live_cases(scenario)
        for case in cases:
            rows = list(messages(scenario, case["id"], seed=17, live_only=True))
            assert rows[0]["source"] == "live-policy"
            assert rows[0]["policy"] and rows[0]["seed"] == 17
            assert rows[0]["cases"] == cases
            frames = [row["frame"] for row in rows[1:-1]]
            assert frames[0]["status"] == "running"
            assert frames[-1]["status"] != "running"
            assert rows[-1]["count"] == len(frames)
            assert [frame["sequence"] for frame in frames] == list(range(len(frames)))
            assert rows == list(messages(scenario, case["id"], seed=17, live_only=True))


def test_seed_changes_runtime_decisions_and_environment_reports_failures():
    def frames(scenario, case, seed):
        return [row["frame"] for row in messages(scenario, case, seed=seed, live_only=True) if row["type"] == "frame"]

    solo = [frames("solo", "uniform", seed) for seed in range(8)]
    assert len({tuple(frame["detail"] for frame in run) for run in solo}) > 1
    blocked = [(prior, frame) for run in solo for prior, frame in zip(run, run[1:])
               if "blocked by wall or boundary" in frame["detail"]]
    assert blocked
    assert all(prior["actors"] == frame["actors"] and prior["score"]["value"] > frame["score"]["value"]
               for prior, frame in blocked)
    assert any(frame["status"] == "timeout" for _, frame in blocked)
    assert any(run[-1]["status"] == "timeout" for run in solo)
    learning = frames("learning", "task-feedback", 17)
    assert len([frame for frame in learning if frame.get("reset")]) == 3
    assert all(frame["label"].startswith("Attempt") for frame in learning if frame.get("reset"))
    clean = frames("communication", "clean", 17)
    erased = frames("communication", "erased", 17)
    assert clean[1]["token"]["text"].startswith("T")
    assert "token" not in erased[1]
    assert frames("cooperation", "solo-control", 17)[-1]["status"] == "timeout"
    assert any("after" in frame["detail"].lower() for frame in frames("modeling", "capability-change", 17))
