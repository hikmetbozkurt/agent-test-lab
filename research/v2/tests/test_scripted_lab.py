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
