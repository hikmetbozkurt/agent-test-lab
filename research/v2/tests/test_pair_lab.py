from research.v2.scripted_lab import messages
from research.v2.solo import HORIZON


def test_pair_cases_are_opt_in_and_have_distinct_ids():
    from research.v2.solo_live import SOLO_CASES

    assert tuple(SOLO_CASES) == ("agent-1-live", "agent-2-live")
    with_no_checkpoints = next(messages("solo", live_only=True))
    assert all(case["id"] not in SOLO_CASES for case in with_no_checkpoints["cases"])


def test_solo_scores_report_route_excess_for_success_only():
    from research.v2.pair_study import summarize_navigation

    scores = [
        {"outcome": "success", "steps": 4, "blockedMoves": 1, "shortestPath": 2},
        {"outcome": "timeout", "steps": HORIZON, "blockedMoves": 7, "shortestPath": 3},
    ]
    results = summarize_navigation(scores)
    assert results["successRate"] == 0.5
    assert results["timeoutRate"] == 0.5
    assert results["blockedActionRate"] == 8 / (4 + HORIZON)
    assert results["meanExcessMovesOnSuccess"] == 2
    assert summarize_navigation(scores[1:])["meanExcessMovesOnSuccess"] is None


def test_transfer_cases_preserve_reference_controls_and_require_adapters():
    from research.v2.live_lab import live_cases
    from research.v2.pair_live import PAIR_CASES

    for scenario in ("cooperation", "communication"):
        reference = live_cases(scenario)
        with_pair = live_cases(scenario, adapters=True)
        assert with_pair[-len(reference):] == reference
        assert set(PAIR_CASES[scenario]) <= {case["id"] for case in with_pair}


def test_message_intervention_changes_only_delivery_before_receiver_decision():
    from research.v2.pair_live import message_trial

    class Pair:
        def send(self, target):
            assert target == 1
            return 3

        def receive(self, delivered):
            return 1 if delivered == 3 else 0

    clean = message_trial(Pair(), ((2, 3), (3, 4)), 1, "clean")
    erased = message_trial(Pair(), ((2, 3), (3, 4)), 1, "erased")
    assert clean == {"target": 1, "sent": 3, "received": 3, "bits": 2, "choice": 1, "score": 1}
    assert erased == {**clean, "received": None, "choice": 0, "score": 0}


def test_movement_training_covers_all_goal_cells_and_excludes_test_layouts():
    from research.v2.lab_manifest import load_manifest
    from research.v2.pair_training import movement_layouts
    from research.v2.solo import CELLS

    manifest, _ = load_manifest()
    reserved = {frozenset(map(tuple, layout["walls"]))
                for layout in manifest["scenarios"]["cooperation"]["initial"]["layouts"]}
    maps = movement_layouts(17)
    assert {grid.goal for grid in maps if not grid.walls} == set(CELLS)
    assert not ({grid.walls for grid in maps} & reserved)
