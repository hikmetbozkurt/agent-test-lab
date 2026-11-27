from research.v2.lab_manifest import study_inputs


def test_replication_layouts_are_grouped_and_disjoint_from_prior_pilot():
    from research.v2.observer_study import learning_layouts

    groups = learning_layouts()
    prior = study_inputs("solo")
    assert len(groups) == 25
    assert all(len(group) == 4 for group in groups)
    assert not {grid for group in groups for grid in group} & (set(prior["exposed"]) | set(prior["evaluation"]))


def test_seed_and_layout_bootstrap_preserves_a_constant_paired_difference():
    from research.v2.observer_study import paired_interval

    assert paired_interval([[0.5, 0.5], [0.5, 0.5]], 101, 10) == [0.5, 0.5]


def test_duplicate_neural_pad_choices_are_not_reassigned_by_the_evaluator():
    from research.v2.live_lab import cooperation_layout
    from research.v2.observer_protocol import read_protocol
    from research.v2.scenario_rules import Walk

    class Pair:
        def move(self, role, view, target):
            assert target == view.pads[0]
            return Walk.WAIT

    class Observer:
        def select_pad(self, role, view, distances):
            return 0

    protocol, _ = read_protocol()
    _, run = cooperation_layout(protocol["cooperation"]["layouts"][0], "self-assigned", False, Pair(), observer=Observer())
    frames = list(run)
    assert frames[0]["assignment"] == {"pads": (0, 0), "duplicate": True}
    assert frames[-1]["status"] == "timeout"


def test_model_prediction_is_sealed_before_outcome_and_can_be_wrong():
    from research.v2.observer_live import modeling_steps
    from research.v2.scenario_rules import Walk

    class Observer:
        def predict(self, role, view, action, *, include_history):
            assert action in (Walk.NORTH, Walk.WAIT)
            return view.positions[role], view.positions[1 - role]

    trial = {"starts": ((2, 0), (2, 4)), "changeAfter": 1, "affectedRole": 0,
             "disabled": "NORTH", "actions": (("NORTH", "WAIT"), ("NORTH", "WAIT"))}
    frames = list(modeling_steps(Observer(), trial))
    assert frames[1]["actors"] == frames[0]["actors"]
    assert "predictionScore" not in frames[1]
    assert frames[2]["predictionScore"]["self"] == (False, True)
    assert frames[4]["predictionScore"]["self"] == (True, True)


def test_cross_play_uses_receiver_weights_and_only_delivered_symbol():
    from research.v2.observer_live import scored_message

    class Sender:
        def send(self, target):
            assert target == 0
            return 1

    class Receiver:
        def receive(self, delivered):
            assert delivered == 3
            return 1

    row = scored_message(Sender(), Receiver(), ((0, 0), (4, 4)), 0, "shuffled", 3)
    assert (row["sent"], row["received"], row["choice"], row["score"]) == (1, 3, 1, 0)
