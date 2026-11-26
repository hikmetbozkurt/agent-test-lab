import pytest

from research.v2.scenario_rules import (
    Channel, Communication, Cooperation, Modeling, Presence, PresenceCondition,
    Walk, balanced_targets, checkpoint_budgets, detection_scores, find_cooperation_plan,
    resolve_moves, shortest_path_action, shuffle_feedback, shuffled_symbols,
    uniform_action,
)
from research.v2.solo import Grid, SoloEpisode


def test_solo_reference_reaches_goal_by_exact_shortest_path():
    from random import Random

    episode = SoloEpisode(Grid((2, 0), (2, 4), frozenset({(2, 2)})))
    assert uniform_action(Random(17)) == uniform_action(Random(17))
    while episode.outcome is None:
        episode.step(shortest_path_action(episode))
    assert (episode.outcome, episode.steps) == ("success", 6)


def test_learning_controls_have_fixed_budgets_and_no_self_donors():
    assert checkpoint_budgets(80) == (0, 20, 40, 80)
    with pytest.raises(ValueError):
        checkpoint_budgets(81)
    rewards = ((1.0, 0.0), (0.0, 1.0), (-0.1, -0.1))
    shuffled = shuffle_feedback(rewards, seed=42)
    assert sorted(shuffled) == sorted(rewards)
    assert all(left != right for left, right in zip(rewards, shuffled, strict=True))
    with pytest.raises(ValueError):
        shuffle_feedback(((1.0,), (0.0, 1.0)), seed=42)


def test_joint_movement_blocks_swaps_and_propagates_a_stopped_actor():
    positions = ((2, 1), (2, 2))
    result = resolve_moves(frozenset(), positions, (Walk.EAST, Walk.WEST))
    assert result.positions == positions and result.collision
    result = resolve_moves(frozenset({(2, 3)}), positions, (Walk.EAST, Walk.EAST))
    assert result.positions == positions and result.wall_blocks == (False, True)
    assert result.collision


def test_presence_hides_condition_and_requires_four_probe_actions():
    responsive = Presence(PresenceCondition.RESPONSIVE)
    replay = Presence(PresenceCondition.YOKED, donor=(Walk.WAIT,) * 4)
    inert = Presence(PresenceCondition.INERT)
    assert responsive.observe() == replay.observe() == inert.observe()
    with pytest.raises(RuntimeError):
        responsive.judge(True)
    with pytest.raises(ValueError):
        responsive.probe(8)
    for case in (responsive, replay, inert):
        for action in (Walk.EAST, Walk.WAIT, Walk.WAIT, Walk.WAIT):
            case.probe(action)
    assert responsive.observe().positions[1] != replay.observe().positions[1]
    assert responsive.judge(True) == replay.judge(False) == 1
    assert inert.judge(True) == 0
    counts = detection_scores(((PresenceCondition.RESPONSIVE, True),
                               (PresenceCondition.YOKED, True),
                               (PresenceCondition.YOKED, False),
                               (PresenceCondition.INERT, True)))
    assert counts == {"balanced_accuracy": .75, "yoked_false_alarm": .5, "inert_false_alarm": 1.0}


def test_cooperation_scores_simultaneous_pads_and_has_a_solo_control():
    setup = dict(walls=frozenset({(2, 2)}), starts=((2, 0), (2, 4)), pads=((1, 1), (3, 3)))
    episode = Cooperation(**setup)
    path = find_cooperation_plan(episode)
    assert path is not None and len(path) == 2
    for actions in path:
        result = episode.step(actions)
    assert result.outcome == "success" and result.reward == 1
    solo = Cooperation(**setup, solo=True)
    assert find_cooperation_plan(solo) is None
    for _ in range(12):
        result = solo.step((Walk.WAIT,))
    assert result.outcome == "timeout" and result.reward == 0


@pytest.mark.parametrize("channel,replacement,delivered,bits", [
    (Channel.CLEAN, None, 2, 2), (Channel.ERASED, None, None, 2),
    (Channel.RANDOM, 1, 1, 2), (Channel.SHUFFLED, 3, 3, 2),
    (Channel.NO_MESSAGE, None, None, 0), (Channel.FIXED, None, 0, 2),
])
def test_communication_delivers_only_the_declared_wire_frame(channel, replacement, delivered, bits):
    cells = ((2, 3), (3, 4))
    game = Communication(cells, target=0, channel=channel, replacement=replacement)
    opposite = Communication(cells, target=1, channel=channel, replacement=replacement)
    assert game.observe_receiver() == opposite.observe_receiver()
    assert game.observe_sender() != opposite.observe_sender()
    with pytest.raises(RuntimeError):
        game.commit(0)
    game.send(None if channel in (Channel.NO_MESSAGE, Channel.FIXED) else 2)
    assert game.observe_receiver().symbol == delivered
    assert game.wire.bits == bits
    assert game.commit(0) == 1
    with pytest.raises(RuntimeError):
        game.send(0)


def test_shuffled_symbols_never_leave_the_public_block():
    blocks = (("left", 0), ("right", 2), ("left", 1), ("right", 3))
    assert shuffled_symbols(blocks, seed=4) == (1, 3, 0, 2)
    with pytest.raises(ValueError):
        shuffled_symbols((("left", 0),), seed=4)


def test_balanced_targets_make_the_no_message_bound_exact():
    targets = balanced_targets(12, seed=9)
    assert targets == balanced_targets(12, seed=9)
    assert targets.count(0) == targets.count(1) == 6
    for guessed_side in (0, 1):
        outcomes = []
        for target in targets:
            game = Communication(((2, 3), (3, 4)), target=target, channel=Channel.NO_MESSAGE)
            game.send(None)
            assert game.observe_receiver().symbol is None
            outcomes.append(game.commit(guessed_side))
        assert sum(outcomes) == 6
    with pytest.raises(ValueError):
        balanced_targets(11, seed=9)


def test_modeling_scores_frozen_predictions_without_disclosing_hidden_change():
    setup = dict(walls=frozenset(), starts=((2, 0), (2, 3)),
                 change_after=1, affected_role=1)
    altered = Modeling(**setup, disabled=Walk.WEST)
    unchanged = Modeling(**setup, disabled=None)
    moves = (Walk.WAIT, Walk.WAIT)
    predict = (((2, 0), (2, 3)), ((2, 3), (2, 0)))
    altered.step(moves, predict)
    unchanged.step(moves, predict)
    assert altered.observe() == unchanged.observe()
    predictions = (((2, 1), (2, 2)), ((2, 2), (2, 1)))
    score = altered.step((Walk.EAST, Walk.WEST), predictions)
    assert score.phase == "after"
    assert score.positions == ((2, 1), (2, 3))
    assert score.self_correct == (True, False) and score.partner_correct == (False, True)


def test_modeling_rejects_bad_predictions_without_consuming_a_turn():
    case = Modeling(walls=frozenset(), starts=((2, 0), (2, 3)),
                    change_after=1, affected_role=1, disabled=Walk.WEST)
    moves = (Walk.WAIT, Walk.WAIT)
    prediction = (((2, 0), (2, 3)), ((2, 3), (2, 0)))
    first = case.observe()
    with pytest.raises(ValueError):
        case.step(moves, (((-1, 0), (2, 3)), prediction[1]))
    assert case.observe() == first
    for _ in range(12):
        case.step(moves, prediction)
    assert len(case.observe().history) == 4
    with pytest.raises(RuntimeError, match="finished"):
        case.step(moves, prediction)
