import pytest

from research.v2.solo import Action, Grid, SoloEpisode, map_splits


@pytest.fixture
def grid():
    return Grid(start=(2, 0), goal=(2, 4), walls=frozenset({(2, 2), (0, 1), (4, 1)}))


def test_wall_keeps_position_and_counts_as_a_step(grid):
    episode = SoloEpisode(grid)
    episode.step(Action.EAST)
    blocked = episode.step(Action.EAST)
    assert blocked.position == (2, 1)
    assert blocked.blocked
    assert blocked.step == 2
    assert blocked.reward == pytest.approx(-0.10)
    assert blocked.outcome is None


def test_observation_shows_only_board_goal_and_position(grid):
    episode = SoloEpisode(grid)
    episode.step(Action.EAST)
    observation = episode.observation()
    assert len(observation) == 75
    assert [index for index, value in enumerate(observation) if value] == [
        1, 12, 21, 39, 61
    ]


def test_going_around_wall_reaches_goal(grid):
    episode = SoloEpisode(grid)
    for action in (Action.EAST, Action.NORTH, Action.EAST, Action.EAST, Action.EAST):
        assert episode.step(action).outcome is None
    final = episode.step(Action.SOUTH)
    assert final.outcome == "success"
    assert final.position == grid.goal
    assert final.step == 6
    assert final.reward == 1.0
    with pytest.raises(RuntimeError, match="finished"):
        episode.step(Action.EAST)


def test_out_of_bounds_attempts_end_at_the_horizon(grid):
    episode = SoloEpisode(grid)
    for _ in range(11):
        blocked = episode.step(Action.WEST)
        assert blocked.outcome is None
        assert blocked.blocked
    final = episode.step(Action.WEST)
    assert final.outcome == "timeout"
    assert final.position == grid.start
    assert final.step == 12


def test_map_splits_have_replayable_disjoint_layouts():
    train, held_out = map_splits()
    assert (train, held_out) == map_splits()
    assert len(set(train)) == 192
    assert len(set(held_out)) == 96
    assert set(train).isdisjoint(held_out)
    for grid in (*train, *held_out):
        assert len(grid.walls) == 3
        assert (2, 2) in grid.walls
        assert grid.distances()[grid.start] in (6, 8)


def test_disconnected_grid_is_rejected():
    with pytest.raises(ValueError, match="unreachable"):
        Grid(start=(0, 0), goal=(0, 2), walls=frozenset({(0, 1), (1, 0)}))
