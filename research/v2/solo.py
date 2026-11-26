"""Deterministic solo navigation task for Agent Test Lab recurrent policies."""

from collections import deque
from dataclasses import dataclass
from enum import IntEnum
from functools import cached_property
from itertools import combinations, product
from random import Random
from types import MappingProxyType
from typing import Literal, Mapping

SIDE = 5
HORIZON = 12
CELLS = tuple(product(range(SIDE), repeat=2))
OBSERVATION_SIZE = 3 * len(CELLS)
Cell = tuple[int, int]
Outcome = Literal["success", "timeout"]


class Action(IntEnum):
    NORTH = 0
    EAST = 1
    SOUTH = 2
    WEST = 3


OFFSETS = ((-1, 0), (0, 1), (1, 0), (0, -1))


@dataclass(frozen=True)
class Grid:
    start: Cell
    goal: Cell
    walls: frozenset[Cell]

    def __post_init__(self) -> None:
        if (
            self.start == self.goal
            or self.start not in CELLS
            or self.goal not in CELLS
            or self.start in self.walls
            or self.goal in self.walls
            or not self.walls.issubset(CELLS)
        ):
            raise ValueError("start and goal must be distinct free cells on the board")
        if self.start not in self.distances():
            raise ValueError("goal is unreachable from the start")

    def move(self, position: Cell, action: Action) -> Cell:
        row, column = position
        dr, dc = OFFSETS[action]
        target = row + dr, column + dc
        if target in CELLS and target not in self.walls:
            return target
        return position

    @cached_property
    def _distances(self) -> Mapping[Cell, int]:
        distances = {self.goal: 0}
        pending = deque([self.goal])
        while pending:
            position = pending.popleft()
            for action in Action:
                neighbor = self.move(position, action)
                if neighbor not in distances:
                    distances[neighbor] = distances[position] + 1
                    pending.append(neighbor)
        return MappingProxyType(distances)

    def distances(self) -> Mapping[Cell, int]:
        """Shortest distance to goal for each reachable cell, outside policy input."""
        return self._distances

    @cached_property
    def observation_prefix(self) -> tuple[bool, ...]:
        return tuple(cell in self.walls for cell in CELLS) + tuple(
            cell == self.goal for cell in CELLS
        )


@dataclass(frozen=True)
class Step:
    step: int
    action: Action
    position: Cell
    blocked: bool
    reward: float
    outcome: Outcome | None


class SoloEpisode:
    def __init__(self, grid: Grid):
        self.grid = grid
        self.position = grid.start
        self.steps = 0
        self.outcome: Outcome | None = None

    def observation(self) -> tuple[bool, ...]:
        """Flatten wall, goal and current-position planes in row-major order."""
        return self.grid.observation_prefix + tuple(cell == self.position for cell in CELLS)

    def step(self, action: Action) -> Step:
        if self.outcome is not None:
            raise RuntimeError("episode already finished")
        action = Action(action)
        position = self.grid.move(self.position, action)
        blocked = position == self.position
        self.position = position
        self.steps += 1
        reward = -0.10 if blocked else -0.02
        if position == self.grid.goal:
            self.outcome = "success"
            reward = 1.0
        elif self.steps == HORIZON:
            self.outcome = "timeout"
        return Step(self.steps, action, position, blocked, reward, self.outcome)


def _orientations(grid: Grid) -> list[Grid]:
    def rotate(cell: Cell) -> Cell:
        return cell[1], SIDE - 1 - cell[0]

    variants = [grid]
    for _ in range(3):
        prior = variants[-1]
        variants.append(
            Grid(rotate(prior.start), rotate(prior.goal), frozenset(map(rotate, prior.walls)))
        )
    return variants


def map_groups(seed: int) -> tuple[tuple[Grid, ...], ...]:
    """Keep all four rotations of each canonical layout in one group."""
    start, goal, center = (2, 0), (2, 4), (2, 2)
    eligible = [cell for cell in CELLS if cell not in (start, goal, center)]
    layouts = []
    for extras in combinations(eligible, 2):
        reflection = tuple(sorted((SIDE - 1 - row, col) for row, col in extras))
        if extras > reflection:
            continue
        layouts.append(Grid(start, goal, frozenset((center, *extras))))
    Random(seed).shuffle(layouts)
    return tuple(tuple(_orientations(grid)) for grid in layouts)


def map_splits(seed: int = 704) -> tuple[tuple[Grid, ...], tuple[Grid, ...]]:
    """Partition base layouts before rotating them for training or evaluation."""
    groups = map_groups(seed)
    train = tuple(variant for group in groups[:48] for variant in group)
    held_out = tuple(variant for group in groups[48:72] for variant in group)
    return train, held_out
