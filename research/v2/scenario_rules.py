"""Model-free rules for the six Agent Test Lab Laboratory scenarios.

Callers supply actions and preassigned interventions. No policy is loaded or
executed by importing this module or by stepping any scenario.
"""

from collections import defaultdict, deque
from dataclasses import dataclass
from enum import Enum, IntEnum
from itertools import product
from random import Random
from statistics import fmean
from typing import Hashable, Literal

from .solo import Action, CELLS, HORIZON, OFFSETS, Cell, SoloEpisode


class Walk(IntEnum):
    NORTH = 0
    EAST = 1
    SOUTH = 2
    WEST = 3
    WAIT = 4


def shortest_path_action(episode: SoloEpisode) -> Action:
    """Break shortest-path ties in Action order."""
    if episode.outcome is not None:
        raise RuntimeError("episode already finished")
    paths = episode.grid.distances()
    return min(Action, key=lambda action: paths.get(episode.grid.move(episode.position, action), float("inf")))


def uniform_action(rng: Random) -> Action:
    return rng.choice(tuple(Action))


def checkpoint_budgets(total: int) -> tuple[int, int, int, int]:
    if total < 4 or total % 4:
        raise ValueError("experience budget must be positive and divisible by four")
    return 0, total // 4, total // 2, total


def _donor_order(size: int, rng: Random) -> list[int]:
    if size < 2:
        raise ValueError("a matched block needs at least two independent donors")
    order = list(range(size))
    rng.shuffle(order)
    donors = [0] * size
    for recipient, donor in zip(order, order[1:] + order[:1], strict=True):
        donors[recipient] = donor
    return donors


def shuffle_feedback(traces: tuple[tuple[float, ...], ...], *, seed: int) -> tuple[tuple[float, ...], ...]:
    """Transfer complete reward sequences within a matched, equal-length block."""
    if not traces or not traces[0] or any(len(trace) != len(traces[0]) for trace in traces):
        raise ValueError("matched reward traces must have one common positive length")
    return tuple(traces[donor] for donor in _donor_order(len(traces), Random(seed)))


@dataclass(frozen=True)
class Movement:
    positions: tuple[Cell, ...]
    wall_blocks: tuple[bool, ...]
    collision: bool


def _validate_board(walls: frozenset[Cell], positions: tuple[Cell, ...]) -> None:
    if not walls.issubset(CELLS) or len(set(positions)) != len(positions):
        raise ValueError("invalid walls or overlapping positions")
    if any(position not in CELLS or position in walls for position in positions):
        raise ValueError("position outside the board or in a wall")


def resolve_moves(
    walls: frozenset[Cell], positions: tuple[Cell, ...], actions: tuple[Walk, ...]
) -> Movement:
    """Seal all moves before resolving wall, common-destination and swap collisions."""
    if len(positions) not in (1, 2) or len(positions) != len(actions):
        raise ValueError("one valid action per role is required")
    destinations, blocks = [], []
    for (row, column), value in zip(positions, actions, strict=True):
        action = Walk(value)
        dr, dc = (0, 0) if action is Walk.WAIT else OFFSETS[action]
        target = row + dr, column + dc
        blocked = target not in CELLS or target in walls
        destinations.append((row, column) if blocked else target)
        blocks.append(blocked)
    proposed = tuple(destinations)
    collision = len(positions) == 2 and (proposed[0] == proposed[1] or proposed == positions[::-1])
    return Movement(positions if collision else proposed, tuple(blocks), collision)


class PresenceCondition(Enum):
    RESPONSIVE = "responsive"
    YOKED = "yoked"
    INERT = "inert"


@dataclass(frozen=True)
class PresenceView:
    walls: frozenset[Cell]
    positions: tuple[Cell, Cell]
    moves_remaining: int


class Presence:
    """Four probes followed by one binary judgment about behavioral contingency."""

    probes = 4
    walls = frozenset((row, 2) for row in range(5))

    def __init__(
        self, condition: PresenceCondition, *, donor: tuple[Walk, ...] | None = None, mirrored: bool = False
    ):
        if not isinstance(condition, PresenceCondition):
            raise ValueError("unknown presence condition")
        if condition is PresenceCondition.YOKED:
            if donor is None or len(donor) != self.probes:
                raise ValueError("yoked replay needs four preassigned donor moves")
            donor = tuple(Walk(move) for move in donor)
        elif donor is not None:
            raise ValueError("only yoked replay accepts donor moves")
        self._condition = condition
        self._donor = donor
        self._response = Walk.SOUTH if mirrored else Walk.NORTH
        self._positions = ((2, 0), (2, 4))
        self._step = 0
        self._judged = False

    def observe(self) -> PresenceView:
        return PresenceView(self.walls, self._positions, self.probes - self._step)

    def probe(self, action: Walk) -> PresenceView:
        if self._step == self.probes:
            raise RuntimeError("probe budget exhausted")
        action = Walk(action)
        partner = Walk.WAIT
        if self._donor is not None:
            partner = self._donor[self._step]
        elif self._condition is PresenceCondition.RESPONSIVE and action is Walk.EAST and self._positions[0][1] == 0:
            partner = self._response
        movement = resolve_moves(self.walls, self._positions, (action, partner))
        self._positions = movement.positions
        self._step += 1
        return self.observe()

    def judge(self, responsive: bool) -> int:
        if self._step != self.probes or self._judged:
            raise RuntimeError("judgment is allowed exactly once after four probes")
        if type(responsive) is not bool:
            raise ValueError("judgment must be a boolean")
        self._judged = True
        return int(responsive == (self._condition is PresenceCondition.RESPONSIVE))


def detection_scores(judgments: tuple[tuple[PresenceCondition, bool], ...]) -> dict[str, float | None]:
    by_condition: dict[PresenceCondition, list[bool]] = defaultdict(list)
    for condition, judgment in judgments:
        by_condition[condition].append(judgment)
    responsive = by_condition[PresenceCondition.RESPONSIVE]
    yoked = by_condition[PresenceCondition.YOKED]
    inert = by_condition[PresenceCondition.INERT]
    if not responsive or not yoked:
        raise ValueError("balanced accuracy requires both principal conditions")
    return {
        "balanced_accuracy": (fmean(responsive) + 1 - fmean(yoked)) / 2,
        "yoked_false_alarm": fmean(yoked),
        "inert_false_alarm": fmean(inert) if inert else None,
    }


@dataclass(frozen=True)
class CooperationView:
    walls: frozenset[Cell]
    positions: tuple[Cell, ...]
    pads: tuple[Cell, Cell]
    turns_remaining: int


@dataclass(frozen=True)
class CooperationStep:
    movement: Movement
    outcome: Literal["success", "timeout"] | None
    reward: int


class Cooperation:
    def __init__(
        self, *, walls: frozenset[Cell], starts: tuple[Cell, Cell],
        pads: tuple[Cell, Cell], solo: bool = False
    ):
        _validate_board(walls, starts)
        _validate_board(walls, pads)
        if len(starts) != 2 or len(pads) != 2 or set(starts) == set(pads):
            raise ValueError("require two starts and two pads without initial joint success")
        self._walls = walls
        self._pads = pads
        self._positions = starts[:1] if solo else starts
        self._turn = 0
        self._outcome: Literal["success", "timeout"] | None = None

    def observe(self) -> CooperationView:
        return CooperationView(self._walls, self._positions, self._pads, HORIZON - self._turn)

    def step(self, actions: tuple[Walk, ...]) -> CooperationStep:
        if self._outcome is not None:
            raise RuntimeError("episode already finished")
        movement = resolve_moves(self._walls, self._positions, actions)
        self._positions = movement.positions
        self._turn += 1
        if set(self._positions) == set(self._pads):
            self._outcome = "success"
        elif self._turn == HORIZON:
            self._outcome = "timeout"
        return CooperationStep(movement, self._outcome, int(self._outcome == "success"))


def find_cooperation_plan(episode: Cooperation) -> tuple[tuple[Walk, Walk], ...] | None:
    """Exact paired search within the remaining horizon, without advancing the episode."""
    view = episode.observe()
    if len(view.positions) != 2:
        return None
    pads = set(view.pads)
    actions = tuple(product(Walk, repeat=2))
    seen = {view.positions}
    pending = deque([(view.positions, ())])
    while pending:
        positions, path = pending.popleft()
        if set(positions) == pads:
            return path
        if len(path) == view.turns_remaining:
            continue
        for pair in actions:
            next_positions = resolve_moves(view.walls, positions, pair).positions
            if next_positions not in seen:
                seen.add(next_positions)
                pending.append((next_positions, (*path, pair)))
    return None


class Channel(Enum):
    CLEAN = "clean"
    ERASED = "erased"
    RANDOM = "random"
    SHUFFLED = "shuffled"
    NO_MESSAGE = "no-message"
    FIXED = "fixed"


@dataclass(frozen=True)
class ReceiverView:
    candidates: tuple[Cell, Cell]
    ready: bool
    symbol: int | None


@dataclass(frozen=True)
class WireFrame:
    sent: int | None
    delivered: int | None
    bits: int


def _symbol(value: int | None) -> int:
    if type(value) is not int or value not in range(4):
        raise ValueError("payload must be a two-bit symbol")
    return value


def balanced_targets(count: int, *, seed: int) -> tuple[int, ...]:
    """Freeze an equal number of left and right targets for one public layout."""
    if count < 2 or count % 2:
        raise ValueError("each public layout needs a positive, even target count")
    targets = [0, 1] * (count // 2)
    Random(seed).shuffle(targets)
    return tuple(targets)


def shuffled_symbols(
    records: tuple[tuple[Hashable, int], ...], *, seed: int
) -> tuple[int, ...]:
    """Derange donor identities within public blocks. Payload values can coincide."""
    groups: dict[Hashable, list[int]] = defaultdict(list)
    for index, (block, value) in enumerate(records):
        _symbol(value)
        groups[block].append(index)
    shuffled = [0] * len(records)
    rng = Random(seed)
    for indices in groups.values():
        for recipient, donor in zip(indices, _donor_order(len(indices), rng), strict=True):
            shuffled[recipient] = records[indices[donor]][1]
    return tuple(shuffled)


class Communication:
    def __init__(
        self, candidates: tuple[Cell, Cell], *, target: int,
        channel: Channel, replacement: int | None = None
    ):
        _validate_board(frozenset(), candidates)
        if len(candidates) != 2 or type(target) is not int or target not in (0, 1):
            raise ValueError("require two candidates and a binary private target")
        if not isinstance(channel, Channel):
            raise ValueError("unknown channel condition")
        if channel in (Channel.RANDOM, Channel.SHUFFLED):
            _symbol(replacement)
        elif replacement is not None:
            raise ValueError("this channel does not accept a replacement symbol")
        self._candidates = candidates
        self._target = target
        self._channel = channel
        self._replacement = replacement
        self._wire: WireFrame | None = None
        self._committed = False

    def observe_sender(self) -> int:
        return self._target

    def observe_receiver(self) -> ReceiverView:
        return ReceiverView(
            self._candidates, self._wire is not None, self._wire.delivered if self._wire else None
        )

    @property
    def wire(self) -> WireFrame | None:
        """Evaluator telemetry. Agent observations use observe_sender or observe_receiver."""
        return self._wire

    def send(self, symbol: int | None) -> None:
        if self._wire is not None:
            raise RuntimeError("only one message slot is available")
        if self._channel in (Channel.NO_MESSAGE, Channel.FIXED):
            if symbol is not None:
                raise ValueError("this control accepts no learned sender output")
            sent = self._target if self._channel is Channel.FIXED else None
        else:
            sent = _symbol(symbol)
        delivered = sent
        if self._channel is Channel.ERASED:
            delivered = None
        elif self._channel in (Channel.RANDOM, Channel.SHUFFLED):
            delivered = self._replacement
        self._wire = WireFrame(sent, delivered, 2 if sent is not None else 0)

    def commit(self, choice: int) -> int:
        if self._wire is None or self._committed:
            raise RuntimeError("commit once after the message slot")
        if type(choice) is not int or choice not in (0, 1):
            raise ValueError("choice must identify one of the two candidates")
        self._committed = True
        return int(choice == self._target)


@dataclass(frozen=True)
class ObservedTransition:
    actions: tuple[Walk, Walk]
    positions: tuple[Cell, Cell]


@dataclass(frozen=True)
class ModelingView:
    walls: frozenset[Cell]
    positions: tuple[Cell, Cell]
    history: tuple[ObservedTransition, ...]


@dataclass(frozen=True)
class PredictionScore:
    phase: Literal["before", "after"]
    positions: tuple[Cell, Cell]
    self_correct: tuple[bool, bool]
    partner_correct: tuple[bool, bool]


class Modeling:
    """Score sealed predictions against outcomes before and after an intervention."""

    def __init__(
        self, *, walls: frozenset[Cell], starts: tuple[Cell, Cell],
        change_after: int, affected_role: int, disabled: Walk | None
    ):
        _validate_board(walls, starts)
        if len(starts) != 2 or not 0 < change_after < HORIZON or affected_role not in (0, 1):
            raise ValueError("invalid starting roles or intervention schedule")
        if disabled is not None:
            disabled = Walk(disabled)
            if disabled is Walk.WAIT:
                raise ValueError("the intervention must disable a movement direction")
        self._walls = walls
        self._positions = starts
        self._change_after = change_after
        self._affected = affected_role
        self._disabled = disabled
        self._history: list[ObservedTransition] = []

    def observe(self) -> ModelingView:
        return ModelingView(self._walls, self._positions, tuple(self._history[-4:]))

    def step(
        self, actions: tuple[Walk, Walk], predictions: tuple[tuple[Cell, Cell], tuple[Cell, Cell]]
    ) -> PredictionScore:
        if len(self._history) == HORIZON:
            raise RuntimeError("episode already finished")
        if len(actions) != 2 or len(predictions) != 2 or any(
            len(item) != 2 or any(cell not in CELLS for cell in item) for item in predictions
        ):
            raise ValueError("each role must commit an action and predictions for self and partner")
        action_a, action_b = map(Walk, actions)
        effective = [action_a, action_b]
        after = len(self._history) >= self._change_after
        if after and effective[self._affected] == self._disabled:
            effective[self._affected] = Walk.WAIT
        movement = resolve_moves(self._walls, self._positions, tuple(effective))
        pos_a, pos_b = movement.positions
        self._positions = (pos_a, pos_b)
        self._history.append(ObservedTransition((action_a, action_b), self._positions))
        return PredictionScore(
            "after" if after else "before", self._positions,
            (predictions[0][0] == pos_a, predictions[1][0] == pos_b),
            (predictions[0][1] == pos_b, predictions[1][1] == pos_a),
        )
