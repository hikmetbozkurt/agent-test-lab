"""Seeded tabular navigation using local clearance and direction to the goal."""

from collections import defaultdict

from .solo import Action, OFFSETS


class NavigationLearner:
    def __init__(self):
        self.values = defaultdict(lambda: [0.0] * len(Action))

    @staticmethod
    def observation(episode):
        row, column = episode.position
        goal_row, goal_column = episode.grid.goal
        sign = lambda delta: (delta > 0) - (delta < 0)
        clearance = tuple(episode.grid.move((row, column), action) != (row, column) for action in Action)
        return (sign(goal_row - row), sign(goal_column - column), *clearance)

    def choose(self, episode, rng, exploration=0.0):
        if rng.random() < exploration:
            return rng.choice(tuple(Action))
        values = self.values.get(self.observation(episode), (0.0,) * len(OFFSETS))
        return rng.choice([action for action in Action if values[action] == max(values)])

    def update(self, observation, episode, action, reward):
        values = self.values[observation]
        future = 0.0 if episode.outcome else max(self.values[self.observation(episode)])
        values[action] += 0.5 * (reward + 0.9 * future - values[action])
