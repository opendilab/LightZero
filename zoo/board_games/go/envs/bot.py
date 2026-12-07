"""Seeded Go opponents using liberty and capture information from Minigo."""

from functools import lru_cache

import numpy as np

from .rules import go


@lru_cache(maxsize=8)
def _opening_scores(size):
    rows, cols = np.indices((size, size))
    edge = np.minimum.reduce((rows, cols, size - 1 - rows, size - 1 - cols))
    return -0.1 * np.abs(edge - 2)


def _scores(position, size):
    scores = _opening_scores(size).copy()
    for group in position.lib_tracker.groups.values():
        if len(group.liberties) == 1:
            liberty = next(iter(group.liberties))
            weight = 2 if group.color == position.to_play else 5
            scores[liberty] += weight * len(group.stones)

    # Saving a group or taking stones takes priority over filling a true eye.
    board = position.board
    adjacent = np.pad(board * position.to_play, 1, constant_values=1)
    eyes = (
        (adjacent[:-2, 1:-1] == 1) & (adjacent[2:, 1:-1] == 1)
        & (adjacent[1:-1, :-2] == 1) & (adjacent[1:-1, 2:] == 1)
        & (board == go.EMPTY)
    )
    for row, col in zip(*np.nonzero(eyes)):
        if go.is_eyeish(board, (row, col)) == position.to_play:
            scores[row, col] -= 20
    return scores.ravel()


def _counter_capture(position):
    return max(
        (len(group.stones) for group in position.lib_tracker.groups.values()
         if group.color != position.to_play and len(group.liberties) == 1),
        default=0,
    )


class GoBot:
    def __init__(self, difficulty):
        if difficulty not in ('random', 'easy', 'medium', 'hard'):
            raise ValueError(f'unsupported Go difficulty: {difficulty!r}')
        self.difficulty = difficulty

    def choose_move(self, position, legal_actions, rng, size):
        pass_action = size * size
        if self.difficulty == 'random':
            return int(rng.choice(legal_actions))
        placements = np.asarray([action for action in legal_actions if action != pass_action])
        if not len(placements):
            return pass_action
        if self.difficulty == 'easy' and rng.random() < 0.65:
            return int(rng.choice(placements))

        scores = _scores(position, size)
        if position.recent and position.recent[-1].move is None and position.score() * position.to_play > 0:
            return pass_action
        if np.max(scores[placements]) < -10:
            return pass_action

        # Stable sorting after shuffling gives seeded variety at equal scores.
        placements = rng.permutation(placements)
        ranked = placements[np.argsort(-scores[placements], kind='stable')]
        if self.difficulty == 'hard':
            candidates = ranked[:8]
            return int(max(
                candidates,
                key=lambda action: scores[action] - 4 * _counter_capture(
                    position.play_move(divmod(int(action), size))
                ),
            ))
        return int(ranked[0])
