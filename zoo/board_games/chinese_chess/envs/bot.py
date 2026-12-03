"""Seedable Xiangqi opponents with bounded search."""

from dataclasses import dataclass
from typing import List

import numpy as np

from .xiangqi import BLACK, CANNON, COLS, HORSE, PAWN, RED, ROWS, Move, XiangqiState


@dataclass(frozen=True)
class Difficulty:
    depth: int
    node_limit: int
    random_move_probability: float = 0.0


BOT_DIFFICULTIES = {
    'random': Difficulty(depth=0, node_limit=0),
    'easy': Difficulty(depth=1, node_limit=128, random_move_probability=0.65),
    'medium': Difficulty(depth=2, node_limit=600),
    'hard': Difficulty(depth=3, node_limit=2400),
}

_MATERIAL = (0, 10000, 200, 200, 420, 900, 450, 100)
_MATE = 100_000
_INFINITY = _MATE + 1
_SQUARES = np.arange(ROWS * COLS)


def _piece_square_scores() -> np.ndarray:
    scores = np.zeros((2 * PAWN + 1, ROWS * COLS), dtype=np.int16)
    for side in (RED, BLACK):
        for square in range(ROWS * COLS):
            row, col = divmod(square, COLS)
            progress = row if side == RED else ROWS - 1 - row
            center = COLS // 2 - abs(col - COLS // 2)
            for piece in range(1, PAWN + 1):
                bonus = 0
                if piece == PAWN:
                    bonus = 7 * progress + (20 + 5 * center if progress >= 5 else 0)
                elif piece in (HORSE, CANNON):
                    bonus = 4 * center + 2 * min(progress, ROWS - 1 - progress)
                scores[PAWN + side * piece, square] = side * (_MATERIAL[piece] + bonus)
    return scores


_PIECE_SQUARE_SCORES = _piece_square_scores()


def _position_score(state: XiangqiState) -> int:
    pieces = state.board.reshape(-1)
    return int(_PIECE_SQUARE_SCORES[pieces + PAWN, _SQUARES].sum()) * state.turn


def _ordered_moves(state: XiangqiState, moves: List[Move]) -> List[Move]:
    board = state.board.reshape(-1)

    def capture_priority(move: Move) -> int:
        source, destination = move
        captured = abs(int(board[destination]))
        return 10 * _MATERIAL[captured] - _MATERIAL[abs(int(board[source]))] if captured else 0

    return sorted(moves, key=capture_priority, reverse=True)


class _NodeLimitReached(Exception):
    """The next iteration could not finish within the configured search budget."""


class _Search:
    def __init__(self, node_limit: int, max_ply: int, root_ply: int) -> None:
        self.nodes_left = node_limit
        self.max_ply = max_ply
        self.root_ply = root_ply

    def negamax(self, state: XiangqiState, depth: int, alpha: int, beta: int) -> int:
        if self.nodes_left == 0:
            raise _NodeLimitReached
        self.nodes_left -= 1
        result = state.result(self.max_ply)
        if result.done:
            return (result.winner * state.turn) * (_MATE - (state.ply - self.root_ply))
        if depth == 0:
            return _position_score(state)
        score = -_INFINITY
        for move in _ordered_moves(state, state.legal_moves()):
            child = state.copy()
            child.push(move)
            score = max(score, -self.negamax(child, depth - 1, -beta, -alpha))
            alpha = max(alpha, score)
            if alpha >= beta:
                break
        return score

    def root(self, state: XiangqiState, moves: List[Move], depth: int) -> Move:
        best_score = -_INFINITY
        best_move = moves[0]
        for move in moves:
            child = state.copy()
            child.push(move)
            score = -self.negamax(child, depth - 1, -_INFINITY, -best_score)
            if score > best_score:
                best_score, best_move = score, move
        return best_move


class XiangqiBot:
    """Play one physical move using the supplied per-game random generator."""

    def __init__(self, difficulty: str = 'random') -> None:
        try:
            self.settings = BOT_DIFFICULTIES[difficulty]
        except KeyError as error:
            choices = ', '.join(BOT_DIFFICULTIES)
            raise ValueError(f'unknown Xiangqi bot difficulty {difficulty!r}. Choose {choices}.') from error

    def choose_move(self, state: XiangqiState, rng: np.random.Generator, max_ply: int = 500) -> Move:
        if state.result(max_ply).done:
            raise ValueError('cannot choose a move after the game ends')
        moves = state.legal_moves()
        if self.settings.depth == 0 or rng.random() < self.settings.random_move_probability:
            return moves[int(rng.integers(len(moves)))]

        # Shuffle equal-priority moves so different seeds can explore different openings.
        moves = _ordered_moves(state, [moves[index] for index in rng.permutation(len(moves))])
        best = moves[0]
        search = _Search(self.settings.node_limit, max_ply, state.ply)
        for depth in range(1, self.settings.depth + 1):
            try:
                best = search.root(state, moves, depth)
            except _NodeLimitReached:
                break
            moves.remove(best)
            moves.insert(0, best)
        return best
