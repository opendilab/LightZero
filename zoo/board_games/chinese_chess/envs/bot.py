"""Seedable Xiangqi opponents with bounded search."""

from typing import List, Optional

import numpy as np

from zoo.board_games.bot_search import Difficulty, choose_move

from .xiangqi import BLACK, CANNON, COLS, HORSE, PAWN, RED, ROWS, Move, XiangqiState


BOT_DIFFICULTIES = {
    'random': Difficulty(depth=0, node_limit=0),
    'easy': Difficulty(depth=1, node_limit=128, random_move_probability=0.65),
    'medium': Difficulty(depth=2, node_limit=600),
    'hard': Difficulty(depth=3, node_limit=2400),
}

_MATERIAL = (0, 10000, 200, 200, 420, 900, 450, 100)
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


def _ordered_moves(state: XiangqiState, moves: Optional[List[Move]] = None) -> List[Move]:
    board = state.board.reshape(-1)

    def capture_priority(move: Move) -> int:
        source, destination = move
        captured = abs(int(board[destination]))
        return 10 * _MATERIAL[captured] - _MATERIAL[abs(int(board[source]))] if captured else 0

    return sorted(state.legal_moves() if moves is None else moves, key=capture_priority, reverse=True)


def _child(state: XiangqiState, move: Move) -> XiangqiState:
    child = state.copy()
    child.push(move)
    return child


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

        def terminal(position):
            result = position.result(max_ply)
            return result.winner * position.turn if result.done else None

        return choose_move(
            state, state.legal_moves(), rng, self.settings,
            child=_child, ordered=_ordered_moves, evaluate=_position_score, terminal=terminal,
        )
