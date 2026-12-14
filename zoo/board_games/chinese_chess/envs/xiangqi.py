"""Small, dependency-free Xiangqi rules engine used by the LightZero env.

It implements piece movement, horse/elephant blocking, cannon screens,
palaces, the river, flying generals, self-check filtering, stalemate as a
loss, threefold repetition, and the 60-move no-capture draw rule.
"""

from __future__ import annotations

import copy
import hashlib
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np

ROWS, COLS = 10, 9
RED, BLACK = 1, -1
EMPTY, KING, ADVISOR, ELEPHANT, HORSE, ROOK, CANNON, PAWN = range(8)
Move = Tuple[int, int]

INITIAL_BOARD = np.array(
    [
        [ROOK, HORSE, ELEPHANT, ADVISOR, KING, ADVISOR, ELEPHANT, HORSE, ROOK],
        [0, 0, 0, 0, 0, 0, 0, 0, 0],
        [0, CANNON, 0, 0, 0, 0, 0, CANNON, 0],
        [PAWN, 0, PAWN, 0, PAWN, 0, PAWN, 0, PAWN],
        [0, 0, 0, 0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0, 0, 0, 0],
        [-PAWN, 0, -PAWN, 0, -PAWN, 0, -PAWN, 0, -PAWN],
        [0, -CANNON, 0, 0, 0, 0, 0, -CANNON, 0],
        [0, 0, 0, 0, 0, 0, 0, 0, 0],
        [-ROOK, -HORSE, -ELEPHANT, -ADVISOR, -KING, -ADVISOR, -ELEPHANT, -HORSE, -ROOK],
    ],
    dtype=np.int8
)


def _inside(row: int, col: int) -> bool:
    return 0 <= row < ROWS and 0 <= col < COLS


def _palace(color: int, row: int, col: int) -> bool:
    return 3 <= col <= 5 and ((color == RED and 0 <= row <= 2) or (color == BLACK and 7 <= row <= 9))


_ORTHOGONAL = ((1, 0), (-1, 0), (0, 1), (0, -1))
_DIAGONAL = ((1, 1), (1, -1), (-1, 1), (-1, -1))
_HORSE = ((2, 1), (2, -1), (-2, 1), (-2, -1), (1, 2), (-1, 2), (1, -2), (-1, -2))


def _ray(row: int, col: int, dr: int, dc: int) -> Tuple[int, ...]:
    squares = []
    row, col = row + dr, col + dc
    while _inside(row, col):
        squares.append(row * COLS + col)
        row, col = row + dr, col + dc
    return tuple(squares)


_RAYS = tuple(
    tuple(_ray(row, col, dr, dc) for dr, dc in _ORTHOGONAL)
    for row in range(ROWS)
    for col in range(COLS)
)


def _step_targets(color: int, piece: int, square: int) -> Iterable[Tuple[int, Optional[int]]]:
    """Yield destination and optional blocking square for non-sliding moves."""
    row, col = divmod(square, COLS)
    if piece in (KING, ADVISOR):
        offsets = _ORTHOGONAL if piece == KING else _DIAGONAL
        for dr, dc in offsets:
            if _palace(color, row + dr, col + dc):
                yield (row + dr) * COLS + col + dc, None
    elif piece == ELEPHANT:
        for dr, dc in _DIAGONAL:
            to_row, to_col = row + 2 * dr, col + 2 * dc
            if _inside(to_row, to_col) and (to_row < ROWS // 2) == (color == RED):
                yield to_row * COLS + to_col, (row + dr) * COLS + col + dc
    elif piece == HORSE:
        for dr, dc in _HORSE:
            to_row, to_col = row + dr, col + dc
            if _inside(to_row, to_col):
                leg_row = row + (dr // 2 if abs(dr) == 2 else 0)
                leg_col = col + (dc // 2 if abs(dc) == 2 else 0)
                yield to_row * COLS + to_col, leg_row * COLS + leg_col
    elif piece == PAWN:
        if _inside(row + color, col):
            yield (row + color) * COLS + col, None
        if (row >= ROWS // 2) == (color == RED):
            for dc in (1, -1):
                if _inside(row, col + dc):
                    yield square + dc, None


def _build_step_tables():
    moves = {}
    attackers = {color: [[] for _ in range(ROWS * COLS)] for color in (RED, BLACK)}
    for color in (RED, BLACK):
        for piece in (KING, ADVISOR, ELEPHANT, HORSE, PAWN):
            targets = tuple(tuple(_step_targets(color, piece, square)) for square in range(ROWS * COLS))
            moves[color * piece] = targets
            for origin, steps in enumerate(targets):
                for destination, blocker in steps:
                    attackers[color][destination].append((origin, color * piece, blocker))
    return moves, attackers


_STEP_MOVES, _STEP_ATTACKERS = _build_step_tables()


@dataclass
class PositionResult:
    done: bool
    winner: int  # RED, BLACK, or 0 for draw/no winner.


class XiangqiState:
    """Mutable Xiangqi position with cached legal move generation."""

    def __init__(
        self,
        board: Optional[np.ndarray] = None,
        turn: int = RED,
        halfmove_clock: int = 0,
        ply: int = 0,
        repetition: Optional[Dict[bytes, int]] = None,
        position_hashes: Optional[List[int]] = None,
    ) -> None:
        self.board = np.array(INITIAL_BOARD if board is None else board, dtype=np.int8, copy=True).reshape(ROWS, COLS)
        self.turn = int(turn)
        self.halfmove_clock = int(halfmove_clock)
        self.ply = int(ply)
        self.repetition = {} if repetition is None else dict(repetition)
        key = self.key()
        self.repetition[key] = max(1, self.repetition.get(key, 0))
        current_hash = self.position_hash()
        self.position_hashes = list(position_hashes) if position_hashes else [current_hash]
        if self.position_hashes[-1] != current_hash:
            self.position_hashes.append(current_hash)
        self.position_hashes = self.position_hashes[-121:]
        self._legal_cache: Optional[Tuple[Move, ...]] = None

    def copy(self) -> 'XiangqiState':
        state = copy.copy(self)
        state.board = self.board.copy()
        state.repetition = self.repetition.copy()
        state.position_hashes = self.position_hashes.copy()
        return state

    def key(self) -> bytes:
        return self.board.tobytes() + bytes((1 if self.turn == RED else 0, ))

    def position_hash(self) -> int:
        """Return a stable 64-bit hash used for compact CTree serialization."""
        return int.from_bytes(hashlib.blake2b(self.key(), digest_size=8).digest(), 'little')

    @staticmethod
    def _color(piece: int) -> int:
        return RED if piece > 0 else BLACK

    def _piece_moves(self, square: int) -> Iterable[Move]:
        board = self.board.reshape(-1)
        signed_piece = int(board[square])
        if signed_piece == EMPTY:
            return
        color, piece = self._color(signed_piece), abs(signed_piece)

        if piece in (ROOK, CANNON):
            for ray in _RAYS[square]:
                screened = False
                for destination in ray:
                    target = int(board[destination])
                    if target == EMPTY:
                        if not screened:
                            yield square, destination
                    elif piece == CANNON and not screened:
                        screened = True
                    else:
                        if target * color < 0:
                            yield square, destination
                        break
            return

        for destination, blocker in _STEP_MOVES[signed_piece][square]:
            if (blocker is None or board[blocker] == EMPTY) and int(board[destination]) * color <= 0:
                yield square, destination
        if piece == KING:
            for destination in _RAYS[square][0 if color == RED else 1]:
                target = int(board[destination])
                if target != EMPTY:
                    if target == -color * KING:
                        yield square, destination
                    break

    def pseudo_moves(self, color: int) -> Iterable[Move]:
        for square in np.flatnonzero(self.board * color > 0):
            yield from self._piece_moves(int(square))

    def king_square(self, color: int) -> Optional[int]:
        locations = np.flatnonzero(self.board.reshape(-1) == color * KING)
        return int(locations[0]) if len(locations) else None

    def is_in_check(self, color: int) -> bool:
        king = self.king_square(color)
        return king is None or self._is_attacked(king, -color)

    def _is_attacked(self, square: int, by_color: int) -> bool:
        """Test only pieces that can reach the target, including flying generals."""
        board = self.board.reshape(-1)
        for origin, piece, blocker in _STEP_ATTACKERS[by_color][square]:
            if int(board[origin]) == piece and (blocker is None or board[blocker] == EMPTY):
                return True
        flying_direction = 1 if by_color == RED else 0
        for direction, ray in enumerate(_RAYS[square]):
            screened = False
            for origin in ray:
                piece = int(board[origin]) * by_color
                if piece == EMPTY:
                    continue
                if screened:
                    if piece == CANNON:
                        return True
                    break
                if piece == ROOK or (piece == KING and direction == flying_direction):
                    return True
                screened = True
        return False

    def _iter_legal_moves(self) -> Iterable[Move]:
        color = self.turn
        king = self.king_square(color)
        if king is None:
            return
        board = self.board.reshape(-1)
        for move in self.pseudo_moves(color):
            origin, destination = move
            moving, captured = int(board[origin]), int(board[destination])
            board[origin], board[destination] = EMPTY, moving
            try:
                safe = not self._is_attacked(destination if origin == king else king, -color)
            finally:
                board[origin], board[destination] = moving, captured
            if safe:
                yield move

    def legal_moves(self) -> List[Move]:
        if self._legal_cache is None:
            self._legal_cache = tuple(self._iter_legal_moves())
        return list(self._legal_cache)

    def has_legal_move(self) -> bool:
        if self._legal_cache is not None:
            return bool(self._legal_cache)
        return next(self._iter_legal_moves(), None) is not None

    def push(self, move: Move) -> None:
        if move not in self.legal_moves():
            raise ValueError(f'illegal Xiangqi move: {move}')
        origin, destination = move
        from_row, from_col = divmod(origin, COLS)
        to_row, to_col = divmod(destination, COLS)
        captured = int(self.board[to_row, to_col])
        moving_piece = abs(int(self.board[from_row, from_col]))
        self.board[to_row, to_col] = self.board[from_row, from_col]
        self.board[from_row, from_col] = EMPTY
        self.halfmove_clock = 0 if captured or moving_piece == PAWN else self.halfmove_clock + 1
        self.ply += 1
        self.turn = -self.turn
        self._legal_cache = None
        key = self.key()
        self.repetition[key] = self.repetition.get(key, 0) + 1
        current_hash = self.position_hash()
        if captured or moving_piece == PAWN:
            # A position from before an irreversible move cannot recur.
            self.position_hashes = [current_hash]
        else:
            self.position_hashes.append(current_hash)
            self.position_hashes = self.position_hashes[-121:]

    def result(self, max_ply: int = 500) -> PositionResult:
        red_king, black_king = self.king_square(RED), self.king_square(BLACK)
        if red_king is None:
            return PositionResult(True, BLACK)
        if black_king is None:
            return PositionResult(True, RED)
        repeated = self.repetition.get(self.key(), 0) >= 3 or self.position_hashes.count(self.position_hash()) >= 3
        if repeated or self.halfmove_clock >= 120 or self.ply >= max_ply:
            return PositionResult(True, 0)
        if not self.has_legal_move():
            return PositionResult(True, -self.turn)  # Xiangqi stalemate is a loss.
        return PositionResult(False, 0)
