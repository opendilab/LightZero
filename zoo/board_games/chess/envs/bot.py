"""Seedable chess opponents using python-chess move generation."""

import chess

from zoo.board_games.bot_search import Difficulty, choose_move

BOT_DIFFICULTIES = {
    'random': Difficulty(depth=0, node_limit=0),
    'easy': Difficulty(depth=1, node_limit=128, random_move_probability=0.65),
    'medium': Difficulty(depth=2, node_limit=600),
    'hard': Difficulty(depth=3, node_limit=2400),
}

_VALUES = (0, 100, 320, 330, 500, 900, 0)
_CENTER = chess.BB_D4 | chess.BB_E4 | chess.BB_D5 | chess.BB_E5


def _score(board: chess.Board) -> int:
    value = 0
    for color in (chess.WHITE, chess.BLACK):
        material = sum(
            _VALUES[piece] * chess.popcount(board.pieces_mask(piece, color)) for piece in chess.PIECE_TYPES
        )
        pawns = board.pieces(chess.PAWN, color)
        advancement = sum(chess.square_rank(square) if color else 7 - chess.square_rank(square) for square in pawns)
        value += (1 if color == board.turn else -1) * (
            material + 4 * advancement + 12 * chess.popcount(board.occupied_co[color] & _CENTER)
        )
    return value


def _ordered(board: chess.Board, moves=None):
    def priority(move):
        victim = chess.PAWN if board.is_en_passant(move) else board.piece_type_at(move.to_square)
        attacker = board.piece_type_at(move.from_square)
        capture = 10 * _VALUES[victim] - _VALUES[attacker] if victim else 0
        return capture + 10 * _VALUES[move.promotion or 0]

    return sorted(board.legal_moves if moves is None else moves, key=priority, reverse=True)


def _child(board: chess.Board, move: chess.Move) -> chess.Board:
    child = board.copy()
    child.push(move)
    return child


def _terminal(board: chess.Board):
    outcome = board.outcome()
    if outcome is None:
        return None
    if outcome.winner is None:
        return 0
    return 1 if outcome.winner == board.turn else -1


class ChessBot:
    def __init__(self, difficulty='easy'):
        try:
            self.difficulty = BOT_DIFFICULTIES[difficulty]
        except KeyError as error:
            choices = ', '.join(BOT_DIFFICULTIES)
            raise ValueError(f'unknown chess bot difficulty {difficulty!r}. Choose {choices}.') from error

    def choose_move(self, board, rng):
        if board.is_game_over():
            raise ValueError('cannot choose a move after the game ends')
        return choose_move(
            board, list(board.legal_moves), rng, self.difficulty,
            child=_child, ordered=_ordered, evaluate=_score, terminal=_terminal,
        )
