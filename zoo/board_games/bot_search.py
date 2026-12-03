"""Deterministic node budgets and seeded tie-breaking for board game bots."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Difficulty:
    depth: int
    node_limit: int
    random_move_probability: float = 0.0


MATE_SCORE = 100_000
_INFINITY = MATE_SCORE + 1


class _NodeLimitReached(Exception):
    pass


def choose_move(state, moves, rng, difficulty, *, child, ordered, evaluate, terminal):
    """Choose from legal moves. Terminal scores are -1, 0 or 1 for the side to move."""
    if not moves:
        raise ValueError('cannot choose a move after the game ends')
    if difficulty.depth == 0 or rng.random() < difficulty.random_move_probability:
        return moves[int(rng.integers(len(moves)))]

    nodes_left = difficulty.node_limit

    def negamax(position, depth, alpha, beta, ply):
        nonlocal nodes_left
        if nodes_left == 0:
            raise _NodeLimitReached
        nodes_left -= 1
        result = terminal(position)
        if result is not None:
            return result * (MATE_SCORE - ply)
        if depth == 0:
            return evaluate(position)
        score = -_INFINITY
        for move in ordered(position):
            score = max(score, -negamax(child(position, move), depth - 1, -beta, -alpha, ply + 1))
            alpha = max(alpha, score)
            if alpha >= beta:
                break
        return score

    # Shuffling before stable capture ordering gives seeded opening variety.
    moves = ordered(state, [moves[index] for index in rng.permutation(len(moves))])
    best = moves[0]
    for depth in range(1, difficulty.depth + 1):
        best_score = -_INFINITY
        candidate = best
        try:
            for move in moves:
                score = -negamax(child(state, move), depth - 1, -_INFINITY, -best_score, 1)
                if score > best_score:
                    best_score, candidate = score, move
        except _NodeLimitReached:
            break
        best = candidate
        moves.remove(best)
        moves.insert(0, best)
    return best
