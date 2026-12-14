import numpy as np
import pytest

from zoo.board_games.chinese_chess.envs.bot import BOT_DIFFICULTIES, XiangqiBot
from zoo.board_games.chinese_chess.envs.chinese_chess_env import ChineseChessEnv
from zoo.board_games.chinese_chess.envs.xiangqi import KING, PAWN, RED, ROOK, XiangqiState


@pytest.mark.parametrize('difficulty', BOT_DIFFICULTIES)
def test_seeded_bots_return_legal_moves_without_changing_the_position(difficulty):
    board = XiangqiState()
    before = board.board.copy()
    bot = XiangqiBot(difficulty)
    first = bot.choose_move(board, np.random.default_rng(17))
    assert first in board.legal_moves()
    assert first == bot.choose_move(board, np.random.default_rng(17))
    assert board.turn == RED
    assert board.ply == 0
    np.testing.assert_array_equal(board.board, before)


@pytest.mark.parametrize('difficulty', ('easy', 'medium', 'hard'))
def test_search_prefers_a_terminal_win(difficulty):
    board = np.zeros((10, 9), dtype=np.int8)
    board[0, 4], board[9, 4] = KING, -KING
    board[4, 4], board[9, 0] = PAWN, ROOK
    state = XiangqiState(board)
    move = XiangqiBot(difficulty).choose_move(state, np.random.default_rng(4))
    state.push(move)
    assert state.result().winner == RED


def test_decision_clock_and_seeded_bot_config():
    settings = dict(battle_mode='play_with_bot_mode', bot_difficulty='easy', timestep_unit='decision')
    a, b = ChineseChessEnv(settings), ChineseChessEnv(settings)
    a.seed(6)
    b.seed(6)
    for step in range(1, 5):
        action = a.legal_actions[0]
        first, second = a.step(action), b.step(action)
        assert a._state.ply == 2 * step
        assert int(first.obs['timestep']) == step
        np.testing.assert_array_equal(first.obs['board'], second.obs['board'])
