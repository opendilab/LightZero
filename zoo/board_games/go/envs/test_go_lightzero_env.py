from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from zoo.board_games.go.envs.go_lightzero_env import GoLightZeroEnv


@pytest.mark.parametrize('size', (9, 19))
def test_go_pass_and_area_score(size):
    env = GoLightZeroEnv(dict(board_size=size))
    obs = env.reset()
    assert obs['observation'].shape == (17, size, size)
    assert obs['action_mask'].shape == (size ** 2 + 1,)
    assert obs['action_mask'].all()
    assert env.current_player == 1
    assert not env.step(env.pass_action).done
    white_pass = env.step(env.pass_action)
    assert white_pass.done
    assert env.get_done_winner() == (True, 2)
    assert white_pass.reward == 1.0
    assert white_pass.info['eval_episode_return'] == -1.0
    assert not white_pass.obs['action_mask'].any()


@pytest.mark.parametrize('size', (9, 19))
def test_capture_ko_and_clone(size):
    board = np.zeros((size, size), dtype=np.int8)
    board[2, 2] = board[1, 3] = board[2, 4] = board[3, 3] = -1
    board[1, 2] = board[2, 1] = board[3, 2] = 1
    env = GoLightZeroEnv(dict(board_size=size))
    env.reset(init_state=board)
    copy = env.clone()
    capture = 2 * size + 3
    step = copy.step(capture)
    assert step.obs['board'][2, 2] == 0
    assert not step.obs['action_mask'][2 * size + 2]
    assert step.obs['observation'][1, 2, 3] == 1  # Black stone from White's perspective.
    assert step.obs['observation'][2, 2, 2] == 1  # Captured White stone in the previous position.
    np.testing.assert_array_equal(env.board_matrix(), board[::-1])
    with pytest.raises(ValueError, match='illegal Go action'):
        copy.step(2 * size + 2)


@pytest.mark.parametrize('size', (9, 19))
def test_bot_mode_observation_and_seed(size):
    cfg = dict(board_size=size, bot_difficulty='hard', battle_mode='play_with_bot_mode')
    a, b = GoLightZeroEnv(cfg), GoLightZeroEnv(cfg)
    a.seed(8)
    b.seed(8)
    for turn in range(1, 5):
        action = a.legal_actions[0]
        first, second = a.step(action), b.step(action)
        assert first.obs['to_play'] == -1
        assert first.obs['timestep'] == turn
        np.testing.assert_array_equal(first.obs['board'], second.obs['board'])


def test_board_sizes_can_interleave_in_one_process():
    def play(size):
        env = GoLightZeroEnv(dict(board_size=size, bot_difficulty='medium'))
        env.seed(5)
        for _ in range(20):
            action = env.bot_action()
            assert action in env.legal_actions
            step = env.step(action)
            assert step.obs['board'].shape == (size, size)
            assert step.obs['action_mask'].shape == (size ** 2 + 1,)

    with ThreadPoolExecutor(2) as pool:
        list(pool.map(play, (9, 19)))
