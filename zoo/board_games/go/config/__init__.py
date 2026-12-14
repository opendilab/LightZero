"""MuZero and UniZero bot-mode presets for Go."""

from zoo.board_games.training import bot_training_config


def load_config(algorithm, board_size=9):
    if board_size not in (9, 19):
        raise ValueError('Go board_size must be 9 or 19')
    return bot_training_config(
        f'go{board_size}', algorithm, 'go_lightzero', 'zoo.board_games.go.envs.go_lightzero_env',
        (17, board_size, board_size), board_size ** 2 + 1, board_size=board_size,
        max_episode_steps=2 * board_size ** 2,
    )
