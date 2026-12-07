"""MuZero and UniZero bot-mode presets for international chess."""

from zoo.board_games.training import bot_training_config


def load_config(algorithm):
    return bot_training_config(
        'chess', algorithm, 'chess_lightzero', 'zoo.board_games.chess.envs.chess_lightzero_env',
        (20, 8, 8), 8 * 8 * 73, observation_layout='chw',
    )
