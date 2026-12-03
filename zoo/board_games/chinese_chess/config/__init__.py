"""Training configurations for Chinese chess."""

from copy import deepcopy
from importlib import import_module

from zoo.board_games.training import sync_env_counts

ALGORITHMS = ('alphazero', 'muzero', 'unizero')


def load_config(algorithm: str):
    if algorithm not in ALGORITHMS:
        raise ValueError(f'unsupported Xiangqi algorithm: {algorithm!r}')
    module = import_module(f'.chinese_chess_{algorithm}_bot_mode_config', __name__)
    return deepcopy(module.main_config), deepcopy(module.create_config)
