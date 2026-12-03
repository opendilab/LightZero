"""Evaluate a MuZero or UniZero chess checkpoint."""

from zoo.board_games.entry.evaluate_bot import main
from ..envs.chess_lightzero_env import ChessLightZeroEnv


def make_env(config):
    return ChessLightZeroEnv(dict(config, observation_layout='chw'))


if __name__ == '__main__':
    main('chess', make_env, ('white', 'black'), max_plies=512)
