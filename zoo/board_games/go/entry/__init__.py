"""Training and browser entry points for Go."""

import argparse


def board_size_options():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--board-size', type=int, choices=(9, 19), default=9)
    args, _ = parser.parse_known_args()
    return args.board_size, (parser,)


def make_env(config, board_size):
    from ..envs.go_lightzero_env import GoLightZeroEnv

    return GoLightZeroEnv(dict(config, board_size=board_size))
