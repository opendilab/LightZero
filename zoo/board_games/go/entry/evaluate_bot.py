"""Evaluate a Go checkpoint on its configured board size."""

from functools import partial

from zoo.board_games.entry.evaluate_bot import main
from . import board_size_options, make_env


if __name__ == '__main__':
    size, parents = board_size_options()
    main(f'go{size}', partial(make_env, board_size=size), ('black', 'white'), max_plies=2 * size ** 2, parents=parents)
