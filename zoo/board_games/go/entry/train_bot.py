"""Train MuZero or UniZero against a built-in Go bot."""

from zoo.board_games.entry.train_bot import main
from . import board_size_options


if __name__ == '__main__':
    size, parents = board_size_options()
    main(f'go{size}', parents=parents)
