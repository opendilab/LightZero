"""Play 9×9 or 19×19 Go in the browser."""

from functools import partial

from zoo.board_games.entry.play_web import GameSpec, main
from . import board_size_options, make_env


if __name__ == '__main__':
    size, parents = board_size_options()
    spec = GameSpec(
        f'go{size}', f'围棋 {size}×{size}', ('black', 'white'),
        partial(make_env, board_size=size), 8767 if size == 9 else 8768,
    )
    main(spec, parents=parents)
