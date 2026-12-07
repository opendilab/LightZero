"""Play international chess in the browser against a bot or a checkpoint."""

from pathlib import Path

from zoo.board_games.entry.play_web import GameSpec, main
from .evaluate_bot import make_env


if __name__ == '__main__':
    main(GameSpec('chess', '国际象棋', ('white', 'black'), make_env, 8766, Path(__file__).parents[1] / 'envs' / 'img'))
