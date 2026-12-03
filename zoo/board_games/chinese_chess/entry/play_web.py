"""Play Xiangqi in the browser against a bot or a checkpoint."""

from zoo.board_games.entry.play_web import GameSpec, main
from ..envs.chinese_chess_env import ChineseChessEnv


if __name__ == '__main__':
    main(GameSpec('chinese_chess', '中国象棋', ('red', 'black'), ChineseChessEnv, 8765))
