"""Compatibility entry for Xiangqi training against the random opponent."""

from zoo.board_games.chinese_chess.entry.train_bot import main


if __name__ == '__main__':
    main(default_difficulty='random')
