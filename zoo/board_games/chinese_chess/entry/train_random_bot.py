"""Compatibility entry for Xiangqi training against the random opponent."""

from zoo.board_games.entry.train_bot import main as train


def main() -> None:
    train('chinese_chess', default_difficulty='random')


if __name__ == '__main__':
    main()
