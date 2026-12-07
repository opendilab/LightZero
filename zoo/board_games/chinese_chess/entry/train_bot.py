"""Train a LightZero agent against a built-in Xiangqi bot."""

from zoo.board_games.entry.train_bot import main as train


def main(default_difficulty=None):
    train('chinese_chess', default_difficulty)


if __name__ == '__main__':
    main()
