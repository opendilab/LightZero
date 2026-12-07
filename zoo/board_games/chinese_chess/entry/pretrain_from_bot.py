"""Generate Xiangqi bot games or warm-start a checkpoint from them."""

from zoo.board_games.entry.pretrain_from_bot import main


if __name__ == '__main__':
    main(default_game='chinese_chess')
