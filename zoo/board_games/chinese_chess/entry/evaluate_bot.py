"""Evaluate a MuZero or UniZero Xiangqi checkpoint."""

from functools import partial

from zoo.board_games.entry.evaluate_bot import evaluate_seed as _evaluate_seed, main as evaluate, summarize
from ..envs.chinese_chess_env import ChineseChessEnv

__all__ = ['evaluate_seed', 'summarize']

evaluate_seed = partial(_evaluate_seed, env_factory=ChineseChessEnv)


def main():
    evaluate('chinese_chess', ChineseChessEnv)


if __name__ == '__main__':
    main()
