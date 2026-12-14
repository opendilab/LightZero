"""Measure a Chinese chess checkpoint's win rate against the seeded random bot."""

import argparse
from pathlib import Path

import numpy as np

from zoo.board_games.chinese_chess.config import load_config
from zoo.board_games.chinese_chess.envs.chinese_chess_env import ChineseChessEnv
from zoo.board_games.entry.checkpoint_player import CheckpointPlayer
from zoo.board_games.entry.evaluate_bot import evaluate_seed


def _evaluate_alphazero(args):
    from lzero.entry import eval_alphazero

    config, create_config = load_config('alphazero')
    config.env.bot_difficulty = 'random'
    for name in ('num_res_blocks', 'num_channels'):
        if getattr(args, name) is not None:
            config.policy.model[name] = getattr(args, name)
    if args.simulations is not None:
        config.policy.mcts.num_simulations = args.simulations // 4
    for seed in args.seeds:
        _, returns = eval_alphazero(
            [config, create_config], seed=seed, num_episodes_each_seed=args.episodes,
            print_seed_details=True, model_path=args.checkpoint,
        )
        yield from np.asarray(returns).reshape(-1).tolist()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('algo', choices=('alphazero', 'muzero'))
    parser.add_argument('checkpoint', help='path to a .pth.tar checkpoint')
    parser.add_argument('--episodes', type=int, default=100, help='episodes per seed')
    parser.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2])
    parser.add_argument('--simulations', type=int, default=None, help='MCTS simulations per agent move')
    parser.add_argument('--num-res-blocks', type=int, default=None, help='override checkpoint model depth')
    parser.add_argument('--num-channels', type=int, default=None, help='override checkpoint model width')
    args = parser.parse_args()

    if args.simulations is not None:
        if args.simulations <= 0:
            parser.error('--simulations must be positive')
        if args.algo == 'alphazero' and args.simulations % 4:
            parser.error('--simulations must be a positive multiple of 4 for AlphaZero evaluation')
    if args.episodes < 1:
        parser.error('--episodes must be positive')
    if args.algo == 'alphazero':
        all_returns = list(_evaluate_alphazero(args))
    else:
        parallel = min(4, args.episodes)
        player = CheckpointPlayer(
            args.algo, Path(args.checkpoint), simulations=args.simulations, slots=parallel,
            num_res_blocks=args.num_res_blocks, num_channels=args.num_channels,
        )
        all_returns = []
        for seed in args.seeds:
            all_returns.extend(evaluate_seed(
                player, seed, args.episodes, parallel, 'random', side='red', env_factory=ChineseChessEnv,
            ))

    returns = np.asarray(all_returns, dtype=np.float32)
    print(
        f'episodes={len(returns)} win_rate={np.mean(returns == 1):.3f} '
        f'draw_rate={np.mean(returns == 0):.3f} loss_rate={np.mean(returns == -1):.3f}'
    )


if __name__ == '__main__':
    main()
