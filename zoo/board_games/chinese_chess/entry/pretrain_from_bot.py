"""Collect games from a stronger Xiangqi bot and warm-start MuZero from them."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
from pathlib import Path

import numpy as np

from zoo.board_games.entry.warm_start import warm_start_muzero

from ..envs.action_encoding import mirror_action, move_to_action
from ..envs.bot import BOT_DIFFICULTIES, XiangqiBot
from ..envs.xiangqi import BLACK, RED, XiangqiState


def _play_game(index: int, seed: int, teacher: str, opponent: str) -> dict:
    rng = np.random.default_rng(np.random.SeedSequence([seed, index]))
    state = XiangqiState()
    teacher_color = RED if index % 2 == 0 else BLACK
    players = {teacher_color: XiangqiBot(teacher), -teacher_color: XiangqiBot(opponent)}
    actions = []
    while True:
        result = state.result()
        if result.done:
            break
        move = players[state.turn].choose_move(state, rng)
        action = move_to_action(move)
        actions.append(action if state.turn == RED else mirror_action(action))
        state.push(move)
    return dict(actions=actions, teacher_color=teacher_color, outcome=result.winner * teacher_color)


def generate(args) -> None:
    args.output.parent.mkdir(parents=True, exist_ok=True)
    play = partial(_play_game, seed=args.seed, teacher=args.teacher, opponent=args.opponent)
    counts = {1: 0, 0: 0, -1: 0}
    with ProcessPoolExecutor(max_workers=args.workers) as pool, args.output.open('x', encoding='utf-8') as stream:
        for game in pool.map(play, range(args.games)):
            counts[game['outcome']] += 1
            stream.write(json.dumps(game, separators=(',', ':')) + '\n')
    print(f'Wrote {args.games} games to {args.output}. Teacher win/draw/loss: {counts[1]}/{counts[0]}/{counts[-1]}.')


def pretrain(args) -> None:
    from ..envs.chinese_chess_env import ChineseChessEnv

    warm_start_muzero(args, 'chinese_chess', ChineseChessEnv())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    collect = commands.add_parser('generate')
    collect.add_argument('output', type=Path)
    collect.add_argument('--games', type=int, default=800)
    collect.add_argument('--seed', type=int, default=11_000)
    collect.add_argument('--teacher', choices=BOT_DIFFICULTIES, default='medium')
    collect.add_argument('--opponent', choices=BOT_DIFFICULTIES, default='easy')
    collect.add_argument('--workers', type=int, default=8)
    train = commands.add_parser('train')
    train.add_argument('games', type=Path)
    train.add_argument('output', type=Path)
    train.add_argument('--updates', type=int, default=2_000)
    train.add_argument('--save-every', type=int, default=500)
    train.add_argument('--seed', type=int, default=0)
    train.add_argument('--num-channels', type=int, default=32)
    train.add_argument('--num-res-blocks', type=int, default=2)
    train.add_argument('--batch-size', type=int, default=96)
    train.add_argument('--device', default='cpu')
    args = parser.parse_args()
    if args.command == 'generate':
        if min(args.games, args.workers) < 1 or args.seed < 0:
            parser.error('games and workers must be positive. Seed must be non-negative.')
        generate(args)
    else:
        if min(args.updates, args.save_every, args.num_channels, args.batch_size) < 1:
            parser.error('updates, save-every, num-channels and batch-size must be positive')
        pretrain(args)


if __name__ == '__main__':
    main()
