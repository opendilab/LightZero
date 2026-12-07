"""Generate complete bot games or warm-start MuZero and UniZero from JSONL."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
from pathlib import Path

import numpy as np

from zoo.board_games.training import BOT_LEVELS, CHECKPOINT_ALGORITHMS, GAMES, make_game_env
from .warm_start import warm_start


def _play_game(index, *, game, seed, teacher, opponent):
    players = (make_game_env(game, dict(bot_difficulty=teacher)), make_game_env(game, dict(bot_difficulty=opponent)))
    for env, env_seed in zip(players, np.random.SeedSequence([seed, index]).generate_state(2)):
        env.seed(int(env_seed))
        env.reset()
    teacher_side = index % 2 + 1
    actions = []
    try:
        position = players[0]
        while True:
            actor = 0 if position.current_player == teacher_side else 1
            action = players[actor].bot_action()
            actions.append(action)
            position.step(action)
            done, winner = position.get_done_winner()
            if done:
                outcome = 0 if winner == -1 else 1 if winner == teacher_side else -1
                return dict(actions=actions, teacher_color=3 - 2 * teacher_side, outcome=outcome)
            players[1].step(action)
    finally:
        for env in players:
            env.close()


def _generate(args):
    args.output.parent.mkdir(parents=True, exist_ok=True)
    play = partial(_play_game, game=args.game, seed=args.seed, teacher=args.teacher, opponent=args.opponent)
    outcomes = Counter()
    with ProcessPoolExecutor(max_workers=args.workers) as pool, args.output.open('x', encoding='utf-8') as stream:
        for record in pool.map(play, range(args.games)):
            outcomes[record['outcome']] += 1
            stream.write(json.dumps(record, separators=(',', ':')) + '\n')
    print(f'Teacher W/D/L: {outcomes[1]}/{outcomes[0]}/{outcomes[-1]}')


def main(default_game=None):
    parser = argparse.ArgumentParser(description=__doc__)
    if default_game is None:
        parser.add_argument('--game', choices=GAMES, required=True)
    else:
        parser.set_defaults(game=default_game)
    commands = parser.add_subparsers(dest='command', required=True)
    collect = commands.add_parser('generate')
    collect.add_argument('output', type=Path)
    collect.add_argument('--games', type=int, default=800)
    collect.add_argument('--seed', type=int, default=11_000)
    collect.add_argument('--teacher', choices=BOT_LEVELS, default='medium')
    collect.add_argument('--opponent', choices=BOT_LEVELS, default='easy')
    collect.add_argument('--workers', type=int, default=8)
    train = commands.add_parser('train')
    train.add_argument('games', type=Path)
    train.add_argument('output', type=Path)
    train.add_argument('--algorithm', choices=CHECKPOINT_ALGORITHMS, default='muzero')
    train.add_argument('--checkpoint', type=Path, help='continue a compatible warm-start checkpoint')
    train.add_argument('--updates', type=int, default=2_000)
    train.add_argument('--save-every', type=int, default=500)
    train.add_argument('--seed', type=int, default=0)
    train.add_argument('--num-channels', type=int)
    train.add_argument('--num-res-blocks', type=int)
    train.add_argument('--batch-size', type=int, default=96)
    train.add_argument('--device', default='cpu')
    args = parser.parse_args()
    if args.seed < 0:
        parser.error('seed must be non-negative')
    if args.command == 'generate':
        if min(args.games, args.workers) < 1:
            parser.error('games and workers must be positive')
        _generate(args)
    else:
        positive = (args.updates, args.save_every, args.num_channels, args.num_res_blocks, args.batch_size)
        if any(value is not None and value < 1 for value in positive):
            parser.error('updates, save-every, model dimensions and batch-size must be positive')
        warm_start(args, args.game, make_game_env(args.game), algorithm=args.algorithm, checkpoint=args.checkpoint)


if __name__ == '__main__':
    main()
