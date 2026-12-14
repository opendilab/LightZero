"""Evaluate a MuZero or UniZero checkpoint against a seeded board-game bot."""

import argparse
from collections import Counter
from functools import partial
import json
from pathlib import Path
from typing import List

import numpy as np

from zoo.board_games.training import BOT_LEVELS, CHECKPOINT_ALGORITHMS, GAME_SPECS, load_game_config, make_game_env

from .checkpoint_player import CheckpointPlayer


def evaluate_seed(
    player: CheckpointPlayer,
    seed: int,
    episodes: int,
    parallel: int,
    difficulty: str,
    side: str = 'both',
    max_plies: int = 500,
    *,
    env_factory,
    colors=('red', 'black'),
) -> List[int]:
    """Play complete games from the standard opening and return outcomes in seed order."""
    outcomes = []
    for start in range(0, episodes, parallel):
        environments = {}
        sides = {}
        ready = {}
        completed = {}
        for slot, index in enumerate(range(start, min(start + parallel, episodes))):
            env = env_factory(dict(bot_difficulty=difficulty, max_episode_steps=max_plies))
            game_seed = np.random.SeedSequence([seed, index]).generate_state(1)[0]
            env.seed(int(game_seed))
            player.reset(slot)
            observations = env.reset()
            sides[slot] = 2 if side == colors[1] or (side == 'both' and index % 2) else 1
            environments[slot] = env
            if sides[slot] == 2:
                opening = env.step(env.bot_action())
                if opening.done:
                    _, winner = env.get_done_winner()
                    completed[slot] = 0 if winner == -1 else 1 if winner == sides[slot] else -1
                    continue
                observations = opening.obs
            ready[slot] = observations

        while ready:
            next_ready = {}
            for slot, action in player.actions(ready).items():
                env = environments[slot]
                transition = env.step(action)
                if not transition.done:
                    transition = env.step(env.bot_action())
                if transition.done:
                    _, winner = env.get_done_winner()
                    completed[slot] = 0 if winner == -1 else 1 if winner == sides[slot] else -1
                else:
                    next_ready[slot] = transition.obs
            ready = next_ready
        outcomes.extend(completed[slot] for slot in environments)
    return outcomes


def summarize(outcomes: List[int]) -> dict:
    counts = Counter(outcomes)
    return dict(
        episodes=len(outcomes),
        wins=counts[1],
        draws=counts[0],
        losses=counts[-1],
        mean_return=sum(outcomes) / len(outcomes),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('game', choices=GAME_SPECS)
    parser.add_argument('algorithm', choices=CHECKPOINT_ALGORITHMS)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('--bot-difficulty', choices=BOT_LEVELS, default='easy')
    parser.add_argument('--seeds', type=int, nargs='+', default=[21_000, 21_001, 21_002])
    parser.add_argument('--episodes', type=int, default=100, help='complete games per seed')
    parser.add_argument('--parallel', type=int, default=8, help='games in one inference batch')
    parser.add_argument('--side', default='both', help='a color for the selected game, or both')
    parser.add_argument('--max-plies', type=int, help='override the move limit for the selected game')
    parser.add_argument('--simulations', type=int, default=None)
    parser.add_argument('--mcts-leaf-batch-size', type=int, default=1, help='concurrent leaves per UniZero tree')
    parser.add_argument('--device', default='cpu')
    args = parser.parse_args()
    colors = GAME_SPECS[args.game].colors
    if args.side not in (*colors, 'both'):
        parser.error(f'--side must be {colors[0]}, {colors[1]}, or both for {args.game}')
    max_plies = args.max_plies
    if max_plies is None:
        config, _ = load_game_config(args.game, args.algorithm)
        max_plies = config.env.max_episode_steps
    if min(args.episodes, args.parallel, max_plies) < 1 or min(args.seeds) < 0:
        parser.error('episodes, parallel and max-plies must be positive. Seeds must be non-negative.')
    if args.mcts_leaf_batch_size < 1 or (args.algorithm != 'unizero' and args.mcts_leaf_batch_size != 1):
        parser.error('set a positive --mcts-leaf-batch-size for UniZero only')

    player = CheckpointPlayer(
        args.algorithm, args.checkpoint, slots=min(args.episodes, args.parallel),
        simulations=args.simulations, mcts_leaf_batch_size=args.mcts_leaf_batch_size, device=args.device, game=args.game,
    )
    env_factory = partial(make_game_env, args.game)
    outcomes = []
    by_side = {color: [] for color in colors} if args.side == 'both' else {}
    for seed in args.seeds:
        results = evaluate_seed(
            player, seed, args.episodes, args.parallel, args.bot_difficulty, args.side, max_plies,
            env_factory=env_factory, colors=colors,
        )
        outcomes.extend(results)
        report = dict(seed=seed, **summarize(results))
        if by_side:
            report['by_side'] = {}
            for index, color in enumerate(colors):
                side_results = results[index::2]
                if side_results:
                    by_side[color].extend(side_results)
                    report['by_side'][color] = summarize(side_results)
        print(json.dumps(report), flush=True)
    report = dict(total=summarize(outcomes))
    if by_side:
        report['by_side'] = {color: summarize(results) for color, results in by_side.items() if results}
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
