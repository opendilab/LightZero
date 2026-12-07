"""Evaluate a MuZero or UniZero checkpoint against a seeded board-game bot."""

import argparse
from collections import Counter
import json
from pathlib import Path
from typing import List

import numpy as np

from .checkpoint_player import CHECKPOINT_ALGORITHMS, CheckpointPlayer
from zoo.board_games.training import BOT_LEVELS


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


def main(game, env_factory, colors=('red', 'black'), max_plies=500, *, parents=()) -> None:
    parser = argparse.ArgumentParser(description=__doc__, parents=list(parents))
    parser.add_argument('algorithm', choices=CHECKPOINT_ALGORITHMS)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('--bot-difficulty', choices=BOT_LEVELS, default='easy')
    parser.add_argument('--seeds', type=int, nargs='+', default=[21_000, 21_001, 21_002])
    parser.add_argument('--episodes', type=int, default=100, help='complete games per seed')
    parser.add_argument('--parallel', type=int, default=8, help='games in one inference batch')
    parser.add_argument('--side', choices=(*colors, 'both'), default='both')
    parser.add_argument('--max-plies', type=int, default=max_plies)
    parser.add_argument('--simulations', type=int, default=None)
    parser.add_argument('--mcts-leaf-batch-size', type=int, default=1, help='concurrent leaves per UniZero tree')
    parser.add_argument('--device', default='cpu')
    args = parser.parse_args()
    if min(args.episodes, args.parallel, args.max_plies) < 1 or min(args.seeds) < 0:
        parser.error('episodes, parallel and max-plies must be positive. Seeds must be non-negative.')
    if args.mcts_leaf_batch_size < 1 or (args.algorithm != 'unizero' and args.mcts_leaf_batch_size != 1):
        parser.error('set a positive --mcts-leaf-batch-size for UniZero only')

    player = CheckpointPlayer(
        args.algorithm, args.checkpoint, slots=min(args.episodes, args.parallel),
        simulations=args.simulations, mcts_leaf_batch_size=args.mcts_leaf_batch_size, device=args.device, game=game,
    )
    outcomes = []
    by_side = {color: [] for color in colors} if args.side == 'both' else {}
    for seed in args.seeds:
        results = evaluate_seed(
            player, seed, args.episodes, args.parallel, args.bot_difficulty, args.side, args.max_plies,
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
