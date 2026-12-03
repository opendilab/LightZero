"""Collect games from a stronger Xiangqi bot and warm-start MuZero from them."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
from pathlib import Path

import numpy as np

from ..config import load_config
from ..envs.action_encoding import ACTION_SPACE_SIZE, mirror_action, move_to_action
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


def _to_segment(env, game: dict, config):
    from lzero.mcts.buffer.game_segment import GameSegment

    segment = GameSegment(env.action_space, config.game_segment_length, config)
    moves = iter(game['actions'])
    observation = env.reset()
    if game['teacher_color'] == BLACK:
        observation = env.step(next(moves)).obs
    segment.reset([observation['observation']])
    for step, action in enumerate(moves):
        legal = np.flatnonzero(observation['action_mask'])
        segment.store_search_stats((legal == action).astype(np.int8).tolist(), game['outcome'])
        transition = env.step(action)
        if not transition.done:
            transition = env.step(next(moves))
        reward = game['outcome'] if transition.done else 0
        segment.append(
            action, transition.obs['observation'], reward, observation['action_mask'], -1, step,
        )
        observation = transition.obs
    segment.valid_transition_count = len(segment.action_segment)
    segment.game_segment_to_array()
    return segment


def pretrain(args) -> None:
    import torch
    from ding.config import compile_config
    from ding.policy import create_policy
    from ding.utils import set_pkg_seed

    from lzero.mcts import MuZeroGameBuffer
    from ..envs.chinese_chess_env import ChineseChessEnv

    config, create_config = load_config('muzero')
    config.policy.device = args.device
    config.policy.cuda = torch.device(args.device).type == 'cuda'
    config.policy.model.num_channels = args.num_channels
    config.policy.model.num_res_blocks = args.num_res_blocks
    config.policy.batch_size = args.batch_size
    # Each complete game has at most 250 agent turns. An episode-length TD
    # horizon makes the target depend on the recorded terminal outcome.
    config.policy.game_segment_length = 250
    config.policy.td_steps = config.policy.game_segment_length
    config.policy.use_priority = False
    config = compile_config(config, seed=args.seed, auto=True, create_cfg=create_config, save_cfg=False)
    set_pkg_seed(args.seed, use_cuda=config.policy.cuda)
    policy = create_policy(config.policy, enable_field=['learn'])
    replay = MuZeroGameBuffer(config.policy)
    env = ChineseChessEnv()
    with args.games.open(encoding='utf-8') as stream:
        for line in stream:
            game = json.loads(line)
            segment = _to_segment(env, game, config.policy)
            replay.push_game_segments([[segment], [dict(done=True, priorities=None)]])
    size = replay.get_num_of_transitions()
    if size < args.batch_size:
        raise ValueError(f'{size} demonstration transitions available for batch size {args.batch_size}')
    print(f'Loaded {size} demonstration transitions.', flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for update in range(1, args.updates + 1):
        metrics = policy.learn_mode.forward(replay.sample(args.batch_size, policy))
        if update == 1 or update % 100 == 0:
            print(f'Update {update}: policy_loss={metrics["policy_loss"]:.4f}', flush=True)
        if update % args.save_every == 0 or update == args.updates:
            state = policy.learn_mode.state_dict()
            temporary = args.output.with_suffix('.writing')
            torch.save(state, temporary)
            temporary.replace(args.output)
    metadata = dict(algorithm='muzero', model=config.policy.model)
    (args.output.parent / 'xiangqi_model.json').write_text(json.dumps(metadata, indent=2) + '\n', encoding='utf-8')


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
