"""Warm-start a board-game policy from teacher-labelled games."""

import json
from pathlib import Path

import numpy as np

from zoo.board_games.training import load_game_config, read_model_metadata, write_model_metadata


def _recorded_move(env, observation, action):
    mask = observation['action_mask']
    if type(action) is not int or not 0 <= action < len(mask) or not mask[action]:
        raise ValueError(f'illegal recorded action: {action!r}')
    return env.step(action)


def _to_segment(env, game: dict, config):
    from lzero.mcts.buffer.game_segment import GameSegment

    if game['teacher_color'] not in (1, -1) or game['outcome'] not in (-1, 0, 1):
        raise ValueError('expected teacher_color ±1 and outcome −1, 0 or 1')
    first_move = int(game['teacher_color'] == -1)
    decisions = (len(game['actions']) - first_move + 1) // 2
    teacher_actions = game.get('teacher_actions')
    if decisions < 1 or (teacher_actions is not None and len(teacher_actions) != decisions):
        raise ValueError('expected at least one decision and one teacher action per decision when labelled')

    segment = GameSegment(env.action_space, config.game_segment_length, config)
    moves = iter(game['actions'])
    observation = env.reset()
    if first_move:
        observation = _recorded_move(env, observation, next(moves)).obs
    segment.reset([observation['observation']])
    for step, action in enumerate(moves):
        if env.get_done_winner()[0]:
            raise ValueError('recorded moves continue after the game ended')
        mask = observation['action_mask']
        target_action = action if teacher_actions is None else teacher_actions[step]
        if type(target_action) is not int or not 0 <= target_action < len(mask) or not mask[target_action]:
            raise ValueError(f'illegal teacher action at decision {step}: {target_action}')
        legal = np.flatnonzero(mask)
        segment.store_search_stats((legal == target_action).astype(np.int8).tolist(), game['outcome'])
        transition = _recorded_move(env, observation, action)
        if not transition.done:
            reply = next(moves, None)
            if reply is None:
                raise ValueError('recorded game ended before the opponent could reply')
            transition = _recorded_move(env, transition.obs, reply)
        reward = game['outcome'] if transition.done else 0
        segment.append(
            action, transition.obs['observation'], reward, mask, -1, step,
        )
        observation = transition.obs
    done, winner = env.get_done_winner()
    teacher_side = 1 + first_move
    outcome = 0 if winner == -1 else 1 if winner == teacher_side else -1
    if not done or outcome != game['outcome']:
        raise ValueError('recorded game must finish with the reported outcome')
    segment.valid_transition_count = len(segment.action_segment)
    segment.game_segment_to_array()
    return segment


def warm_start(args, game: str, env, *, algorithm='muzero', checkpoint=None) -> None:
    """Train from JSONL games with encoded actions and outcomes relative to the teacher.

    The environment must take one physical move per step. Each record uses
    ``teacher_color=1`` for the first player or ``-1`` for the second player.
    When present, ``teacher_actions`` provides one policy target per decision.
    """
    import torch
    from ding.config import compile_config
    from ding.policy import create_policy
    from ding.utils import set_pkg_seed

    from lzero.mcts import MuZeroGameBuffer
    from lzero.mcts.buffer.game_buffer_unizero import UniZeroGameBuffer

    config, create_config = load_game_config(game, algorithm)
    config.policy.device = args.device
    config.policy.cuda = torch.device(args.device).type == 'cuda'
    model = config.policy.model
    metadata = None if checkpoint is None else read_model_metadata(Path(checkpoint), game, algorithm)
    model.update(dict(num_channels=32, num_res_blocks=2) if metadata is None else metadata)
    if args.num_channels is not None:
        model.num_channels = args.num_channels
    if args.num_res_blocks is not None:
        model.num_res_blocks = args.num_res_blocks
    config.policy.batch_size = args.batch_size
    if algorithm == 'unizero':
        config.policy.model.world_model_cfg.device = args.device
    # Use the recorded game result as the value target for every decision.
    config.policy.game_segment_length = (env.max_episode_steps + 1) // 2
    config.policy.td_steps = config.policy.game_segment_length
    config.policy.use_priority = False
    config = compile_config(config, seed=args.seed, auto=True, create_cfg=create_config, save_cfg=False)
    set_pkg_seed(args.seed, use_cuda=config.policy.cuda)
    policy = create_policy(config.policy, enable_field=['learn'])
    if checkpoint is not None:
        policy.learn_mode.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True))
    buffer_type = UniZeroGameBuffer if algorithm == 'unizero' else MuZeroGameBuffer
    replay = buffer_type(config.policy)
    with args.games.open(encoding='utf-8') as stream:
        for line_number, line in enumerate(stream, 1):
            try:
                segment = _to_segment(env, json.loads(line), config.policy)
            except (KeyError, TypeError, ValueError) as error:
                raise ValueError(f'{args.games}:{line_number}: {error}') from error
            replay.push_game_segments([[segment], [dict(done=True, priorities=None)]])
    size = replay.get_num_of_transitions()
    if size < args.batch_size:
        raise ValueError(f'{size} demonstration transitions available for batch size {args.batch_size}')
    print(f'Loaded {size} demonstration transitions.', flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_model_metadata(args.output.parent, game, algorithm, model)
    for update in range(1, args.updates + 1):
        batch = replay.sample(args.batch_size, policy)
        if algorithm == 'unizero':
            batch.append(update - 1)
        metrics = policy.learn_mode.forward(batch)
        if update == 1 or update % 100 == 0:
            print(f'Update {update}: policy_loss={metrics["policy_loss"]:.4f}', flush=True)
        if update % args.save_every == 0 or update == args.updates:
            state = policy.learn_mode.state_dict()
            temporary = args.output.with_suffix('.writing')
            torch.save(state, temporary)
            temporary.replace(args.output)
