"""Warm-start a board-game policy from teacher-labelled games."""

import json

import numpy as np

from zoo.board_games.training import load_game_config, model_metadata_name


def _to_segment(env, game: dict, config):
    from lzero.mcts.buffer.game_segment import GameSegment

    segment = GameSegment(env.action_space, config.game_segment_length, config)
    moves = iter(game['actions'])
    teacher_actions = game.get('teacher_actions')
    observation = env.reset()
    if game['teacher_color'] == -1:
        observation = env.step(next(moves)).obs
    segment.reset([observation['observation']])
    for step, action in enumerate(moves):
        mask = observation['action_mask']
        target_action = action if teacher_actions is None else teacher_actions[step]
        if not 0 <= target_action < len(mask) or not mask[target_action]:
            raise ValueError(f'illegal teacher action at decision {step}: {target_action}')
        legal = np.flatnonzero(mask)
        segment.store_search_stats((legal == target_action).astype(np.int8).tolist(), game['outcome'])
        transition = env.step(action)
        if not transition.done:
            transition = env.step(next(moves))
        reward = game['outcome'] if transition.done else 0
        segment.append(
            action, transition.obs['observation'], reward, mask, -1, step,
        )
        observation = transition.obs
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
    config.policy.model.num_channels = args.num_channels
    config.policy.model.num_res_blocks = args.num_res_blocks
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
        for line in stream:
            segment = _to_segment(env, json.loads(line), config.policy)
            replay.push_game_segments([[segment], [dict(done=True, priorities=None)]])
    size = replay.get_num_of_transitions()
    if size < args.batch_size:
        raise ValueError(f'{size} demonstration transitions available for batch size {args.batch_size}')
    print(f'Loaded {size} demonstration transitions.', flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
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
    metadata = dict(game=game, algorithm=algorithm, model=config.policy.model)
    (args.output.parent / model_metadata_name(game)).write_text(json.dumps(metadata, indent=2) + '\n', encoding='utf-8')
