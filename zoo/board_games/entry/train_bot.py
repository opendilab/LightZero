"""Train a LightZero agent against a configurable board-game opponent."""

import argparse
from datetime import datetime
import math
import os
from pathlib import Path
from typing import Any, Optional

from zoo.board_games.training import (
    BOT_LEVELS,
    CHECKPOINT_ALGORITHMS,
    enable_unizero_history,
    load_game_config,
    read_model_metadata,
    sync_env_counts,
    write_model_metadata,
)


def _trainer(algorithm: str):
    from lzero.entry import train_alphazero, train_muzero, train_unizero_segment

    return {
        'alphazero': train_alphazero,
        'muzero': train_muzero,
        'unizero': train_unizero_segment,
    }[algorithm]


def _parser(algorithms, default_difficulty: Optional[str], parents) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, parents=list(parents))
    parser.add_argument('algo', choices=algorithms)
    parser.add_argument('--bot-difficulty', choices=BOT_LEVELS, default=default_difficulty)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--eval-seed', type=int, default=None)
    parser.add_argument('--max-env-step', type=int, default=None)
    parser.add_argument('--max-train-iter', type=int, default=None)
    parser.add_argument('--num-simulations', type=int, default=None)
    parser.add_argument('--eval-simulations', type=int, default=None, help='override UniZero evaluation simulations')
    parser.add_argument('--unizero-history', action='store_true', help='enable history-conditioned learning and replay')
    parser.add_argument('--retain-context-activations', action='store_true', help='skip UniZero context-head recomputation')
    parser.add_argument('--mcts-leaf-batch-size', type=int, default=None, help='number of concurrent leaves per UniZero tree')
    parser.add_argument('--collector-env-num', type=int, default=None)
    parser.add_argument('--evaluator-env-num', type=int, default=None)
    parser.add_argument('--eval-episodes', type=int, default=None)
    parser.add_argument('--n-episode', type=int, default=None)
    updates = parser.add_mutually_exclusive_group()
    updates.add_argument('--update-per-collect', type=int, default=None)
    updates.add_argument('--replay-ratio', type=float, help='learner updates per collected transition')
    parser.add_argument('--prioritized-replay', action='store_true', help='sample replay by value prediction error')
    parser.add_argument('--batch-size', type=int, default=None)
    parser.add_argument('--game-segment-length', type=int, default=None)
    parser.add_argument('--td-steps', type=int, default=None, help='MuZero or UniZero value target horizon')
    parser.add_argument('--learning-rate', type=float, default=None)
    parser.add_argument('--eval-freq', type=int, default=None)
    parser.add_argument('--eval-interval-envsteps', type=int, default=None, help='UniZero evaluation interval in env steps')
    parser.add_argument('--keep-checkpoints', type=int, default=None, help='retain this many periodic UniZero checkpoints')
    parser.add_argument(
        '--stop-value', type=float, default=None, help='stop when mean evaluation return reaches this value'
    )
    parser.add_argument('--stop-win-rate', type=float, default=None, help='optional MuZero or UniZero win-rate target')
    parser.add_argument('--max-episode-steps', type=int, default=None, help='maximum physical plies per game')
    parser.add_argument('--num-res-blocks', type=int, default=None)
    parser.add_argument('--num-channels', type=int, default=None)
    parser.add_argument('--exp-name', default=None)
    checkpoints = parser.add_mutually_exclusive_group()
    checkpoints.add_argument('--checkpoint', type=Path, help='load a local learner checkpoint')
    checkpoints.add_argument('--init-weights', type=Path, help='start with checkpoint weights and a fresh optimizer')
    parser.add_argument('--resume-buffer-min-transitions', type=int, help='collect this much replay before resumed learning')
    parser.add_argument('--cpu', action='store_true', help='disable CUDA')
    parser.add_argument('--smoke-test', action='store_true', help='apply a tiny startup-only configuration')
    return parser


def _set_if_not_none(obj: Any, key: str, value: Any) -> None:
    if value is not None:
        obj[key] = value


def main(game: str, default_difficulty: Optional[str] = None, *, parents=()) -> None:
    algorithms = ('alphazero', *CHECKPOINT_ALGORITHMS) if game == 'chinese_chess' else CHECKPOINT_ALGORITHMS
    parser = _parser(algorithms, default_difficulty, parents)
    args = parser.parse_args()
    resume_muzero = game == 'chinese_chess' and args.algo == 'muzero' and args.checkpoint is not None
    if args.stop_win_rate is not None and (args.algo == 'alphazero' or not 0 <= args.stop_win_rate <= 1):
        parser.error('--stop-win-rate must be between 0 and 1 for MuZero or UniZero')
    segment_options = (args.eval_simulations, args.eval_interval_envsteps, args.keep_checkpoints)
    if args.algo != 'unizero' and any(value is not None for value in segment_options):
        parser.error('--eval-simulations, --eval-interval-envsteps and --keep-checkpoints apply to UniZero')
    if args.algo != 'unizero' and (
        args.unizero_history or args.retain_context_activations or args.mcts_leaf_batch_size is not None
    ):
        parser.error('--unizero-history, --retain-context-activations and --mcts-leaf-batch-size apply to UniZero')
    if args.algo == 'alphazero' and args.td_steps is not None:
        parser.error('--td-steps applies to MuZero and UniZero')
    if args.algo == 'alphazero' and args.prioritized_replay:
        parser.error('--prioritized-replay applies to MuZero and UniZero')
    if args.resume_buffer_min_transitions is not None and (
        args.resume_buffer_min_transitions < 0 or args.checkpoint is None
        or not (resume_muzero or args.algo == 'unizero')
    ):
        parser.error('--resume-buffer-min-transitions requires a non-negative count and a supported --checkpoint resume')
    positive_options = (
        'num_simulations', 'eval_simulations', 'n_episode', 'eval_interval_envsteps', 'eval_freq',
        'collector_env_num', 'evaluator_env_num', 'eval_episodes', 'max_episode_steps', 'max_env_step',
        'max_train_iter', 'update_per_collect', 'batch_size', 'game_segment_length', 'num_channels',
        'td_steps', 'mcts_leaf_batch_size',
    )
    for name in positive_options:
        value = getattr(args, name)
        if value is not None and value < 1:
            parser.error(f'--{name.replace("_", "-")} must be positive')
    if args.seed < 0 or (args.eval_seed is not None and args.eval_seed < 0):
        parser.error('seeds must be non-negative')
    if args.num_res_blocks is not None and args.num_res_blocks < 0:
        parser.error('--num-res-blocks must be non-negative')
    if args.learning_rate is not None and (not math.isfinite(args.learning_rate) or args.learning_rate <= 0):
        parser.error('--learning-rate must be positive and finite')
    if args.keep_checkpoints is not None and args.keep_checkpoints < 0:
        parser.error('--keep-checkpoints must be non-negative')
    if args.replay_ratio is not None and (
        args.algo == 'alphazero' or not math.isfinite(args.replay_ratio) or args.replay_ratio <= 0
    ):
        parser.error('--replay-ratio must be positive and finite and applies to MuZero and UniZero')
    config, create_config = load_game_config(game, args.algo)
    checkpoint = args.checkpoint or args.init_weights
    if args.init_weights is not None:
        if args.algo == 'alphazero':
            parser.error('--init-weights applies to MuZero and UniZero')
        config.policy.load_weights_only = True
    if checkpoint is not None:
        checkpoint = checkpoint.expanduser().resolve()
        if not checkpoint.is_file():
            parser.error(f'checkpoint not found: {checkpoint}')
        metadata = read_model_metadata(checkpoint, game, args.algo)
        if metadata is not None:
            config.policy.model.update(metadata)

    _set_if_not_none(config.env, 'bot_difficulty', args.bot_difficulty)
    difficulty = config.env.get('bot_difficulty', config.env.get('bot_action_type', 'random'))
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    output = Path(args.exp_name or f'data/{game}/{args.algo}_{difficulty}_s{args.seed}_{stamp}')
    if output.exists():
        output = output.with_name(f'{output.name}_{stamp}')
    config.exp_name = os.path.relpath(output)
    config.renew_dir = False
    _set_if_not_none(config.env, 'stop_value', args.stop_value)
    _set_if_not_none(config.env, 'max_episode_steps', args.max_episode_steps)
    _set_if_not_none(config.policy, 'update_per_collect', args.update_per_collect)
    if args.replay_ratio is not None:
        config.policy.update_per_collect = None
        config.policy.replay_ratio = args.replay_ratio
    if args.prioritized_replay:
        config.policy.use_priority = True
        config.policy.use_max_priority_for_new_data = True
    if resume_muzero:
        config.policy.resume_training_counters = True
    _set_if_not_none(config.policy, 'resume_buffer_min_transitions', args.resume_buffer_min_transitions)
    _set_if_not_none(config.policy, 'batch_size', args.batch_size)
    _set_if_not_none(config.policy, 'game_segment_length', args.game_segment_length)
    _set_if_not_none(config.policy, 'td_steps', args.td_steps)
    _set_if_not_none(config.policy, 'learning_rate', args.learning_rate)
    _set_if_not_none(config.policy, 'eval_freq', args.eval_freq)
    _set_if_not_none(config.policy, 'stop_win_rate', args.stop_win_rate)
    _set_if_not_none(config.policy.model, 'num_res_blocks', args.num_res_blocks)
    _set_if_not_none(config.policy.model, 'num_channels', args.num_channels)

    if args.num_simulations is not None:
        if args.algo == 'alphazero':
            config.policy.mcts.num_simulations = args.num_simulations
        else:
            config.policy.num_simulations = args.num_simulations
    if args.collector_env_num is not None:
        config.env.collector_env_num = args.collector_env_num
    if args.evaluator_env_num is not None:
        config.env.evaluator_env_num = args.evaluator_env_num
        config.env.n_evaluator_episode = args.evaluator_env_num
    _set_if_not_none(config.env, 'n_evaluator_episode', args.eval_episodes)
    if args.algo == 'unizero':
        config.policy.num_segments = args.n_episode or config.env.collector_env_num
        _set_if_not_none(config.policy, 'collect_num_simulations', args.num_simulations)
        _set_if_not_none(config.policy, 'eval_num_simulations', args.eval_simulations or args.num_simulations)
        _set_if_not_none(config.policy, 'eval_interval_envsteps', args.eval_interval_envsteps)
        _set_if_not_none(config.policy, 'periodic_ckpt_keep_last', args.keep_checkpoints)
    else:
        config.policy.n_episode = args.n_episode or max(config.policy.n_episode, config.env.collector_env_num)
        if not args.smoke_test and config.policy.n_episode < config.env.collector_env_num:
            parser.error('--n-episode must cover at least one episode per collector environment')
    config.policy.evaluation_seed = args.eval_seed if args.eval_seed is not None else args.seed + 10_000

    import torch

    config.policy.cuda = not args.cpu and torch.cuda.is_available()

    max_env_step = args.max_env_step
    if max_env_step is None:
        max_env_step = int(2e6)

    if args.smoke_test:
        config.env.collector_env_num = 1
        config.env.evaluator_env_num = 1
        config.env.n_evaluator_episode = 1
        config.env.max_episode_steps = 12
        config.env.stop_value = 2.0
        config.policy.collector_env_num = 1
        config.policy.evaluator_env_num = 1
        config.policy.n_episode = 1
        config.policy.update_per_collect = 1
        config.policy.batch_size = 4
        config.policy.eval_freq = 10000
        if checkpoint is None:
            config.policy.model.num_res_blocks = 1
            config.policy.model.num_channels = 16
        config.policy.cuda = False
        if args.algo == 'alphazero':
            config.policy.mcts.num_simulations = 2
        else:
            config.policy.num_simulations = 2
            config.policy.game_segment_length = 6
            config.policy.td_steps = 6
            config.policy.num_unroll_steps = 2
            config.policy.replay_buffer_size = 100
        create_config.env_manager.type = 'base'
        max_env_step = 1

    sync_env_counts(config)
    if args.algo == 'unizero':
        config.policy.model.world_model_cfg.device = 'cuda' if config.policy.cuda else 'cpu'
        if args.smoke_test:
            config.policy.num_segments = 1
            config.policy.collect_num_simulations = 2
            config.policy.eval_num_simulations = 2
        if args.unizero_history:
            enable_unizero_history(config.policy)
        if args.retain_context_activations:
            config.policy.model.world_model_cfg.checkpoint_learner_context_heads = False
        _set_if_not_none(config.policy, 'mcts_leaf_batch_size', args.mcts_leaf_batch_size)

    train_args = dict(seed=args.seed, max_env_step=max_env_step)
    _set_if_not_none(train_args, 'max_train_iter', args.max_train_iter)
    if checkpoint is not None:
        train_args['model_path'] = str(checkpoint)
    output.mkdir(parents=True)
    write_model_metadata(output, game, args.algo, config.policy.model)
    label = 'XIANGQI' if game == 'chinese_chess' else game.upper()
    print(
        f'{label}_TRAIN_START algo={args.algo} opponent={difficulty} seed={args.seed} max_env_step={max_env_step} '
        f'exp_name={config.exp_name}',
        flush=True,
    )
    _trainer(args.algo)([config, create_config], **train_args)
    print(f'{label}_TRAIN_FINISHED algo={args.algo} exp_name={config.exp_name}', flush=True)
