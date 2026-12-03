"""Default single-task Atari UniZero recipe with history-conditioned TD(5) targets.

Training uses episodic lives, unclipped rewards scaled by 0.1 and aligned
observation-action histories for decisions, transitions and bootstrapping.
Six episodes are evaluated in original score units. Pong caps each at 12,000 decisions.
"""

from easydict import EasyDict

from zoo.atari.config._atari_unizero_segment_utils import _resolve_grad_clip_mode, _safe_run_name
from zoo.atari.config.atari_env_action_space_map import atari_env_action_space_map
from zoo.atari.config._atari_unizero_search import full_context_world_model_config


def build_config(
        env_id='ALE/MsPacman-v5',
        seed=0,
        max_env_step_override=None,
        use_augmentation=False,
        grad_clip_mode_override=None,
        run_name=None,
        mcts_sibling_batch_size=1,
        mcts_leaf_batch_size=1,
        retain_context_activations=False,
):
    action_space_size = atari_env_action_space_map[env_id]
    is_pong = env_id in ('ALE/Pong-v5', 'PongNoFrameskip-v4')
    use_augmentation = bool(use_augmentation)
    grad_clip_mode = _resolve_grad_clip_mode(use_augmentation, grad_clip_mode_override)

    # ==============================================================
    # begin of the most frequently changed config specified by the user
    # ==============================================================
    collector_env_num = 8
    evaluator_env_num = 6
    eval_freq = 2000 if is_pong else int(1e4)
    num_segments = 8
    game_segment_length = 200
    num_simulations = 50
    collect_num_simulations = 25
    max_env_step = int(4e5) if is_pong else 10_000_000
    batch_size = 256
    num_unroll_steps = 10
    infer_context_length = num_unroll_steps
    num_layers = 2
    replay_ratio = 0.1
    buffer_reanalyze_freq = 2e-10
    reanalyze_batch_size = 160
    reanalyze_partition = 0.75
    # ==============================================================
    # end of the most frequently changed config specified by the user
    # ==============================================================
    if max_env_step_override is not None:
        max_env_step = int(max_env_step_override)
        if max_env_step <= 0:
            raise ValueError(f'max_env_step must be positive, got {max_env_step}')

    main_config = EasyDict(
        dict(
            env=dict(
                stop_value=19 if is_pong else int(1e6),
                env_id=env_id,
                observation_shape=(3, 64, 64),
                gray_scale=False,
                collector_episode_life=True,
                collector_reward_scale=0.1,
                clip_rewards=False,
                collector_env_num=collector_env_num,
                evaluator_env_num=evaluator_env_num,
                n_evaluator_episode=evaluator_env_num,
                manager=dict(shared_memory=False),
            ),
            policy=dict(
                learn=dict(learner=dict(hook=dict(save_ckpt_after_iter=50000))),
                model=dict(
                    observation_shape=(3, 64, 64),
                    action_space_size=action_space_size,
                    reward_support_range=(-300., 301., 1.),
                    value_support_range=(-300., 301., 1.),
                    norm_type='LN',
                    num_res_blocks=1,
                    num_channels=64,
                    world_model_cfg=dict(
                        latent_recon_loss_weight=0.0,
                        perceptual_loss_weight=0.0,
                        norm_type='LN',
                        final_norm_option_in_obs_head='LayerNorm',
                        final_norm_option_in_encoder='LayerNorm',
                        predict_latent_loss_type='mse',
                        support_size=601,
                        # Fixed entropy coefficient; adaptive alpha is disabled below.
                        policy_entropy_weight=0.005,
                        max_blocks=num_unroll_steps,
                        max_tokens=2 * num_unroll_steps,
                        **full_context_world_model_config(num_unroll_steps),
                        checkpoint_learner_context_heads=not retain_context_activations,
                        action_space_size=action_space_size,
                        num_layers=num_layers,
                        num_heads=8,
                        embed_dim=768,
                        env_num=collector_env_num,
                        num_simulations=num_simulations,
                        game_segment_length=game_segment_length,
                        device='cuda',
                        # Uniform-replay baseline: skip TD-priority computation as well
                        # as prioritized sampling to avoid redundant learner work.
                        use_priority=False,
                        encoder_type='resnet',
                        use_normal_head=True,
                        optim_type='AdamW_mix_lr_wdecay',
                        root_cache_key_round_decimals=0,
                        # Auxiliary rollout objectives have no demonstrated joint
                        # sample/time benefit for these defaults.
                        open_loop_diagnostic_freq=1000,
                        open_loop_diagnostic_batch_size=16,
                        open_loop_consistency_loss_weight=0,
                        open_loop_consistency_batch_size=8,
                        open_loop_consistency_horizon=4,
                        open_loop_prefix_transitions=3,
                        # Policy-stability protections (soft_tanh policy-logits clip +-10).
                        use_policy_logits_clip=True,
                        policy_logits_clip_method='soft_tanh',
                        policy_logits_clip_min=-10.0,
                        policy_logits_clip_max=10.0,
                    ),
                ),
                model_path=None,
                # Learning settings
                optim_type='AdamW_mix_lr_wdecay',
                learning_rate=0.0001,
                weight_decay=1e-2,
                batch_size=batch_size,
                replay_ratio=replay_ratio,
                num_unroll_steps=num_unroll_steps,
                num_segments=num_segments,
                game_segment_length=game_segment_length,
                # KV caches are cleared once per env per this many env steps.
                kv_cache_clear_interval=2000,
                empty_cuda_cache_on_cache_reset=True,
                num_simulations=num_simulations,
                collect_num_simulations=collect_num_simulations,
                mcts_sibling_batch_size=mcts_sibling_batch_size,
                mcts_leaf_batch_size=mcts_leaf_batch_size,
                eval_num_simulations=num_simulations,
                eval_mcts_deterministic=True,
                td_steps=5,
                learner_replay_context=True,
                learner_transition_context=True,
                restore_collect_history=True,
                replay_boundary_targets=True,
                bootstrap_value_context=True,
                fixed_temperature_value=0.25,
                obs_loss_weight=10.0,
                value_loss_weight=0.5,
                grad_clip_value=5.0,
                grad_clip_mode=grad_clip_mode,
                use_augmentation=use_augmentation,
                augmentation=['shift', 'intensity'],
                use_adaptive_entropy_weight=False,
                policy_ls_eps_start=0.0,
                policy_ls_eps_end=0.0,
                label_smoothing_eps=0.1,
                reward_label_smoothing_eps=None,
                value_label_smoothing_eps=None,
                scalar_label_smoothing_mode='uniform',
                use_continuous_label_smoothing=True,
                continuous_ls_eps=0.05,
                monitor_norm_freq=10000,
                use_enhanced_policy_monitoring=True,
                use_priority=False,
                priority_prob_alpha=0.6,
                priority_prob_beta=0.4,
                # Reanalyze settings
                buffer_reanalyze_freq=buffer_reanalyze_freq,
                reanalyze_search_chunk_size=collector_env_num,
                reanalyze_batch_size=reanalyze_batch_size,
                reanalyze_partition=reanalyze_partition,
                use_wandb=False,
                ignore_checkpoint_save_errors=False,
                periodic_ckpt_keep_last=2,
                log_metric=True,
                tb_log_all=False,
                tb_metric_filter={name: True for name in (
                    'loss/total', 'loss/policy', 'loss/value', 'loss/reward', 'simulation/depth_mean',
                    'reanalyze/count', 'cache/root_hit_rate', 'eval/mean_return', 'analysis/open_loop_exposure_ratio',
                )},
                # Environment settings
                collector_env_num=collector_env_num,
                evaluator_env_num=evaluator_env_num,
                eval_freq=eval_freq,
                eval_interval_envsteps=20_000 if is_pong else 100_000,
                evaluation_seed=0,
                replay_buffer_size=int(5e5),
                # Policy checkpoints omit the replay buffer. Refill a small diverse
                # on-policy window before updating a resumed mature model.
                resume_buffer_min_transitions=10000,
            ),
        )
    )

    if is_pong:
        # Match the audited evaluation cap so a looping policy cannot consume
        # the default 108k steps per evaluation episode.
        main_config.env.eval_max_episode_steps = 12000

    create_config = EasyDict(
        dict(
            env=dict(
                type='atari_lightzero',
                import_names=['zoo.atari.envs.atari_lightzero_env'],
            ),
            env_manager=dict(type='subprocess'),
            policy=dict(
                type='unizero',
                import_names=['lzero.policy.unizero'],
            ),
        )
    )

    game_name = env_id.split('/')[-1].split('-')[0]
    if run_name is None:
        policy_config = main_config.policy
        world_model_config = policy_config.model.world_model_cfg
        augmentation_tag = (
            'fixed-aug' if use_augmentation and grad_clip_mode == 'separate_encoder'
            else 'aug-globalclip' if use_augmentation
            else 'noaug'
        )
        stab_fix_tag = 'stabfix' if world_model_config.use_policy_logits_clip else 'nostabfix'
        rebuild_kv_tag = (
            'rebuildkv' if world_model_config.rebuild_kv_window_from_tokens else 'norebuildkv'
        )
        contextual_reanalysis_tag = (
            'ctxreanalyze' if policy_config.get('contextual_reanalysis', False) else 'noctxreanalyze'
        )
        bootstrap_tag = 'bootctx' if policy_config.bootstrap_value_context else 'nobootctx'
        priority_tag = 'per' if policy_config.use_priority else 'noper'
        run_name = (
            f'{game_name}_uz_history_td5_h{num_unroll_steps}_ctx{infer_context_length}'
            f'_nlayer{num_layers}_gsl{game_segment_length}_bs{batch_size}'
            f'_rr{replay_ratio:g}_temp{policy_config.fixed_temperature_value:g}'
            f'_obs{policy_config.obs_loss_weight:g}_value{policy_config.value_loss_weight:g}'
            f'_nodecache{int(world_model_config.mcts_cache_by_node)}_policyls{policy_config.continuous_ls_eps:g}'
            f'_{stab_fix_tag}_{rebuild_kv_tag}_{contextual_reanalysis_tag}'
            f'_reanalyze{policy_config.buffer_reanalyze_freq:g}_{bootstrap_tag}'
            f'_olc{world_model_config.open_loop_consistency_loss_weight:g}'
            f'_{priority_tag}_{augmentation_tag}'
            f'_seed{seed}_{max_env_step / 1e6:g}m'
        )
        if mcts_sibling_batch_size > 1:
            run_name += f'_siblings{mcts_sibling_batch_size}'
        if mcts_leaf_batch_size > 1:
            run_name += f'_leaves{mcts_leaf_batch_size}'
        if retain_context_activations:
            run_name += '_retain-context'
    else:
        run_name = _safe_run_name(run_name)
    main_config.exp_name = (
        f'data_unizero_segment/{game_name}/{run_name}'
    )
    return main_config, create_config, max_env_step


def main(
        env_id='ALE/MsPacman-v5',
        seed=0,
        max_env_step_override=None,
        use_augmentation=False,
        grad_clip_mode_override=None,
        run_name=None,
        mcts_sibling_batch_size=1,
        mcts_leaf_batch_size=1,
        retain_context_activations=False,
        resume_from=None,
):
    main_config, create_config, max_env_step = build_config(
        env_id,
        seed,
        max_env_step_override=max_env_step_override,
        use_augmentation=use_augmentation,
        grad_clip_mode_override=grad_clip_mode_override,
        run_name=run_name,
        mcts_sibling_batch_size=mcts_sibling_batch_size,
        mcts_leaf_batch_size=mcts_leaf_batch_size,
        retain_context_activations=retain_context_activations,
    )

    from lzero.entry import train_unizero_segment
    train_unizero_segment(
        [main_config, create_config],
        seed=seed,
        model_path=resume_from or main_config.policy.model_path,
        max_env_step=max_env_step,
    )


def cli():
    import argparse

    parser = argparse.ArgumentParser(description='Train single-task Atari UniZero with history-conditioned TD(5).')
    parser.add_argument('--env', type=str, default='ALE/MsPacman-v5', help='Atari environment id.')
    parser.add_argument('--seed', type=int, default=0, help='Random seed.')
    parser.add_argument('--mcts-sibling-batch-size', type=int, default=1,
                        help='Maximum legal sibling predictions per parent. One keeps the legacy search.')
    parser.add_argument('--mcts-leaf-batch-size', type=int, default=1,
                        help='Maximum distinct leaves selected per root before inference and backup.')
    parser.add_argument('--retain-context-activations', action='store_true',
                        help='Use more GPU memory to skip recomputing contextual activations during backpropagation.')
    parser.add_argument('--resume-from', help='Resume from a learner checkpoint, collecting fresh replay.')
    augmentation_group = parser.add_mutually_exclusive_group()
    augmentation_group.add_argument(
        '--use-augmentation', dest='use_augmentation', action='store_true',
        help='Enable coherent shift/intensity augmentation with separate encoder clipping by default.',
    )
    augmentation_group.add_argument(
        '--no-augmentation', dest='use_augmentation', action='store_false',
        help='Disable augmentation and use global clipping by default (baseline).',
    )
    parser.set_defaults(use_augmentation=False)
    parser.add_argument(
        '--grad-clip-mode', choices=('global', 'separate_encoder'), default=None,
        help='Override clipping topology; normally inferred from the augmentation setting.',
    )
    parser.add_argument(
        '--run-name', type=str, default=None,
        help='Optional unique run-directory basename under data_unizero_segment/<game>/.',
    )
    parser.add_argument(
        '--max-env-step',
        type=int,
        default=None,
        help='Override the default env-step budget: 400000 for Pong, 10000000 for other games.',
    )
    args = parser.parse_args()
    main(
        args.env,
        args.seed,
        max_env_step_override=args.max_env_step,
        use_augmentation=args.use_augmentation,
        grad_clip_mode_override=args.grad_clip_mode,
        run_name=args.run_name,
        mcts_sibling_batch_size=args.mcts_sibling_batch_size,
        mcts_leaf_batch_size=args.mcts_leaf_batch_size,
        retain_context_activations=args.retain_context_activations,
        resume_from=args.resume_from,
    )


if __name__ == '__main__':
    cli()
