"""UniZero CTree preset for learning against the easy Xiangqi bot."""

from easydict import EasyDict

from zoo.board_games.chinese_chess.envs.action_encoding import ACTION_SPACE_SIZE

collector_env_num = 8
evaluator_env_num = 4
num_simulations = 25
num_unroll_steps = 5
game_segment_length = 128
max_env_step = 2_000_000
observation_shape = (57, 10, 9)

main_config = EasyDict(
    exp_name=f'data/chinese_chess/unizero_easy_ns{num_simulations}_seed0',
    env=dict(
        battle_mode='play_with_bot_mode',
        bot_difficulty='easy',
        timestep_unit='decision',
        collector_env_num=collector_env_num,
        evaluator_env_num=evaluator_env_num,
        n_evaluator_episode=evaluator_env_num,
        manager=dict(shared_memory=False),
        stop_value=0.9,
        max_episode_steps=500,
    ),
    policy=dict(
        model=dict(
            model_type='conv',
            observation_shape=observation_shape,
            image_channel=observation_shape[0],
            action_space_size=ACTION_SPACE_SIZE,
            downsample=False,
            num_res_blocks=2,
            num_channels=64,
            reward_support_range=(-1.0, 2.0, 1.0),
            value_support_range=(-1.0, 2.0, 1.0),
            world_model_cfg=dict(
                observation_shape=observation_shape,
                action_space_size=ACTION_SPACE_SIZE,
                obs_type='image',
                encoder_type='resnet',
                num_layers=2,
                num_heads=4,
                embed_dim=128,
                max_blocks=10,
                max_tokens=20,
                context_length=8,
                context_length_for_recurrent=8,
                support_size=3,
                env_num=collector_env_num + evaluator_env_num,
                collector_env_num=collector_env_num,
                evaluator_env_num=evaluator_env_num,
                device='cuda',
            ),
        ),
        cuda=True,
        env_type='board_games',
        action_type='varied_action_space',
        mcts_ctree=True,
        use_wandb=False,
        use_augmentation=False,
        isolate_eval_cache=True,
        game_segment_length=game_segment_length,
        num_unroll_steps=num_unroll_steps,
        td_steps=100,
        discount_factor=1.0,
        batch_size=128,
        update_per_collect=64,
        optim_type='AdamW',
        learning_rate=3e-4,
        num_simulations=num_simulations,
        collect_num_simulations=num_simulations,
        eval_num_simulations=num_simulations,
        reanalyze_ratio=0.0,
        num_segments=collector_env_num,
        replay_buffer_size=200_000,
        eval_freq=5_000,
        collector_env_num=collector_env_num,
        evaluator_env_num=evaluator_env_num,
    ),
)

create_config = EasyDict(
    env=dict(type='chinese_chess', import_names=['zoo.board_games.chinese_chess.envs.chinese_chess_env']),
    env_manager=dict(type='subprocess'),
    policy=dict(type='unizero', import_names=['lzero.policy.unizero']),
)

if __name__ == '__main__':
    from lzero.entry import train_unizero_segment

    train_unizero_segment([main_config, create_config], seed=0, max_env_step=max_env_step)
