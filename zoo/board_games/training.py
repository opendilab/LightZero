"""Shared board-game settings for training, evaluation and browser play."""

from dataclasses import dataclass
from importlib import import_module
import json
from typing import Tuple

from easydict import EasyDict

CHECKPOINT_ALGORITHMS = ('muzero', 'unizero')
BOT_LEVELS = ('random', 'easy', 'medium', 'hard')


@dataclass(frozen=True)
class GameSpec:
    title: str
    colors: Tuple[str, str]
    port: int

    def side(self, player: int) -> str:
        return 'draw' if player == -1 else self.colors[player - 1]


GAME_SPECS = {
    'chinese_chess': GameSpec('中国象棋', ('red', 'black'), 8765),
    'chess': GameSpec('国际象棋', ('white', 'black'), 8766),
    'go9': GameSpec('围棋 9×9', ('black', 'white'), 8767),
    'go19': GameSpec('围棋 19×19', ('black', 'white'), 8768),
}


def load_game_config(game, algorithm):
    if game not in GAME_SPECS:
        raise ValueError(f'unsupported board game: {game!r}')
    if game in ('go9', 'go19'):
        from zoo.board_games.go.config import load_config

        return load_config(algorithm, board_size=int(game[2:]))
    module = import_module(f'zoo.board_games.{game}.config')
    return module.load_config(algorithm)


def make_game_env(game, options=None):
    """Create a single-ply environment using the training observation layout."""
    from ding.utils import ENV_REGISTRY

    config, create_config = load_game_config(game, 'muzero')
    for module_name in create_config.env.import_names:
        import_module(module_name)
    config.env.battle_mode = 'self_play_mode'
    if options is not None:
        config.env.update(options)
    return ENV_REGISTRY.get(create_config.env.type)(config.env)


def model_metadata_name(game):
    return 'xiangqi_model.json' if game == 'chinese_chess' else 'board_game_model.json'


def read_model_metadata(checkpoint, game, algorithm):
    """Find model settings beside a checkpoint or one directory above it."""
    for directory in (checkpoint.parent, checkpoint.parent.parent):
        path = directory / model_metadata_name(game)
        if path.is_file():
            spec = json.loads(path.read_text(encoding='utf-8'))
            if spec.get('game', game) != game or spec['algorithm'] != algorithm:
                raise ValueError(f'{checkpoint.name} does not match the selected game and algorithm')
            return spec['model']
    return None


def write_model_metadata(directory, game, algorithm, model):
    path = directory / model_metadata_name(game)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(dict(game=game, algorithm=algorithm, model=model), indent=2) + '\n', encoding='utf-8')
    temporary.replace(path)


def sync_env_counts(config):
    collector, evaluator = config.env.collector_env_num, config.env.evaluator_env_num
    config.policy.collector_env_num = collector
    config.policy.evaluator_env_num = evaluator
    if 'world_model_cfg' in config.policy.model:
        world_model = config.policy.model.world_model_cfg
        world_model.collector_env_num = collector
        world_model.evaluator_env_num = evaluator
        world_model.env_num = (
            collector + evaluator if config.policy.get('isolate_eval_cache', False) else max(collector, evaluator)
        )


def enable_unizero_history(policy):
    """Use the repaired history and replay paths from the UniZero segment trainer."""
    policy.update(
        learner_replay_context=True,
        learner_transition_context=True,
        restore_collect_history=True,
        replay_boundary_targets=True,
        bootstrap_value_context=True,
        eval_mcts_deterministic=True,
    )
    policy.model.world_model_cfg.update(
        context_length=2 * policy.num_unroll_steps,
        rebuild_kv_window_from_tokens=True,
        mcts_cache_by_node=True,
        replay_context_use_prediction_window=True,
    )


def bot_training_config(game, algorithm, env_type, env_module, observation_shape, actions, **env_options):
    if algorithm not in CHECKPOINT_ALGORITHMS:
        raise ValueError(f'unsupported board-game algorithm: {algorithm!r}')
    env = EasyDict(
        battle_mode='play_with_bot_mode',
        bot_difficulty='easy',
        collector_env_num=8,
        evaluator_env_num=4,
        n_evaluator_episode=4,
        manager=dict(shared_memory=False),
        max_episode_steps=512,
        stop_value=0.9,
    )
    env.update(env_options)
    model = EasyDict(
        model_type='conv',
        observation_shape=observation_shape,
        image_channel=observation_shape[0],
        action_space_size=actions,
        downsample=False,
        num_res_blocks=2,
        num_channels=64,
        reward_support_range=(-1.0, 2.0, 1.0),
        value_support_range=(-1.0, 2.0, 1.0),
        discrete_action_encoding_type='not_one_hot',
    )
    policy = EasyDict(
        model=model,
        cuda=True,
        env_type='board_games',
        action_type='varied_action_space',
        mcts_ctree=True,
        use_augmentation=False,
        use_wandb=False,
        game_segment_length=128,
        num_unroll_steps=5,
        td_steps=100,
        discount_factor=1.0,
        batch_size=128,
        update_per_collect=64,
        optim_type='AdamW',
        learning_rate=3e-4,
        num_simulations=25,
        reanalyze_ratio=0.0,
        replay_buffer_size=200_000,
        eval_freq=2_000,
        n_episode=env.collector_env_num,
    )
    if algorithm == 'unizero':
        policy.model.world_model_cfg = EasyDict(
            observation_shape=observation_shape,
            action_space_size=actions,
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
            device='cuda',
        )
        policy.update(
            isolate_eval_cache=True,
            collect_num_simulations=policy.num_simulations,
            eval_num_simulations=policy.num_simulations,
            num_segments=env.collector_env_num,
        )
    config = EasyDict(exp_name=f'data/{game}/{algorithm}_easy', env=env, policy=policy)
    sync_env_counts(config)
    create_config = EasyDict(
        env=dict(type=env_type, import_names=[env_module]),
        env_manager=dict(type='subprocess'),
        policy=dict(type=algorithm, import_names=[f'lzero.policy.{algorithm}']),
    )
    return config, create_config
