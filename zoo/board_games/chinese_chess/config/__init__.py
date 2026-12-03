"""Training configurations for Chinese chess."""

from copy import deepcopy
from importlib import import_module

ALGORITHMS = ('alphazero', 'muzero', 'unizero')


def load_config(algorithm: str):
    if algorithm not in ALGORITHMS:
        raise ValueError(f'unsupported Xiangqi algorithm: {algorithm!r}')
    module = import_module(f'.chinese_chess_{algorithm}_bot_mode_config', __name__)
    return deepcopy(module.main_config), deepcopy(module.create_config)


def sync_env_counts(config) -> None:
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
