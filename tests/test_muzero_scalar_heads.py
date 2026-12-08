from copy import deepcopy

import gymnasium as gym
import numpy as np
import pytest
import torch


class ShortEpisodeEnv(gym.Env):
    observation_space = gym.spaces.Box(-1, 1, shape=(27,), dtype=np.float32)
    action_space = gym.spaces.Discrete(27)

    def __init__(self):
        self.episode = 0

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.step_number = 0
        self.episode += 1
        return np.zeros(27, dtype=np.float32), {}

    def step(self, action):
        self.step_number += 1
        observation = np.full(27, 0.1 * self.step_number, dtype=np.float32)
        return observation, float(self.step_number), False, self.step_number >= 3 + self.episode % 5, {}


@pytest.mark.parametrize('categorical', [True, False])
def test_gymnasium_scalar_rewards_and_variable_episode_lengths(tmp_path, monkeypatch, categorical):
    from lzero.entry import train_muzero_with_gym_env
    from lzero.mcts.buffer.game_buffer_muzero import MuZeroGameBuffer
    from lzero.model.muzero_model_mlp import MuZeroModelMLP
    from zoo.classic_control.cartpole.config.cartpole_muzero_config import main_config, create_config

    env_id = f'LightZeroShortEpisode{int(categorical)}-v0'
    monkeypatch.setitem(gym.envs.registration.registry, env_id, gym.envs.registration.EnvSpec(
        id=env_id, entry_point=ShortEpisodeEnv,
    ))
    cfg, create = deepcopy(main_config), deepcopy(create_config)
    cfg.exp_name = 'short-episodes'
    cfg.env.update(
        env_id=env_id, continuous=False, manually_discretization=False,
        collector_env_num=1, evaluator_env_num=1, n_evaluator_episode=2, stop_value=1e9,
    )
    cfg.policy.update(
        cuda=False, collector_env_num=1, evaluator_env_num=1, n_episode=3, batch_size=4,
        game_segment_length=8, num_unroll_steps=5, td_steps=5, num_simulations=3,
        update_per_collect=1, replay_buffer_size=100, reanalyze_ratio=0.,
    )
    cfg.policy.model.update(
        observation_shape=27, action_space_size=27, latent_state_dim=32, categorical_distribution=categorical,
    )
    model = MuZeroModelMLP(**cfg.policy.model)
    prediction_parameters = {
        name: parameter.detach().clone() for name, parameter in model.named_parameters()
        if 'fc_reward' in name or 'fc_value' in name
    }
    assert prediction_parameters
    original = MuZeroGameBuffer._compute_target_reward_value
    batches = []

    def inspect_targets(buffer, *args, **kwargs):
        rewards, values = original(buffer, *args, **kwargs)
        assert rewards.shape == values.shape == (4, 6)
        assert np.issubdtype(rewards.dtype, np.floating)
        assert (rewards == 0).any() and (rewards > 0).any()
        batches.append(rewards)
        return rewards, values

    monkeypatch.setattr(MuZeroGameBuffer, '_compute_target_reward_value', inspect_targets)
    monkeypatch.chdir(tmp_path)
    train_muzero_with_gym_env([cfg, create], seed=0, model=model, max_train_iter=1, max_env_step=100)
    assert batches
    updated = dict(model.named_parameters())
    for name in ('fc_reward', 'fc_value'):
        assert any(
            name in key and not torch.equal(old, updated[key])
            for key, old in prediction_parameters.items()
        )
