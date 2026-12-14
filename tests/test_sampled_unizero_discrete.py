from copy import deepcopy

import gymnasium as gym
import numpy as np
import pytest
import torch
from ding.envs import BaseEnv, BaseEnvTimestep
from ding.utils import ENV_REGISTRY


@ENV_REGISTRY.register('test_large_discrete_sampled_unizero')
class LargeDiscreteEnv(BaseEnv):
    """Seven-step episodes with sparse high action IDs and varying legal counts."""

    action_space = gym.spaces.Discrete(47049)
    observation_space = gym.spaces.Box(-1., 1., shape=(3,), dtype=np.float32)
    reward_space = gym.spaces.Box(-1., 1., shape=(1,), dtype=np.float32)

    def __init__(self, cfg):
        self.timestep = 0

    def _observation(self):
        mask = np.zeros(self.action_space.n, dtype=np.int8)
        legal = [3, 464, 1950, 21000, 42000, 47048]
        mask[legal[:2 + self.timestep % 5]] = 1
        return dict(observation=np.full(3, self.timestep / 7, dtype=np.float32),
                    action_mask=mask, to_play=-1, timestep=self.timestep)

    def reset(self):
        self.timestep = 0
        return self._observation()

    def step(self, action):
        assert self._observation()['action_mask'][int(action)] == 1
        self.timestep += 1
        done = self.timestep == 7
        return BaseEnvTimestep(self._observation(), np.array([1.], dtype=np.float32), done,
                               {'eval_episode_return': 7.} if done else {})

    def seed(self, seed, dynamic_seed=True):
        pass

    def close(self):
        pass

    def __repr__(self):
        return 'LargeDiscreteEnv'


@pytest.mark.parametrize('continuous', [False, True])
def test_sampled_unizero_training_and_eval_only_checkpoint(tmp_path, monkeypatch, continuous):
    from lzero.entry import train_unizero
    from lzero.policy.sampled_unizero import SampledUniZeroPolicy
    from zoo.classic_control.pendulum.config.pendulum_cont_sampled_unizero_config import main_config, create_config

    cfg, create = deepcopy(main_config), deepcopy(create_config)
    cfg.exp_name = 'sampled-unizero'
    cfg.env.update(collector_env_num=3, evaluator_env_num=2, n_evaluator_episode=2, stop_value=float('inf'))
    cfg.policy.update(
        cuda=False, collector_env_num=3, evaluator_env_num=2, n_episode=3, batch_size=4,
        game_segment_length=12, num_unroll_steps=3, td_steps=5, num_simulations=3,
        update_per_collect=1, replay_buffer_size=200, reanalyze_ratio=0.5, use_wandb=False,
        isolate_eval_cache=True,
    )
    action_count = 1 if continuous else LargeDiscreteEnv.action_space.n
    cfg.policy.model.update(action_space_size=action_count, continuous_action_space=continuous,
                            num_of_sampled_actions=4)
    cfg.policy.model.world_model_cfg.update(
        device='cpu', num_layers=1, num_heads=2, embed_dim=32, max_cache_size=64,
        action_space_size=action_count, continuous_action_space=continuous, num_of_sampled_actions=4,
        num_unroll_steps=3, env_num=5, collector_env_num=3, evaluator_env_num=2,
    )
    create.env_manager.type = 'base'
    if not continuous:
        create.env.update(type='test_large_discrete_sampled_unizero', import_names=[])
        cfg.policy.action_type = 'varied_action_space'
    monkeypatch.chdir(tmp_path)

    trained = train_unizero([cfg, create], seed=0, max_train_iter=1, max_env_step=1000)
    checkpoint = trained.learn_mode.state_dict()
    assert all(not key.startswith('_orig_mod.') for key in checkpoint['model'])
    assert checkpoint['optimizer_world_model']['state']
    assert all(torch.isfinite(param).all() for param in trained._learn_model.parameters())
    data = torch.rand(1, 3)
    mask = [None] if continuous else [LargeDiscreteEnv({}).reset()['action_mask']]
    previous_eval_actions = list(trained.last_batch_action_eval)
    trained.collect_mode.reset([2])
    collected = trained.collect_mode.forward(data, mask, to_play=[-1], ready_env_id=[2])
    assert set(collected) == {2}
    torch.testing.assert_close(trained.last_batch_obs_collect[2], data[0])
    assert all(a is b for a, b in zip(previous_eval_actions, trained.last_batch_action_eval))

    evaluator = SampledUniZeroPolicy(deepcopy(trained._cfg), enable_field=['eval'])
    evaluator.eval_mode.load_state_dict({'model': {
        '_orig_mod.' + key: value for key, value in checkpoint['model'].items()
    }})
    evaluator.eval_mode.reset([1])
    result = evaluator.eval_mode.forward(data, mask, [-1], ready_env_id=[1])
    assert set(result) == {1}
    assert np.isfinite(result[1]['predicted_value']).all()
    assert evaluator._eval_model.world_model.current_infer_env_ids == [4]
    assert evaluator.last_batch_action_eval[0] == -1


def test_inverse_scalar_transform_keeps_softmax_gradient():
    from lzero.policy import DiscreteSupport, InverseScalarTransform

    logits = torch.tensor([[-0.3, 0.1, 0.7, 0.9, 0.4]], requires_grad=True)
    transform = InverseScalarTransform(DiscreteSupport(-2, 3, 1), categorical_distribution=True)
    assert torch.isfinite(transform(logits)).all()
    transform(logits).sum().backward()
    assert torch.isfinite(logits.grad).all()
    assert logits.grad.abs().sum() > 0
