from copy import deepcopy

import numpy as np
import torch


def test_2048_collects_and_learns_observed_chance(tmp_path, monkeypatch):
    from lzero.entry import train_muzero
    from lzero.mcts.buffer.game_buffer_stochastic_muzero import StochasticMuZeroGameBuffer
    from zoo.game_2048.config.stochastic_muzero_2048_config import main_config, create_config
    from zoo.game_2048.envs.game_2048_env import Game2048Env

    cfg, create = deepcopy(main_config), deepcopy(create_config)
    cfg.exp_name = 'chance-labels'
    cfg.env.update(collector_env_num=2, evaluator_env_num=1, n_evaluator_episode=1, max_episode_steps=7)
    cfg.policy.update(
        cuda=False, collector_env_num=2, evaluator_env_num=1, n_episode=2,
        batch_size=4, game_segment_length=4, num_unroll_steps=3, td_steps=2, num_simulations=3,
        update_per_collect=1, replay_buffer_size=100, use_ture_chance_label_in_chance_encoder=True,
    )
    cfg.policy.model.update(num_channels=16, value_support_range=(0., 21., 1.), reward_support_range=(0., 21., 1.))
    create.env_manager.type = 'base'
    monkeypatch.chdir(tmp_path)

    episodes = []
    original_step = Game2048Env.step
    original_sample = StochasticMuZeroGameBuffer._sample_orig_data
    original_batch = StochasticMuZeroGameBuffer._make_batch
    batches = []

    def step(env, action):
        timestep = original_step(env, action)
        if env.episode_length == 1:
            env.test_chances = []
        env.test_chances.append(timestep.obs['chance'])
        if timestep.done:
            episodes.append(env.test_chances)
        return timestep

    def sample(buffer, batch_size):
        games, positions, indices, weights, make_times = original_sample(buffer, batch_size)
        terminal = buffer.game_segment_buffer[-1]
        # Exercise the terminal transition and padding deterministically.
        games[0] = terminal
        positions[0] = len(terminal) - 1
        return games, positions, indices, weights, make_times

    def make_batch(buffer, *args):
        result = original_batch(buffer, *args)
        current = result[-1]
        masks, chances = current[2], current[-1]
        np.testing.assert_array_equal(chances[0], [episodes[-1][-1], -1, -1])
        assert np.all(chances[masks > 0] >= 0)
        assert np.all(chances[masks == 0] == -1)
        # The final observation's chance has no accompanying action or timestep.
        terminal = buffer.game_segment_buffer[-1]
        assert len(terminal.chance_segment) == len(terminal.action_segment) + 1
        assert (terminal.timestep_segment == -1).all()
        batches.append(chances)
        return result

    monkeypatch.setattr(Game2048Env, 'step', step)
    monkeypatch.setattr(StochasticMuZeroGameBuffer, '_sample_orig_data', sample)
    monkeypatch.setattr(StochasticMuZeroGameBuffer, '_make_batch', make_batch)
    policy = train_muzero([cfg, create], seed=0, max_train_iter=1, max_env_step=100)
    assert batches
    assert all(torch.isfinite(param).all() for param in policy._learn_model.parameters())
