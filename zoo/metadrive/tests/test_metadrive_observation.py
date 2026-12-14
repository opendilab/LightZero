import numpy as np
import pytest


def test_top_down_observation_is_channel_first_in_replay(monkeypatch):
    pytest.importorskip('metadrive')
    import gymnasium as gym

    from lzero.mcts.buffer.game_segment import GameSegment
    from lzero.mcts.utils import prepare_observation
    from lzero.policy.sampled_efficientzero import SampledEfficientZeroPolicy
    from zoo.metadrive.env import metadrive_env

    raw = np.broadcast_to(np.arange(5, dtype=np.float32) / 5, (84, 84, 5)).copy()

    class Simulator:
        observation_space = gym.spaces.Box(0, 1, shape=(84, 84, 5), dtype=np.float32)
        action_space = gym.spaces.Box(-1, 1, shape=(2,), dtype=np.float32)

        def __init__(self, cfg):
            pass

        def reset(self):
            return raw

        def step(self, action):
            return 1.0 - raw, 1.0, True, {}

        def close(self):
            pass

    monkeypatch.setattr(metadrive_env, 'MetaDrive', Simulator)
    env = metadrive_env.MetaDriveEnv({})
    initial = env.reset()['observation']
    action = np.zeros(2, dtype=np.float32)
    timestep = env.step(action)
    final = timestep.obs['observation']
    for obs in (initial, final):
        assert obs.shape == (5, 84, 84)
        assert obs.flags.c_contiguous
        assert env.observation_space.contains(obs)
    np.testing.assert_array_equal(initial[:, 0, 0], raw[0, 0])
    np.testing.assert_array_equal(final[:, 0, 0], 1.0 - raw[0, 0])

    cfg = SampledEfficientZeroPolicy.default_config()
    cfg.model.observation_shape = (5, 84, 84)
    cfg.num_unroll_steps = 3
    segment = GameSegment(env.action_space, 4, cfg)
    segment.reset([initial])
    segment.append(action, final, timestep.reward)
    replay_obs = prepare_observation([segment.get_unroll_obs(0, num_unroll_steps=3, padding=True)], 'conv')
    assert replay_obs.shape == (1, 20, 84, 84)
    np.testing.assert_array_equal(replay_obs[0, :5], initial)
    # The replay stack repeats the final observed frame past the episode boundary.
    for offset in (5, 10, 15):
        np.testing.assert_array_equal(replay_obs[0, offset:offset + 5], final)
