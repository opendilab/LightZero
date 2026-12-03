from types import SimpleNamespace

import gymnasium
import numpy as np
from easydict import EasyDict

from zoo.atari.envs.atari_wrappers import (
    MaxAndSkipWrapper,
    EpisodicLifeWrapper,
    GymnasiumToGymWrapper,
    _atari_make_kwargs,
    _validate_ale_base_semantics,
)


def test_reseeding_after_life_loss_preserves_game_until_real_game_over():
    class LifeEnv(gymnasium.Env):
        observation_space = gymnasium.spaces.Box(0, 255, shape=(1,), dtype=np.uint8)
        action_space = gymnasium.spaces.Discrete(2)

        def __init__(self):
            self.remaining_lives = 3
            self.frames = 0
            self.reset_seeds = []
            self.ale = SimpleNamespace(lives=lambda: self.remaining_lives)

        def reset(self, *, seed=None, options=None):
            super().reset(seed=seed)
            self.reset_seeds.append(seed)
            self.remaining_lives = 3
            self.frames = 0
            return np.array([0], dtype=np.uint8), {}

        def step(self, action):
            self.frames += 1
            self.remaining_lives -= int(action == 1)
            return np.array([self.frames], dtype=np.uint8), 0., self.remaining_lives == 0, False, {}

    base = LifeEnv()
    adapter = GymnasiumToGymWrapper(base)
    env = EpisodicLifeWrapper(adapter)
    env.seed(11)
    assert base.reset_seeds == []
    env.reset()
    assert base.reset_seeds == [11]

    for lives, seed in ((2, 22), (1, 33)):
        assert env.step(1)[2]
        frames = base.frames
        env.seed(seed)
        env.reset()
        assert base.remaining_lives == lives
        assert base.frames == frames + 1  # Continue with the life wrapper's no-op.
        assert base.reset_seeds == [11]

    assert env.step(1)[2]
    env.seed(44)
    env.reset()
    assert base.remaining_lives == 3
    assert base.reset_seeds == [11, 44]
    env.reset()
    assert base.reset_seeds == [11, 44, None]  # A pending seed is consumed once.


def test_ale_v5_base_env_does_not_double_apply_frame_skip_or_sticky_actions():
    cfg = EasyDict(env_id='ALE/Pong-v5', render_mode_human=False, full_action_space=False)

    assert _atari_make_kwargs(cfg) == {
        'render_mode': 'rgb_array',
        'full_action_space': False,
        'frameskip': 1,
        'repeat_action_probability': 0.0,
    }


def test_legacy_noframeskip_env_keeps_registry_semantics():
    cfg = EasyDict(env_id='PongNoFrameskip-v4', render_mode_human=True, full_action_space=True)

    assert _atari_make_kwargs(cfg) == {
        'render_mode': 'human',
        'full_action_space': True,
    }


def test_legacy_config_without_optional_make_fields_uses_ale_defaults():
    cfg = EasyDict(env_id='PongNoFrameskip-v4')

    assert _atari_make_kwargs(cfg) == {
        'render_mode': 'rgb_array',
        'full_action_space': False,
    }


def test_invalid_ale_registry_semantics_raise_even_with_python_optimized():
    env = SimpleNamespace(
        spec=SimpleNamespace(kwargs={'frameskip': 4, 'repeat_action_probability': 0.25})
    )

    try:
        _validate_ale_base_semantics(env)
    except RuntimeError as error:
        assert 'action-repeat semantics' in str(error)
    else:
        raise AssertionError('invalid ALE base semantics must not be accepted')


def test_outer_macro_action_advances_exactly_four_frames_and_sums_rewards():
    class _CountingEnv(gymnasium.Env):
        observation_space = gymnasium.spaces.Box(0, 255, shape=(2, 2, 1), dtype=np.uint8)
        action_space = gymnasium.spaces.Discrete(2)

        def __init__(self):
            self.frames = 0

        def reset(self):
            self.frames = 0
            return np.zeros((2, 2, 1), dtype=np.uint8)

        def step(self, action):
            self.frames += 1
            observation = np.full((2, 2, 1), self.frames, dtype=np.uint8)
            return observation, float(self.frames), False, {}

    base_env = _CountingEnv()
    wrapped = MaxAndSkipWrapper(base_env, skip=4)
    _, reward, done, _ = wrapped.step(0)

    assert base_env.frames == 4
    assert reward == 1.0 + 2.0 + 3.0 + 4.0
    assert done is False


def test_time_limit_preserves_the_reason_for_reset():
    from zoo.atari.envs.atari_wrappers import TimeLimit

    class BoundaryEnv(gymnasium.Env):
        action_space = gymnasium.spaces.Discrete(3)
        observation_space = gymnasium.spaces.Discrete(1)

        def reset(self, **kwargs):
            return 0, {}

        def step(self, action):
            return 0, 1., action == 1, action == 2, {}

    for limit, action, expected_done, expected_truncated in [
        (1, 0, True, True), (1, 1, True, False), (2, 2, True, True), (None, 0, False, False)
    ]:
        env = TimeLimit(GymnasiumToGymWrapper(BoundaryEnv()), max_episode_steps=limit)
        env.reset()
        _, _, done, info = env.step(action)
        assert done is expected_done
        assert info.get('TimeLimit.truncated', False) is expected_truncated
