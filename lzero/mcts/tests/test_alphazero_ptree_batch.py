import pytest
from easydict import EasyDict

from lzero.mcts.ptree.ptree_az import MCTS as AlphaZeroMCTS
from lzero.mcts.ptree.ptree_az_sampled import MCTS as SampledAlphaZeroMCTS


class DummyEnv:

    def __init__(self, name):
        self.name = name


def _make_cfg():
    return EasyDict(
        dict(
            max_moves=10,
            num_simulations=1,
            pb_c_base=1,
            pb_c_init=1,
            root_dirichlet_alpha=0.3,
            root_noise_weight=0.25,
            legal_actions=[0, 1],
            action_space_size=2,
            num_of_sampled_actions=2,
            continuous_action_space=False,
        )
    )


def _check_batch_wrapper(mcts_cls, monkeypatch):
    env0 = DummyEnv('env0')
    env1 = DummyEnv('env1')
    mcts = mcts_cls(_make_cfg(), env0)
    state_configs = [EasyDict(start_player_index=1, init_state='s0'), EasyDict(start_player_index=2, init_state='s1')]
    calls = []

    def fake_get_next_action(self, temperature=1.0, sample=True, **kwargs):
        state_config = kwargs.get('state_config_for_simulate_env_reset', kwargs.get('state_config_for_env_reset'))
        policy_fn = kwargs.get('policy_forward_fn', kwargs.get('policy_value_func'))
        assert self.simulate_env in [env0, env1]
        policy_result = policy_fn(self.simulate_env)
        calls.append((state_config.init_state, self.simulate_env.name, policy_result, temperature, sample))
        return len(calls), [0.0, 1.0]

    monkeypatch.setattr(mcts_cls, 'get_next_action', fake_get_next_action)

    def fake_policy_batch(env_list):
        assert len(env_list) == 1
        return [({'env': env_list[0].name}, 0.0)]

    results = mcts.get_next_actions_batch(state_configs, fake_policy_batch, temperature=0.5, sample=False, env_list=[env0, env1])

    assert results == [(1, [0.0, 1.0]), (2, [0.0, 1.0])]
    assert calls == [
        ('s0', 'env0', ({'env': 'env0'}, 0.0), 0.5, False),
        ('s1', 'env1', ({'env': 'env1'}, 0.0), 0.5, False),
    ]
    assert mcts.simulate_env is env0


@pytest.mark.unittest
def test_alphazero_ptree_get_next_actions_batch(monkeypatch):
    _check_batch_wrapper(AlphaZeroMCTS, monkeypatch)


@pytest.mark.unittest
def test_sampled_alphazero_ptree_get_next_actions_batch(monkeypatch):
    _check_batch_wrapper(SampledAlphaZeroMCTS, monkeypatch)


@pytest.mark.unittest
@pytest.mark.parametrize('config_module', [
    'zoo.board_games.connect4.config.connect4_alphazero_sp_mode_config',
    'zoo.board_games.gomoku.config.gomoku_alphazero_bot_mode_config',
])
def test_python_search_in_alphazero_policy(config_module):
    from copy import deepcopy
    from importlib import import_module

    import numpy as np
    from ding.config import compile_config
    from ding.policy import create_policy
    from ding.utils import ENV_REGISTRY

    preset = import_module(config_module)
    config, create_config = deepcopy(preset.main_config), deepcopy(preset.create_config)
    config.env.update(collector_env_num=2, evaluator_env_num=2, alphazero_mcts_ctree=False)
    config.policy.update(collector_env_num=2, evaluator_env_num=2, cuda=False, device='cpu', mcts_ctree=False)
    config.policy.mcts.num_simulations = 2
    config = compile_config(config, auto=True, create_cfg=create_config, save_cfg=False)
    config.policy.full_cfg = config
    config.policy.create_cfg = create_config
    policy = create_policy(config.policy, enable_field=['collect', 'eval'])
    env_class = ENV_REGISTRY.get(config.env.type)
    envs = [env_class(config.env) for _ in range(2)]
    try:
        obs = {env_id: env.reset() for env_id, env in zip((5, 2), envs)}
        for mode in (policy.collect_mode, policy.eval_mode):
            outputs = mode.forward(obs)
            assert list(outputs) == [5, 2]
            for output, env in zip(outputs.values(), envs):
                assert output['action'] in env.legal_actions
                assert len(output['probs']) == env.action_space.n
                np.testing.assert_allclose(np.sum(output['probs']), 1)
    finally:
        for env in envs:
            env.close()


@pytest.mark.unittest
@pytest.mark.parametrize('mcts_type', [AlphaZeroMCTS, SampledAlphaZeroMCTS])
def test_python_batch_rejects_mismatched_environment_count(mcts_type):
    env = DummyEnv('unchanged')
    search = mcts_type(_make_cfg(), env)
    with pytest.raises(ValueError, match='one simulation environment'):
        search.get_next_actions_batch([EasyDict()], lambda _: None, env_list=[])
    assert search.simulate_env is env
