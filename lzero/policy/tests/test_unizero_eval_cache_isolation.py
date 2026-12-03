"""Tests that asynchronous UniZero eval resets preserve other env histories."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from easydict import EasyDict

from lzero.policy.unizero import (
    UniZeroPolicy,
    _augment_contextual_replay,
    augment_unizero_observation_sequence,
    resolve_eval_cache_env_offset,
)


@pytest.mark.parametrize('setting,expected', [(None, True), (True, True), (False, False)])
def test_eval_tree_ties_support_legacy_compiled_configs_and_explicit_override(setting, expected):
    policy = object.__new__(UniZeroPolicy)
    policy._cfg = EasyDict(
        model=dict(model_type='conv', observation_shape=(3, 64, 64),
                   value_support_range=(-5, 6, 1), reward_support_range=(-5, 6, 1),
                   categorical_distribution=True, analysis_sim_norm=False),
        eval_num_simulations=50, collector_env_num=8, evaluator_env_num=3, device='cpu', mcts_ctree=True,
    )
    if setting is not None:
        policy._cfg.eval_mcts_deterministic = setting
    policy._model = SimpleNamespace(world_model=SimpleNamespace(env_num=8))
    policy._init_eval()
    assert policy.pad_token_id == -1
    assert policy._mcts_eval._cfg.deterministic is expected
    assert policy._mcts_eval._cfg.num_simulations == 50


class _FakeCacheManager:

    def __init__(self, root_pools):
        self.init_pools = root_pools
        self.recur_clear_count = 0

    def clear_recur_cache(self):
        self.recur_clear_count += 1


class _FakeWorldModel:

    def __init__(self, *, exact_reset=False, raw_rebuild=False):
        self.exact_kv_window_reset = exact_reset
        self.rebuild_kv_window_from_tokens = raw_rebuild
        self.precompute_count = 0
        self.clear_count = 0

    def precompute_pos_emb_diff_kv(self):
        self.precompute_count += 1

    def clear_caches(self):
        self.clear_count += 1


@pytest.mark.unittest
@pytest.mark.parametrize('use_new_cache_manager', [False, True])
def test_finished_eval_env_does_not_clear_other_root_caches(use_new_cache_manager):
    policy = object.__new__(UniZeroPolicy)
    policy._cfg = SimpleNamespace(
        model=SimpleNamespace(observation_shape=(3, 4, 4), analysis_sim_norm=False),
        evaluator_env_num=3,
        device='cpu',
        empty_cuda_cache_on_cache_reset=False,
        kv_cache_clear_interval=2000,
    )
    policy.pad_token_id = 0
    policy.last_batch_obs_eval = None
    policy.last_batch_action_eval = [-1, -1, -1]

    root_pools = [
        {'env0-history': object()},
        {'env1-history': object()},
        {'env2-history': object()},
    ]
    world_model = SimpleNamespace(
        use_new_cache_manager=use_new_cache_manager, env_num=3, keys_values_wm_list=[object()]
    )
    if use_new_cache_manager:
        world_model.kv_cache_manager = _FakeCacheManager(root_pools)
    else:
        world_model.past_kv_cache_init_infer_envs = root_pools
        world_model.past_kv_cache_recurrent_infer = {'mcts-scratch': object()}
    policy._eval_model = SimpleNamespace(world_model=world_model)

    policy._reset_eval(env_id=[1], current_steps=None, reset_init_data=False)

    assert list(root_pools[0]) == ['env0-history']
    assert root_pools[1] == {}
    assert list(root_pools[2]) == ['env2-history']
    if use_new_cache_manager:
        assert world_model.kv_cache_manager.recur_clear_count == 1
    else:
        assert world_model.past_kv_cache_recurrent_infer == {}
    assert world_model.keys_values_wm_list == []


@pytest.mark.unittest
def test_interval_clear_is_per_environment():
    assert UniZeroPolicy._interval_env_ids(2, 2000, 8, 2000) == [2]
    assert UniZeroPolicy._interval_env_ids([1, 3], [1999, 2000], 8, 2000) == [3]
    assert UniZeroPolicy._interval_env_ids(2, 0, 8, 2000) == []


@pytest.mark.unittest
def test_eval_cache_namespace_is_offset_when_enabled():
    assert resolve_eval_cache_env_offset(11, 8, 3, True) == 8
    assert resolve_eval_cache_env_offset(8, 8, 3, False) == 0


@pytest.mark.unittest
def test_eval_cache_namespace_rejects_undersized_world_model_pool():
    with pytest.raises(ValueError, match='world_model.env_num'):
        resolve_eval_cache_env_offset(8, 8, 3, True)


@pytest.mark.unittest
def test_sequence_augmentation_uses_one_transform_for_root_and_targets():
    class _Transform:

        def __init__(self):
            self.inputs = []

        def transform(self, value):
            self.inputs.append(value.clone())
            channel_offset = torch.arange(value.shape[1], dtype=value.dtype).view(1, -1, 1, 1)
            return value + channel_offset

    transform = _Transform()
    root = torch.zeros(2, 3, 2, 2)
    targets = torch.ones(2, 6, 2, 2)
    augmented_root, augmented_targets = augment_unizero_observation_sequence(
        transform, root, targets
    )

    assert len(transform.inputs) == 1
    assert transform.inputs[0].shape == (2, 9, 2, 2)
    assert torch.equal(augmented_root[:, 0], torch.zeros(2, 2, 2))
    assert torch.equal(augmented_targets[:, 0], torch.full((2, 2, 2), 4.0))


def test_contextual_augmentation_keeps_the_ragged_history_in_the_same_crop():
    image_transforms = SimpleNamespace(transform=lambda value: value + torch.arange(3).view(-1, 1, 1, 1))
    roots = torch.zeros(3, 3, 2, 2)
    targets = torch.ones(3, 6, 2, 2)
    frames = np.stack([np.full((3, 2, 2), value, dtype=np.float32) for value in (10, 20, 30)])
    actions, lengths = np.array([1, 3, 2]), np.array([2, 0, 1])

    result, next_obs, (history, previous_actions, prefix_lengths) = _augment_contextual_replay(
        image_transforms, roots, targets, (frames, actions, lengths)
    )

    torch.testing.assert_close(result[:, 0, 0, 0], torch.tensor([0., 1., 2.]))
    torch.testing.assert_close(next_obs[:, 0, 0, 0], torch.tensor([1., 2., 3.]))
    torch.testing.assert_close(history[:, 0, 0, 0], torch.tensor([10., 20., 32.]))
    np.testing.assert_array_equal(previous_actions, actions)
    np.testing.assert_array_equal(prefix_lengths, lengths)


@pytest.mark.unittest
def test_loss_weight_override_recomputes_scalar_objective():
    from lzero.model.unizero_world_models.utils import LossWithIntermediateLosses

    losses = LossWithIntermediateLosses(
        loss_obs=torch.tensor(2.0),
        loss_rewards=torch.tensor(3.0),
        loss_value=torch.tensor(4.0),
        loss_policy=torch.tensor(5.0),
    )
    losses.set_loss_weights(
        obs_loss_weight=1.0,
        reward_loss_weight=2.0,
        value_loss_weight=3.0,
        policy_loss_weight=4.0,
    )
    assert losses.loss_total.item() == pytest.approx(40.0)


@pytest.mark.unittest
@pytest.mark.parametrize(
    'exact_reset,raw_rebuild,expected_precompute',
    [(False, False, 1), (True, False, 0), (False, True, 0)],
)
def test_learning_cache_reset_only_precomputes_legacy_position_differences(
    exact_reset, raw_rebuild, expected_precompute
):
    policy = object.__new__(UniZeroPolicy)
    policy._cfg = SimpleNamespace(
        model=SimpleNamespace(
            world_model_cfg=SimpleNamespace(rotary_emb=False), analysis_sim_norm=False
        ),
        empty_cuda_cache_on_cache_reset=False,
    )
    world_model = _FakeWorldModel(exact_reset=exact_reset, raw_rebuild=raw_rebuild)
    shared_model = SimpleNamespace(world_model=world_model)
    policy._learn_model = shared_model
    policy._collect_model = shared_model
    policy._eval_model = shared_model
    policy._target_model = shared_model

    policy.recompute_pos_emb_diff_and_clear_cache()

    assert world_model.precompute_count == expected_precompute
    assert world_model.clear_count == 1


@pytest.mark.unittest
def test_open_loop_diagnostics_are_registered_for_logging():
    policy = object.__new__(UniZeroPolicy)
    policy.use_head_clip = False
    policy._cfg = SimpleNamespace(model=SimpleNamespace(analysis_sim_norm=False))

    monitored = set(policy._monitor_vars_learn())

    assert {
        'analysis/open_loop_latent_mse_mean',
        'analysis/rolling_teacher_latent_mse_mean',
        'analysis/teacher_forced_latent_mse_mean',
        'analysis/rolling_context_ratio',
        'analysis/open_loop_exposure_ratio',
        'analysis/open_loop_total_ratio',
    } <= monitored


def test_monitor_only_reports_metrics_observed_in_learning():
    policy = object.__new__(UniZeroPolicy)
    policy.use_head_clip = False
    policy._cfg = SimpleNamespace(model=SimpleNamespace(analysis_sim_norm=False), log_metric=True, tb_log_all=True)
    declared = policy._monitor_vars_learn()
    assert 'eval/mean_return' in declared and 'loss/total' in declared
    policy._observed_learn_metric_names = {'loss/total', 'grad_norm'}
    assert set(policy._monitor_vars_learn()) == {'loss/total', 'grad_norm'}


def test_monitor_registers_explicitly_requested_measured_metrics():
    policy = object.__new__(UniZeroPolicy)
    policy.use_head_clip = False
    policy._cfg = SimpleNamespace(model=SimpleNamespace(analysis_sim_norm=False), log_metric=True,
                                 tb_log_all=False, tb_metric_filter={'loss/obs': True, 'schedule/policy_label_eps': True})
    assert set(policy._monitor_vars_learn()) == {'loss/obs', 'schedule/policy_label_eps'}
    policy._observed_learn_metric_names = {'loss/obs'}
    assert policy._monitor_vars_learn() == ['loss/obs']
