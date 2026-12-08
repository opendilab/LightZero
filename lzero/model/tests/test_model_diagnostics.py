from copy import deepcopy

import numpy as np
import pytest
import torch
from torch import nn

from lzero.model.utils import calculate_dormant_ratio, calculate_effective_rank, capture_dormant_ratio


def test_diagnostics_preserve_mixed_training_modes():
    model = nn.Sequential(nn.Linear(3, 3), nn.BatchNorm1d(3)).train()
    model[1].eval()
    inputs = torch.randn(5, 3)

    assert np.isfinite(calculate_effective_rank(model, inputs, '0'))
    assert 0.0 <= calculate_dormant_ratio(model, inputs)['global'] <= 100.0
    assert model.training and model[0].training and not model[1].training
    assert not model[0]._forward_hooks


def test_diagnostics_remove_hooks_after_a_failed_forward():
    model = nn.Sequential(nn.Linear(3, 3)).train()
    inputs = torch.randn(5, 4)

    with pytest.raises(RuntimeError):
        calculate_dormant_ratio(model, inputs)
    with pytest.raises(RuntimeError):
        calculate_effective_rank(model, inputs, '0')
    assert model.training and model[0].training
    assert not model[0]._forward_hooks


def test_dormant_ratio_captures_the_training_forward():
    model = nn.Linear(2, 2, bias=False).train()
    with torch.no_grad():
        model.weight.copy_(torch.eye(2))
    with capture_dormant_ratio(model) as ratios:
        output = model(torch.tensor([[0.0, 1.0]]))
    output.sum().backward()

    assert ratios == {'model': 50.0, 'global': 50.0}
    assert model.training
    assert model.weight.grad is not None
    assert not model._forward_hooks


def test_unizero_learns_with_rank_and_dormancy_diagnostics(tmp_path, monkeypatch):
    from lzero.entry import train_unizero
    from zoo.classic_control.cartpole.config.cartpole_unizero_config import main_config, create_config

    cfg, create = deepcopy(main_config), deepcopy(create_config)
    cfg.exp_name = 'cartpole-diagnostics'
    cfg.env.update(collector_env_num=2, evaluator_env_num=1, n_evaluator_episode=1, stop_value=float('inf'))
    cfg.policy.update(
        cuda=False, collector_env_num=2, evaluator_env_num=1, n_episode=2,
        batch_size=4, game_segment_length=8, num_unroll_steps=3, td_steps=3,
        num_simulations=3, update_per_collect=1, replay_buffer_size=1000,
        train_start_after_envsteps=0, reanalyze_ratio=0, use_wandb=False,
    )
    cfg.policy.model.world_model_cfg.update(
        device='cpu', env_num=2, collector_env_num=2, evaluator_env_num=1,
        analysis_dormant_ratio_weight_rank=True, final_norm_option_in_encoder='SimNorm',
    )
    create.env_manager.type = 'base'
    monkeypatch.chdir(tmp_path)

    policy = train_unizero([cfg, create], seed=0, max_train_iter=1, max_env_step=500)
    assert policy._learn_model.world_model.training
    for metric in ('dormant_ratio_encoder', 'dormant_ratio_transformer', 'dormant_ratio_head'):
        assert 0.0 <= policy.intermediate_losses[metric] <= 100.0
    assert policy.intermediate_losses['e_rank_last_linear'] >= 1.0
    assert policy.intermediate_losses['e_rank_sim_norm'] >= 1.0
