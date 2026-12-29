from copy import deepcopy

import pytest
import torch


@pytest.mark.unittest
@pytest.mark.parametrize('logit_gap', [1., 120.])
def test_gumbel_muzero_policy_loss_is_finite(tmp_path, monkeypatch, logit_gap):
    """
    Overview:
        Run one learner update of Gumbel MuZero with a given gap between the largest and the smallest policy logit.
        With a gap of 120 the smallest action probability underflows to 0 in float32. The policy loss, the policy
        entropy and the updated parameters must still be finite.
    """
    from lzero.entry import train_muzero
    from lzero.model.muzero_model import MuZeroModel
    from lzero.policy.gumbel_muzero import GumbelMuZeroPolicy
    from zoo.board_games.tictactoe.config.tictactoe_gumbel_muzero_bot_mode_config import main_config, create_config

    monkeypatch.chdir(tmp_path)
    torch.manual_seed(0)
    cfg, create = deepcopy(main_config), deepcopy(create_config)
    cfg.exp_name = 'gumbel-muzero-policy-loss'
    cfg.env.update(collector_env_num=2, evaluator_env_num=1, n_evaluator_episode=1)
    cfg.policy.update(
        cuda=False, collector_env_num=2, evaluator_env_num=1, n_episode=2, batch_size=4, num_simulations=3,
        update_per_collect=1
    )
    create.env_manager.type = 'base'

    model = MuZeroModel(**cfg.policy.model)
    logs = []
    forward_learn = GumbelMuZeroPolicy._forward_learn

    def forward_learn_with_logit_gap(self, data):
        # The last layer of the policy head is initialized to zero, so its bias alone sets the policy logits.
        bias = model.prediction_network.fc_policy[-1].bias
        with torch.no_grad():
            bias.copy_(torch.linspace(0., logit_gap, bias.numel()))
        logs.append(forward_learn(self, data))
        return logs[-1]

    monkeypatch.setattr(GumbelMuZeroPolicy, '_forward_learn', forward_learn_with_logit_gap)
    train_muzero([cfg, create], seed=0, model=model, max_train_iter=1, max_env_step=100)

    assert len(logs) > 0
    for log in logs:
        assert torch.isfinite(torch.tensor([log['policy_loss'], log['policy_entropy'], log['total_loss']])).all()
        # The logged value is the sum of the entropies of the first step and the unroll steps.
        assert log['policy_entropy'] >= 0
    assert all(torch.isfinite(value).all() for value in model.parameters())
