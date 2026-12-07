from types import SimpleNamespace

import numpy as np
import pytest
import torch
from easydict import EasyDict

from lzero.mcts.buffer import game_buffer_unizero
from lzero.mcts.buffer.game_buffer_unizero import UniZeroGameBuffer
from lzero.mcts.buffer.game_segment import GameSegment


@pytest.mark.parametrize('owned,stored,terminal,done,roots,has_last_obs', [
    (5, 10, False, False, 5, True),  # Real lookahead across a storage boundary.
    (5, 6, False, False, 5, True),   # Only one future transition was delivered.
    (5, 6, True, False, 5, True),    # The short successor ended the episode.
    (5, 5, True, True, 5, True),     # Last action of a life/game is a real root.
    (5, 5, False, True, 4, True),    # Time limit: the unknown continuation is censored.
    (5, 5, False, True, 3, False),  # Missing last frame precludes its bootstrap.
])
def test_sampled_roots_and_td_targets(monkeypatch, owned, stored, terminal, done, roots, has_last_obs):
    cfg = EasyDict(dict(device='cpu', env_type='not_board_games', action_type='fixed_action_space',
        replay_buffer_size=100, batch_size=4, priority_prob_alpha=.6, priority_prob_beta=.4,
        use_priority=False, reanalyze_outdated=False, game_segment_length=20, num_unroll_steps=3,
        td_steps=2, discount_factor=.5, replay_boundary_targets=True, learner_replay_context=True, learner_transition_context=True, gray_scale=False,
        transform2string=False, sampled_algo=False, gumbel_algo=False, use_ture_chance_label_in_chance_encoder=False,
        model=dict(world_model_cfg=dict(context_length=6), model_type='mlp', frame_stack_num=1, action_space_size=2, observation_shape=(1,),
                   value_support_range=(-10, 11, 1), reward_support_range=(-10, 11, 1))))
    buf = UniZeroGameBuffer(cfg)
    segment = GameSegment(2, 20, cfg)
    segment.reset([np.array([0.], dtype=np.float32)])
    for t in range(stored):
        segment.append(0, np.array([t + 1.], dtype=np.float32), float(t + 1), np.ones(2), -1, t)
        segment.store_search_stats([1, 0], 0.)
    if not has_last_obs:
        segment.obs_segment.pop()
    segment.valid_transition_count = owned
    segment.replay_tail_terminal = terminal
    segment.game_segment_to_array()
    meta = dict(done=done, unroll_plus_td_steps=5, priorities=None)
    buf.push_game_segments(([segment], [meta]))
    assert buf.get_num_of_sampleable_transitions() == roots
    context, _, _, batch = buf._make_batch(roots, 0.)
    assert sorted(batch[4].tolist()) == list(range(roots))
    # A distinct value for each state catches a shifted or zeroed bootstrap.
    def inference(obs, *args, **kwargs):
        return SimpleNamespace(latent_state=obs, value=10. + obs[:, :1])
    monkeypatch.setattr(game_buffer_unizero, 'inverse_scalar_transform', lambda x, support: x)
    rewards, values = buf._compute_target_reward_value(context, SimpleNamespace(initial_inference=inference),
                                                        batch[2], batch[7])
    for r, start in enumerate(batch[4]):
        for offset in range(cfg.num_unroll_steps):
            t = start + offset
            assert bool(batch[3][r, offset]) == (t < roots)
            assert bool(batch[9][r, offset]) == (t < min(owned, stored - int(not has_last_obs)))
            if t >= roots:
                continue
            expected = sum(.5**k * (t+k+1) for k in range(2) if t+k < stored)
            if t + 2 < stored or (t + 2 == stored and not terminal and has_last_obs):
                expected += .25 * (10 + t + 2)
            assert rewards[r,offset] == t + 1
            assert values[r,offset] == pytest.approx(expected)
