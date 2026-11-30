from types import SimpleNamespace

import pytest

from lzero.worker.muzero_segment_collector import MuZeroSegmentCollector


@pytest.mark.unittest
def test_stash_inflight_segments_preserves_every_nonempty_env():
    collector = object.__new__(MuZeroSegmentCollector)
    collector._end_flag = True
    collector.last_game_segments = [None, None, None]
    collector.last_game_priorities = [None, None, None]
    collector.dones = [False, False, False]
    collector._compute_priorities = lambda env_id, *_: f'priority-{env_id}'

    segments = [
        SimpleNamespace(action_segment=[1, 2, 3]),
        SimpleNamespace(action_segment=[]),
        SimpleNamespace(action_segment=[4, 5]),
    ]
    pred_values = [[1., 2., 3.], [], [4., 5.]]
    search_values = [[1., 2., 3.], [], [4., 5.]]

    count = collector._stash_inflight_segments(segments, pred_values, search_values)

    assert count == 5
    assert collector.last_game_segments == [segments[0], None, segments[2]]
    assert collector.last_game_priorities == ['priority-0', None, 'priority-2']
    assert pred_values == [[], [], []]
    assert search_values == [[], [], []]


@pytest.mark.parametrize('following,is_terminal,expected_tail,expected_done', [
    (0, True, True, True),    # The final action exactly filled the previous segment.
    (2, True, True, False),   # All remaining transitions through termination fit.
    (8, True, False, False),  # Only the beginning of the successor was copied.
    (2, False, False, False), # Incomplete continuation or time truncation.
])
def test_padding_keeps_episode_count_separate_from_td_boundary(following, is_terminal, expected_tail, expected_done):
    from unittest.mock import Mock
    collector = object.__new__(MuZeroSegmentCollector)
    collector._end_flag = True
    collector.game_segment_pool = []
    collector.unroll_plus_td_steps = 5
    collector.policy_config = SimpleNamespace(model=SimpleNamespace(frame_stack_num=1), game_segment_length=20,
        num_unroll_steps=3, td_steps=2, gumbel_algo=False, use_ture_chance_label_in_chance_encoder=False)
    previous = SimpleNamespace(action_segment=list(range(20)), pad_over=Mock(), game_segment_to_array=Mock(),
                               replay_tail_terminal=(following == 0 and is_terminal))
    suffix = list(range(following))
    current = SimpleNamespace(action_segment=suffix, obs_segment=[0, *suffix], reward_segment=suffix,
                              root_value_segment=suffix, child_visit_segment=suffix, replay_tail_terminal=is_terminal)
    collector.pad_and_save_last_trajectory(0,[previous],[None],[current],[is_terminal])
    saved, _, done = collector.game_segment_pool[0]
    assert saved.valid_transition_count == 20
    assert saved.replay_tail_terminal is expected_tail and done is expected_done
