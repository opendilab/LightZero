import numpy as np
import pytest
from easydict import EasyDict

from lzero.mcts.buffer.game_buffer_rezero_ez import ReZeroEZGameBuffer
from lzero.mcts.buffer.game_buffer_rezero_mz import ReZeroMZGameBuffer


@pytest.mark.parametrize('buffer_type', [ReZeroMZGameBuffer, ReZeroEZGameBuffer])
@pytest.mark.parametrize('search_visits', [[3, 1], [0, 0], None])
def test_varied_policy_remains_compact_after_reanalysis(buffer_type, search_visits):
    replay = buffer_type.__new__(buffer_type)
    replay._cfg = EasyDict(
        action_type='varied_action_space', num_unroll_steps=1,
        model=dict(action_space_size=5, continuous_action_space=False),
    )
    visits = [[[0.25, 0.75]]]
    values = [[0.0]]
    reanalyzed = replay._update_reanalyzed_policy_targets(
        [0], visits, values, [1, 0], [search_visits, None], [2.0, 0.0], [[1, 3], list(range(5))], 1,
    )
    fresh = search_visits is not None and sum(search_visits) > 0
    expected = [0.75, 0.25] if fresh else [0.25, 0.75]
    assert visits[0][0] == expected
    assert values[0][0] == (2.0 if fresh else 0.0)
    expected_targets = [[0, expected[0], 0, expected[1], 0], [0] * 5]
    np.testing.assert_allclose(reanalyzed[0], expected_targets)

    masks = [[np.array([0, 1, 0, 1, 0], dtype=np.int8)]]
    cached = replay._compute_target_policy_non_reanalyzed(([0], visits, [1], masks, [[-1]]), 5)
    np.testing.assert_allclose(cached[0], expected_targets)
