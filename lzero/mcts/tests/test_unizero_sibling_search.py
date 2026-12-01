import numpy as np
import pytest
import torch
from easydict import EasyDict

from lzero.mcts.tree_search.mcts_ctree import UniZeroMCTSCtree
from lzero.model.unizero_model import UniZeroModel
from lzero.model.unizero_world_models.tests.test_replay_prediction_window import prediction_model


def search_config(width):
    return EasyDict(dict(model=dict(value_support_range=(-50, 51, 1), reward_support_range=(-50, 51, 1),
                                    categorical_distribution=True),
                         device='cpu', num_simulations=19, discount_factor=.997, deterministic=True,
                         mcts_sibling_batch_size=width))


@pytest.mark.parametrize('width', [2, 6])
def test_sibling_inference_preserves_serial_puct(width):
    torch.manual_seed(42)
    template = prediction_model(10)
    wm = type(template)(EasyDict(dict(template.config, num_simulations=19)), template.tokenizer).eval()
    wm.rebuild_kv_window_from_tokens = True
    wm.config.replay_context_use_prediction_window = True
    wm.mcts_cache_by_node = wm.reanalyze_phase = True
    model = UniZeroModel.__new__(UniZeroModel)
    torch.nn.Module.__init__(model)
    model.world_model = wm
    # Two equal latents reached via different histories, including a saturated window.
    latents = torch.randn(1, 1, wm.embed_dim).repeat(2, 1, 1)
    contexts = [latents[0], torch.cat((torch.randn(8, wm.embed_dim), latents[1]))]
    legal = [[3], [5, 0, 2]]
    results = []
    with torch.no_grad():
        for batch_size in (1, width):
            priors = wm.seed_reanalysis_root_caches(latents.numpy(), contexts)
            mcts = UniZeroMCTSCtree(search_config(batch_size))
            roots = mcts.roots(2, legal)
            roots.prepare_no_noise([0.] * 2, priors, [-1] * 2)
            children = mcts.search(roots, model, latents.numpy(), [-1] * 2, [0, 21])
            results.append((roots.get_distributions(), roots.get_values(), children, mcts.last_search_depth_mean))
    assert mcts.last_sibling_search_stats['visits'] == 38
    assert mcts.last_sibling_search_stats['prefetch_hits'] > 0
    serial, parallel = results
    assert serial[0] == parallel[0]
    assert list(map(sum, parallel[0])) == [19, 19]
    np.testing.assert_allclose(serial[1], parallel[1], atol=2e-4)
    assert serial[3] == parallel[3]
    for root in range(2):
        assert serial[2][root].keys() == parallel[2][root].keys()
        for action, latent in serial[2][root].items():
            np.testing.assert_allclose(latent, parallel[2][root][action], atol=2e-5)
    assert wm.reanalysis_root_seed_hit_count == 4


@pytest.mark.parametrize('width', [0, -1, 1.5, True])
def test_invalid_sibling_batch_width(width):
    with pytest.raises(ValueError, match='mcts_sibling_batch_size'):
        UniZeroMCTSCtree(search_config(width))
