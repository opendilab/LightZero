import numpy as np
import pytest
import torch
from easydict import EasyDict

from lzero.mcts.ctree.ctree_muzero import mz_tree
from lzero.mcts.tree_search.mcts_ctree import UniZeroMCTSCtree
from lzero.model.unizero_model import UniZeroModel
from lzero.model.unizero_world_models.tests.test_replay_prediction_window import prediction_model


def search_config(width=1, leaf_width=1):
    return EasyDict(dict(model=dict(value_support_range=(-50, 51, 1), reward_support_range=(-50, 51, 1),
                                    categorical_distribution=True),
                         device='cpu', num_simulations=19, discount_factor=.997, deterministic=True,
                         mcts_sibling_batch_size=width, mcts_leaf_batch_size=leaf_width))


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
@pytest.mark.parametrize('option', ['mcts_sibling_batch_size', 'mcts_leaf_batch_size'])
def test_invalid_batch_width(width, option):
    cfg = search_config()
    cfg[option] = width
    with pytest.raises(ValueError, match=option):
        UniZeroMCTSCtree(cfg)


def test_parallel_modes_are_mutually_exclusive():
    with pytest.raises(ValueError, match='Choose either'):
        UniZeroMCTSCtree(search_config(3, 3))


def test_leaf_round_backtracks_and_commits_only_completed_predictions():
    roots = mz_tree.Roots(1, [[0, 1]])
    roots.prepare_no_noise([0.], [[10., 0.]], [-1])
    stats = mz_tree.MinMaxStatsList(1)
    stats.set_delta(.01)
    # Commit the dominant branch, then make PUCT fill it and backtrack.
    batch = mz_tree.LeafBatch(roots, stats, [1], 19652, 1.25, .99, True)
    batch.commit([1], [0.], [0.], [[0., 0.]])
    before = roots.get_distributions()
    batch = mz_tree.LeafBatch(roots, stats, [4], 19652, 1.25, .99, True)
    requests = ([1, 1, 0], [0, 0, 0], [0, 1, 1], [2, 2, 1])
    assert batch.requests() == requests
    assert roots.get_distributions() == before == [[1, 0]]
    assert roots.get_trajectories() == [[0]]
    with pytest.raises(ValueError, match='one prediction'):
        batch.commit([2, 3], [0.] * 3, [0.] * 3, [[0., 0.]] * 3)
    assert roots.get_distributions() == before
    batch.commit([2, 3, 4], [0.] * 3, [2., 3., 5.], [[0., 0.]] * 3)
    assert roots.get_distributions() == [[3, 1]]
    assert roots.get_values()[0] == pytest.approx(.99 ** 2 + .99)
    with pytest.raises(RuntimeError, match='already committed'):
        batch.commit([2, 3, 4], [0.] * 3, [2., 3., 5.], [[0., 0.]] * 3)


def test_pending_visits_redirect_the_next_leaf_to_another_branch():
    roots = mz_tree.Roots(1, [[0, 1]])
    roots.prepare_no_noise([0.], [[0., 0.]], [-1])
    stats = mz_tree.MinMaxStatsList(1)
    root_batch = mz_tree.LeafBatch(roots, stats, [2], 19652, 1.25, .99, True)
    root_batch.commit([1, 2], [0., 0.], [0., 0.], [[0., 0.], [0., 0.]])
    next_batch = mz_tree.LeafBatch(roots, stats, [2], 19652, 1.25, .99, True)
    assert next_batch.requests() == ([1, 2], [0, 0], [0, 0], [2, 2])
    assert roots.get_distributions() == [[1, 1]]


def test_concurrent_leaves_keep_budget_and_discard_a_failed_round(monkeypatch):
    torch.manual_seed(42)
    template = prediction_model(10)
    wm = type(template)(EasyDict(dict(template.config, num_simulations=7)), template.tokenizer).eval()
    wm.rebuild_kv_window_from_tokens = True
    wm.config.replay_context_use_prediction_window = True
    wm.mcts_cache_by_node = wm.reanalyze_phase = True
    model = UniZeroModel.__new__(UniZeroModel)
    torch.nn.Module.__init__(model)
    model.world_model = wm
    # Equal root latents, different histories and asymmetric legal actions.
    latents = torch.randn(1, 1, wm.embed_dim).repeat(2, 1, 1)
    contexts = [latents[0], torch.cat((torch.randn(8, wm.embed_dim), latents[1]))]
    legal = [[3], [5, 0, 2]]
    cfg = search_config(leaf_width=3)
    cfg.num_simulations = 7
    search = UniZeroMCTSCtree(cfg)
    predict = wm.predict_mcts_edges

    def fail_on_second_group(history, actions):
        if history.size(1) > 1:
            raise RuntimeError('failed inference')
        return predict(history, actions)

    with torch.no_grad():
        priors = wm.seed_reanalysis_root_caches(latents.numpy(), contexts)
        roots = search.roots(2, legal)
        roots.prepare_no_noise([0.] * 2, priors, [-1] * 2)
        with monkeypatch.context() as patch:
            patch.setattr(wm, 'predict_mcts_edges', fail_on_second_group)
            with pytest.raises(RuntimeError, match='failed inference'):
                search.search(roots, model, latents.numpy(), [-1] * 2)
        assert roots.get_distributions() == [[0], [0, 0, 0]]
        assert roots.get_trajectories() == [[], []]
        children = search.search(roots, model, latents.numpy(), [-1] * 2)
        distributions = roots.get_distributions()
        assert list(map(sum, distributions)) == [7, 7]
        assert set(children[0]) == {3}
        assert set(children[1]) == {a for a, n in zip(legal[1], distributions[1]) if n}
        assert np.isfinite(roots.get_values()).all()
        stats = search.last_search_batch_stats
        assert stats['selection_rounds'] < 7
        assert stats['edges_evaluated'] == stats['visits'] == 14
        assert stats.get('inference_batches_of_3', 0) or stats.get('inference_batches_of_4', 0)

        reference = search.roots(2, legal)
        reference.prepare_no_noise([0.] * 2, priors, [-1] * 2)
        search.search(reference, model, latents.numpy(), [-1] * 2)
        assert reference.get_distributions() == distributions
        for players, task_id, message in [
            ([1, 2], None, 'single-player'), ([-1, -1], 0, 'single-task')
        ]:
            with pytest.raises(ValueError, match=message):
                search.search(reference, model, latents.numpy(), players, task_id=task_id)
