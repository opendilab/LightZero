"""Batched edge inference for UniZero's sibling prefetch and concurrent leaf search."""

from collections import Counter, defaultdict

import numpy as np
import torch

from lzero.mcts.ctree.ctree_muzero import mz_tree


class BatchedUniZeroSearch:
    """Cache batched predictions by tree edge for the lifetime of one search."""

    def __init__(self, model, roots, reward_transform, value_transform):
        self.prefetch_hits = 0
        self.batches = 0
        self.edges_evaluated = 0
        self.selection_rounds = 0
        self.inference_batch_sizes = Counter()
        self.model = model
        self.reward_transform = reward_transform
        self.value_transform = value_transform
        self.contexts = {(0, i): history for i, history in enumerate(model.mcts_root_token_contexts(roots))}
        self.predictions = {}

    def search_siblings(self, roots, cfg, players):
        """Advance each tree through cache hits before batching its next inference miss."""
        stats = mz_tree.MinMaxStatsList(roots.num)
        stats.set_delta(cfg.value_delta_max)
        children = {root: {} for root in range(roots.num)}
        depths = [0] * roots.num

        def search_root(root):
            for visit in range(cfg.num_simulations):
                result = mz_tree.ResultsWrapper(1, root_offset=root)
                expansions, rows, actions, to_play = mz_tree.batch_traverse(
                    roots, cfg.pb_c_base, cfg.pb_c_init, cfg.discount_factor, stats, result,
                    [players[root]], cfg.deterministic
                )
                parent = (expansions[0], rows[0])
                action = actions[0]
                edge = (parent, action)
                if edge in self.predictions:
                    self.prefetch_hits += 1
                else:
                    width = min(cfg.mcts_sibling_batch_size, cfg.num_simulations - visit)
                    yield parent, result.sibling_actions(width)[0]
                latent, history, reward, value, policy = self.predictions.pop(edge)
                self.contexts[visit + 1, root] = history
                depth = result.get_search_len()[0]
                if depth == 1:
                    children[root][action] = latent
                depths[root] += depth
                mz_tree.batch_backpropagate(visit + 1, cfg.discount_factor, [reward], [value],
                                            [policy], stats, result, to_play)

        searches = [search_root(root) for root in range(roots.num)]
        while True:
            edges = []
            for search in searches:
                request = next(search, None)
                if request is not None:
                    parent, actions = request
                    edges.extend((parent, action) for action in actions if (parent, action) not in self.predictions)
            if not edges:
                break
            self._predict_round(edges)
        return children, [depth / max(1, cfg.num_simulations) for depth in depths]

    def search_leaves(self, roots, cfg):
        """Predict distinct, pending-aware PUCT leaves before committing a round."""
        if not hasattr(mz_tree, 'LeafBatch'):
            raise RuntimeError('Rebuild the Cython extensions to enable mcts_leaf_batch_size.')
        stats = mz_tree.MinMaxStatsList(roots.num)
        stats.set_delta(cfg.value_delta_max)
        children = {root: {} for root in range(roots.num)}
        visits = [0] * roots.num
        depths = [0] * roots.num
        limits = [min(cfg.mcts_leaf_batch_size, cfg.num_simulations)] * roots.num
        while any(limits):
            batch = mz_tree.LeafBatch(
                roots, stats, limits, cfg.pb_c_base, cfg.pb_c_init, cfg.discount_factor, cfg.deterministic
            )
            parent_indices, root_indices, actions, search_depths = batch.requests()
            if not root_indices:
                raise RuntimeError('Concurrent PUCT found no leaves before reaching its visit budget.')
            edges = [((parent, root), action) for parent, root, action in zip(parent_indices, root_indices, actions)]
            self._predict_round(edges)

            indices, rewards, values, policies = [], [], [], []
            for edge, depth in zip(edges, search_depths):
                (_, root), action = edge
                latent, history, reward, value, policy = self.predictions.pop(edge)
                visits[root] += 1
                self.contexts[visits[root], root] = history
                if depth == 1:
                    children[root][action] = latent
                depths[root] += depth
                indices.append(visits[root])
                rewards.append(reward)
                values.append(value)
                policies.append(policy)
            batch.commit(indices, rewards, values, policies)
            limits = [min(cfg.mcts_leaf_batch_size, cfg.num_simulations - visit) for visit in visits]
        return children, [depth / max(1, cfg.num_simulations) for depth in depths]

    def _predict_round(self, edges):
        """Batch the current edge requests by parent history length."""
        self.selection_rounds += 1
        by_length = defaultdict(list)
        for edge in edges:
            parent, _ = edge
            by_length[self.contexts[parent].shape[0]].append(edge)
        for batch in by_length.values():
            self._predict_batch(batch)

    def _predict_batch(self, edges):
        self.batches += 1
        self.edges_evaluated += len(edges)
        self.inference_batch_sizes[len(edges)] += 1
        model = self.model
        contexts = torch.stack([self.contexts[parent] for parent, _ in edges])
        actions = torch.tensor([action for _, action in edges], device=model.device)
        rewards, latents, policies, values, child_contexts = model.predict_mcts_edges(contexts, actions)
        packed = torch.cat((self.reward_transform(rewards).reshape(-1, 1),
                            self.value_transform(values).reshape(-1, 1), policies, latents), dim=1)
        outputs = packed.detach().cpu().numpy()
        for i, edge in enumerate(edges):
            reward, value = outputs[i, :2]
            policy = outputs[i, 2:2 + policies.size(1)].tolist()
            child = outputs[i, 2 + policies.size(1):][np.newaxis, :]
            self.predictions[edge] = child, child_contexts[i], float(reward), float(value), policy
