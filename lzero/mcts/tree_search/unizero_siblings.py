"""Batched sibling predictions for single-task UniZero's discrete, exact-window model."""

from collections import defaultdict

import numpy as np
import torch

from lzero.mcts.ctree.ctree_muzero import mz_tree


class SiblingInference:
    """Cache speculative predictions by tree edge for the lifetime of one search."""

    def __init__(self, model, roots, reward_transform, value_transform):
        self.prefetch_hits = 0
        self.batches = 0
        self.edges_evaluated = 0
        self.model = model
        self.reward_transform = reward_transform
        self.value_transform = value_transform
        self.contexts = {(0, i): history for i, history in enumerate(model.mcts_root_token_contexts(roots))}
        self.predictions = {}

    def search(self, roots, cfg, players):
        """Advance each tree through cache hits before batching its next inference miss."""
        stats = mz_tree.MinMaxStatsList(roots.num)
        stats.set_delta(cfg.value_delta_max)
        children = {root: {} for root in range(roots.num)}
        depths = [0] * roots.num

        def simulate(root):
            for visit in range(cfg.num_simulations):
                result = mz_tree.ResultsWrapper(1, root_offset=root)
                expansions, rows, actions, to_play = mz_tree.batch_traverse(
                    roots, cfg.pb_c_base, cfg.pb_c_init, cfg.discount_factor, stats, result,
                    [players[root]], cfg.deterministic
                )
                parent = (expansions[0], rows[0])
                action = actions[0]
                if (parent, action) not in self.predictions:
                    width = min(cfg.mcts_sibling_batch_size, cfg.num_simulations - visit)
                    yield parent, result.sibling_actions(width)[0]
                else:
                    self.prefetch_hits += 1
                latent, raw, reward, value, policy = self.predictions.pop((parent, action))
                self.contexts[visit + 1, root] = raw
                depth = result.get_search_len()[0]
                if depth == 1:
                    children[root][action] = latent
                depths[root] += depth
                mz_tree.batch_backpropagate(visit + 1, cfg.discount_factor, [reward], [value],
                                            [policy], stats, result, to_play)

        searches = [simulate(root) for root in range(roots.num)]
        while True:
            by_length = defaultdict(list)
            for search in searches:
                request = next(search, None)
                if request is not None:
                    parent, actions = request
                    edges = by_length[self.contexts[parent].shape[0]]
                    edges.extend((parent, action) for action in actions if (parent, action) not in self.predictions)
            if not by_length:
                break
            for edges in by_length.values():
                self._predict(edges)
        return children, [depth / max(1, cfg.num_simulations) for depth in depths]

    def _predict(self, edges):
        self.batches += 1
        self.edges_evaluated += len(edges)
        model = self.model
        contexts = torch.stack([self.contexts[parent] for parent, _ in edges])
        actions = torch.tensor([action for _, action in edges], device=model.device)
        rewards, states, policies, values, raw = model.predict_mcts_edges(contexts, actions)
        packed = torch.cat((self.reward_transform(rewards).reshape(-1, 1),
                            self.value_transform(values).reshape(-1, 1), policies, states), dim=1)
        outputs = packed.detach().cpu().numpy()
        for i, edge in enumerate(edges):
            reward, value = outputs[i, :2]
            policy = outputs[i, 2:2 + policies.size(1)].tolist()
            child = outputs[i, 2 + policies.size(1):][np.newaxis, :]
            self.predictions[edge] = child, raw[i], float(reward), float(value), policy
