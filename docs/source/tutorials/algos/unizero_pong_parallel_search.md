# Parallel Tree Search in UniZero with Atari Pong

[简体中文](unizero_pong_parallel_search_zh.md)

## Background

UniZero runs MCTS for each environment decision. A serial visit selects an edge, calls the world model, and backs up the result. Cross-environment batching lets a GPU process edges from different trees. Within each tree, the next serial visit waits for the previous backup. Preparing several requests from one tree increases the work per inference batch and reduces small model calls and CPU/GPU synchronization. [Serial and batched search entry points](https://github.com/opendilab/LightZero/blob/v0.3.0/lzero/mcts/tree_search/mcts_ctree.py)

An earlier serial Pong run reached a six-game mean of 19 at 281,341 environment decisions. We use that checkpoint for search timing. We also compare three runs trained from scratch and evaluate their final checkpoints on held-out seeds. All modes use 25 visits for collection and 50 for evaluation.

## Related Work

Chaslot et al. distinguish three approaches by where parallel work starts and which searches share a tree. [Parallel Monte-Carlo Tree Search](https://doi.org/10.1007/978-3-540-87608-3_6)

- **LeafP (leaf parallelization)** runs multiple rollouts from the same selected leaf.
- **TreeP (tree parallelization)** lets multiple simulations share a search tree. Virtual loss commonly disperses in-flight visits.
- **RootP (root parallelization)** builds independent trees from the same starting position and combines their root action statistics at the end.

**WU-UCT** includes outstanding simulations in its exploration counts, which corresponds to the pending visits below. **Batch MCTS** groups model predictions for multiple nodes, manages predictions separately from tree statistics, and discusses selection heuristics such as Virtual Mean. [WU-UCT](https://arxiv.org/abs/1810.11755) · [Batch MCTS](https://arxiv.org/abs/2104.04278) · [Analysis of parallel search error](https://arxiv.org/abs/2006.08785)

Lc0 uses spare capacity in a batch to prefetch predictions. Mctx applies `vmap` across independent roots. Related work explores adaptive batch sizes, GPU tree search, and particle-based methods. [Lc0](https://github.com/LeelaChessZero/lc0/blob/master/src/search/classic/search.cc) · [Mctx](https://github.com/google-deepmind/mctx/blob/main/mctx/_src/search.py) · [Adaptive parallelism](https://arxiv.org/abs/2310.05313) · [MCTS-NC](https://doi.org/10.1016/j.softx.2025.102139) · [Particle MCTS](https://arxiv.org/abs/2605.08982) · [LightZero #285](https://github.com/opendilab/LightZero/issues/285)

## Implementation

Both modes collect edges to predict from the current search trees. Each request consists of the parent node's observation–action history tokens and the outgoing action. The scheduler groups requests by history length for GPU inference. Each prediction yields an immediate reward, a successor representation, and the successor's policy and value. In the default 20-token context, a full parent history retains 17 tokens. The model appends the action for transition prediction, then appends the successor to get the 19 tokens used for policy and value. [Inference batching and scheduling](https://github.com/opendilab/LightZero/blob/v0.3.0/lzero/mcts/tree_search/unizero_batched_search.py) · [World model](https://github.com/opendilab/LightZero/blob/v0.3.0/lzero/model/unizero_world_models/world_model.py)

![Sibling prefetch backs up A1 and caches predictions for A2 and A3. Batched leaf selection reserves L1 through L4 and backs up each leaf after inference.](figures/unizero_tree_search_batches_en.svg)

### Sibling prefetch

At width 3, PUCT still selects one edge at a time. In the diagram, a cache miss for `A1` triggers a batch with `A1` and up to two unvisited legal edges with high priors under the same parent, `A2` and `A3`. This visit expands and backs up `A1`. Search caches the other predictions by root, parent, and action and reuses them when it selects the corresponding edges. Prefetching can reduce the number of inference batches while computing some predictions that the search may never use. [Prefetch scheduler](https://github.com/opendilab/LightZero/blob/v0.3.0/lzero/mcts/tree_search/unizero_batched_search.py) · [Serial and batched search tests](https://github.com/opendilab/LightZero/blob/v0.3.0/lzero/mcts/tests/test_unizero_sibling_search.py)

### Batched leaf selection in a shared tree

This is a **synchronous batched form of TreeP**. Each round selects several unexpanded leaves in a shared tree. The leaves can have different parents and depths. Width 4, called `leaves4` in experiment logs, selects `min(4, remaining visits, available leaves)` leaves per tree per round. With 25 visits and enough leaves each round, that gives six rounds of four and a final round of one.

Selecting `s → A → L1` reserves a pending visit along the path, and subsequent selections in the same round skip `L1`. If `A` has five completed visits, the root uses `5 + 1 = 6` visits in the PUCT exploration term for `A`. Values and their normalization use completed backups. The next selection can follow `A` to `L3` or `B` to `L2`. Selection backtracks when a branch runs out of available leaves. [C++ selection and backup](https://github.com/opendilab/LightZero/blob/v0.3.0/lzero/mcts/ctree/ctree_muzero/lib/cnode.cpp)

Once inference finishes, each selected leaf expands and backs up exactly once. The next round uses the updated tree. Leaves selected within one batch share the values from before its backups, so the batch width can change root visit distributions. Batching across environments keeps separate statistics for each tree. [Batch commit](https://github.com/opendilab/LightZero/blob/v0.3.0/lzero/mcts/tree_search/unizero_batched_search.py)

## Pong Results

### Search timing at fixed weights

We replayed the same ALE actions with the same GPU and the 281,341-step checkpoint, using environment seeds 733001–733006. Each budget timed 64 batches after four warm-up batches, for 384 decisions. Each setting ran twice in interleaved order. The table reports the median total search time, including selection, inference, transfer, and backup.

<table class="docutils">
<thead>
<tr><th scope="col">Search mode</th><th scope="col">25 visits</th><th scope="col">50 visits</th></tr>
</thead>
<tbody>
<tr><td>Serial</td><td>10.27 s</td><td>21.45 s</td></tr>
<tr><td>Sibling prefetch, width 3</td><td>3.54 s · <strong>2.90×</strong></td><td>6.62 s · <strong>3.24×</strong></td></tr>
<tr><td>Batched leaf selection, width 2</td><td>3.10 s · <strong>3.32×</strong></td><td>5.82 s · <strong>3.68×</strong></td></tr>
<tr><td>Batched leaf selection, width 3</td><td>2.18 s · <strong>4.71×</strong></td><td>4.30 s · <strong>4.99×</strong></td></tr>
<tr><td>Batched leaf selection, width 4</td><td>1.77 s · <strong>5.79×</strong></td><td>3.39 s · <strong>6.33×</strong></td></tr>
</tbody>
</table>

Sibling prefetch at width 3 matched serial search on 384/384 top actions and 382/384 root visit distributions at both budgets. Batched leaf selection at width 4 matched 333/384 and 362/384 top actions at 25 and 50 visits, respectively. Collection also adds root noise and uses a clock-seeded random tie-breaker.

In full games on separate seeds 912031–912036 with the same weights, serial, prefetch at width 3, and batched leaf selection at width 4 averaged **19.00, 19.00, and 18.17**. All games finished before the time limit. Paired timings showed a per-decision search speedup of 3.70× for prefetch and 4.64× for batched leaf selection. Prefetch matched all six serial game scores and the complete action hashes of four games.

### Training from scratch and held-out evaluation

As of 2026-12-07, all three runs trained from scratch with seed 0. Evaluation recorded raw scores over six full games about every 20k decisions, with a 12,000-decision limit per game. Training stopped when the evaluation mean reached 19 or the run reached a budget of 400k decisions. The budget check runs at collection batch boundaries.

<table class="docutils">
<thead>
<tr><th scope="col">Training search</th><th scope="col">First mean ≥15</th><th scope="col">First mean ≥19</th><th scope="col">Final steps</th><th scope="col">Final six-game mean</th></tr>
</thead>
<tbody>
<tr><td>Serial</td><td>201,551</td><td>—</td><td>401,518</td><td>15.67</td></tr>
<tr><td>Sibling prefetch, width 3</td><td>260,083</td><td>340,068</td><td>340,068</td><td>19.83</td></tr>
<tr><td>Batched leaf selection, width 4</td><td>121,251</td><td>121,251</td><td>121,251</td><td>19.00</td></tr>
</tbody>
</table>

Across the shared evaluation points at 80k, 100k, and 120k, the serial, prefetch, and batched leaf runs averaged 5.44, 10.44, and 10.00. Prefetch averaged 9.50 at the 200k, 220k, and 240k evaluations. The serial rerun peaked at 18.33. Comparing the number of steps to a mean of 19 requires the serial run to reach that threshold as well.

We evaluated each final checkpoint on the same six held-out seeds 284031–284036, with 50 visits per decision. Parentheses show how many games reached the time limit.

<table class="docutils">
<thead>
<tr><th scope="col">Training search</th><th scope="col">Evaluation with training mode</th><th scope="col">Serial evaluation of the same weights</th></tr>
</thead>
<tbody>
<tr><td>Serial</td><td>15.67 (0)</td><td>Same</td></tr>
<tr><td>Sibling prefetch, width 3</td><td>18.50 (1)</td><td>11.17 (2)</td></tr>
<tr><td>Batched leaf selection, width 4</td><td>15.00 (1)</td><td>19.33 (0)</td></tr>
</tbody>
</table>

When evaluated with their training search modes, the two batched runs differed from serial by +2.83 and −0.67 points, within the preset 3-point tolerance. Batched leaf selection at width 4 played one game to the cap, recording a raw score of −1. Serial search with the same weights scored 19 on that seed. Report the search mode and number of time-limited games alongside the scores.

## Reproduction

### Train from scratch

Both batching options support the single-task history TD5 recipe with discrete actions, one observation token, and absolute positional encodings. Batched leaf selection supports single-player environments. Both widths default to 1 and use serial C++ search in that configuration. Set one option above 1 per run. Build the extensions at the repository root, then run the desired configuration. [Checkpoint recovery](unizero_mspacman_10m.md)

```bash
python setup.py build_ext --inplace
python -m zoo.atari.config.atari_unizero_config --env ALE/Pong-v5 --seed 0 --mcts-sibling-batch-size 3
python -m zoo.atari.config.atari_unizero_config --env ALE/Pong-v5 --seed 0 --mcts-leaf-batch-size 4
```

### Time search and evaluate on held-out seeds

Set `RUN_DIR` and `CHECKPOINT` to the training output directory and checkpoint path. Use the same GPU across modes. Serial search first records the actions applied to ALE. The other modes search on that same trajectory. Each run warms up for four batches and accumulates the following 64 in `tree_seconds`. Run each setting twice in interleaved order and take the median to reproduce the table. [Benchmark script](https://github.com/opendilab/LightZero/blob/v0.3.0/zoo/atari/benchmarks/unizero_search.py)

```bash
(
    set -e
    search_args=(--config "$RUN_DIR/total_config.py" --checkpoint "$CHECKPOINT"
                 --device cuda --seed 733001 --max-batches 68 --warmup 4)
    for visits in 25 50; do
        trace="pong-serial-$visits.json"
        python -m zoo.atari.benchmarks.unizero_search "${search_args[@]}" \
            --simulations "$visits" --record-actions --output "$trace"

        for mode in 'prefetch-3 --width 3' 'leaf-batch-2 --leaf-width 2' \
                    'leaf-batch-3 --leaf-width 3' 'leaf-batch-4 --leaf-width 4'; do
            read -r name option width <<< "$mode"
            python -m zoo.atari.benchmarks.unizero_search "${search_args[@]}" \
                --simulations "$visits" "$option" "$width" \
                --replay-actions "$trace" --output "pong-$name-$visits.json"
        done
    done
)
```

Held-out evaluation lets the policy choose actions and reports each game's raw score, decision count, and time-limit flag. To compare search modes, reuse the checkpoint and seeds and adjust `--width` or `--leaf-width`.

```bash
python -m zoo.atari.benchmarks.unizero_search \
    --config "$RUN_DIR/total_config.py" --checkpoint "$CHECKPOINT" \
    --seed 284031 --simulations 50 --leaf-width 4 --output pong-leaf-batch-4-heldout.json
```
