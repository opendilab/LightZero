# Long-Run UniZero Training on Atari MsPacman

[简体中文](unizero_mspacman_10m_zh.md)

## Background

UniZero can reach a six-game mean of 19 on Pong. On MsPacman, the MuZero baseline improved over the measured windows within its 10M-step budget. The UniZero curves showed plateaus and declines. Inferring ghost motion requires a sequence of observations and actions. With a single RGB frame as input, UniZero relies on its history window and replay targets built from that same context. Step counts refer to environment decisions, each with an action repeat of four frames.

## Training Issues and Fixes

### Collection lost history after cache resets

Weight updates and periodic cache clears invalidate the collector's key-value (KV) cache. Searching from the cleared cache shortens the history visible to the root. The collector keeps recent observations and actions and rebuilds the window with the current weights before searching. Search caches context by tree node so that nodes reached through different histories retain their own inference state. [Collector history recovery](https://github.com/opendilab/LightZero/blob/v0.3.0/lzero/policy/unizero.py) · [Search cache](https://github.com/opendilab/LightZero/blob/v0.3.0/lzero/mcts/tree_search/mcts_ctree.py)

### Training, search, and value targets used different histories

A sampled replay fragment started without the observations and actions preceding it. Online search had access to those observations and actions. Training now retrieves the preceding data from replay and uses the online window. The policy and value heads read through the current observation. Reward and successor predictions also read the action being evaluated. Training supervises them with the action taken, its reward, and the next observation. The target network uses replay history when estimating the bootstrap value for a TD target. [Learner windows](https://github.com/opendilab/LightZero/blob/v0.3.0/lzero/model/unizero_world_models/reanalysis_context.py) · [Replay prefixes and TD targets](https://github.com/opendilab/LightZero/blob/v0.3.0/lzero/mcts/buffer/game_buffer_unizero.py)

```text
Observed history h[t] = (..., o[t-1], a[t-1], o[t])
Decision window at h[t]           → policy and value
Transition window at h[t] + a[t]  → reward r[t] and encoded successor o[t+1]
Decision window at h[t+5]         → TD(5) bootstrap value when available
```

### Replay dropped valid targets at segment ends

The old replay rule reserved a fixed number of unroll and TD steps at the end of nonterminal storage segments. This excluded some observed transitions. An action owned by the segment now trains reward and successor predictions when a real reward and next observation are available, including the transition into the final observation. Value targets use separate checks for termination and future observations. [Replay boundary implementation](https://github.com/opendilab/LightZero/blob/v0.3.0/lzero/mcts/buffer/game_buffer.py) · [Boundary regression tests](https://github.com/opendilab/LightZero/blob/v0.3.0/lzero/mcts/tests/test_unizero_replay_boundaries.py)

- **True termination** uses discounted rewards through the terminal step. Losing a life counts as termination for episodic-life collection.
- **Storage cuts or time limits** can use five observed rewards and `o[t+5]` to form the target. Add `γ^5 × V_target(h[t+5])` to the discounted reward sum. The final observation of a nonterminal segment can supply this bootstrap value. Positions without the required data are masked.

### Reward scale and TD horizon

Eating a pellet and eating a ghost earn different scores. Sign clipping maps both to +1. The default recipe multiplies game rewards by 0.1 to preserve the difference and uses five-step TD targets. Pong's immediate score changes are already −1, 0, or +1. [Default training configuration](https://github.com/opendilab/LightZero/blob/v0.3.0/zoo/atari/config/atari_unizero_segment_config.py)

## Efficiency Options

- **Retain learner activations** with `--retain-context-activations`. The learner saves intermediate activations from the history window for its backward pass. This trades GPU memory for shorter updates. [Activation retention implementation](https://github.com/opendilab/LightZero/blob/v0.3.0/lzero/model/unizero_world_models/reanalysis_context.py)
- **Sibling prefetch** uses `--mcts-sibling-batch-size`. After selecting an edge, the model also predicts candidate edges with the same parent. Search reuses a prediction when it selects that edge.
- **Batched leaf selection in a shared tree** uses `--mcts-leaf-batch-size`. Each round selects distinct leaves, batches their inference, and backs up each leaf. Both search options use 25 visits for collection and 50 for evaluation. [Search diagram and implementation](unizero_pong_parallel_search.md)

## Results

### Aligning transition history

Both runs use the same revision, restore collector history, use replay history for policy and value, and include history in TD bootstrap targets. The comparison varies `learner_transition_context`, which controls whether reward and successor predictions use aligned history. The table averages ten shared evaluation points from 1.6–2.5M decisions with training seed 0. Each point evaluates raw scores over six full games.

<table class="docutils">
<thead>
<tr><th scope="col">Transition head input</th><th scope="col">1.6–2.5M mean</th></tr>
</thead>
<tbody>
<tr><td>History within the replay fragment</td><td>2,740.67</td></tr>
<tr><td>History aligned with search</td><td>3,273.33</td></tr>
</tbody>
</table>

### Learner and search timings

In a paired test on fixed replay batches, retaining activations reduced median update time on the third batch of 256 samples from **1.45 s** to **1.04 s** and increased peak tensor memory from **8.6 GiB** to **18.5 GiB**. The online and target models, optimizer, and CUDA random number generator states were byte-identical after three paired updates.

- **Sibling prefetch, width 3.** With fixed MsPacman weights and policy-selected actions, search at 50 visits per decision was **4.02×** faster. All six game scores and action hashes matched serial search.
- **Batched leaf selection, width 4.** With the same weights and action trajectory across search modes, MsPacman search was **5.44×** faster at 25 visits and **7.46×** faster at 50 visits. At 50 visits, 186 of 192 top actions matched serial search.

To compare search timings, use the same checkpoint, device, action trajectory, and visit budget in each mode. Compare game scores on held-out seeds with actions chosen by the policy. [Timing and held-out evaluation commands](unizero_pong_parallel_search.md)

## Quick Start

The default recipe uses single-frame 64×64 RGB observations, a 20-token context window, TD5, an unroll length of 10, batches of 256, a 500k replay buffer, and a replay ratio of 0.1. Collection uses episodic lives. Uniform reward and value smoothing is 0.1, and policy smoothing is 0.05. MsPacman, Qbert, and Breakout have a 10M-decision budget and evaluate the raw score over six games about every 100k steps. [Training configuration](https://github.com/opendilab/LightZero/blob/v0.3.0/zoo/atari/config/atari_unizero_segment_config.py)

### Start training

Build the extensions at the repository root, then run the default serial configuration or the batched-leaf example. For sibling prefetch, use `--mcts-sibling-batch-size 3` and enable one search batching mode per run. The example also works with `ALE/Qbert-v5` or `ALE/Breakout-v5`.

```bash
python setup.py build_ext --inplace
python -m zoo.atari.config.atari_unizero_segment_config --env ALE/MsPacman-v5 --seed 0

python -m zoo.atari.config.atari_unizero_segment_config --env ALE/MsPacman-v5 \
    --seed 0 --retain-context-activations --mcts-leaf-batch-size 4 --run-name mspacman-leaf-batch4
```

### Resume training and evaluate on held-out seeds

Set `CHECKPOINT` to the learner checkpoint and reuse the original training options. `--max-env-step` sets the cumulative budget. After recovering the online model, target model, optimizer, and counters, training collects at least 10,000 new sampleable transitions before updating.

```bash
python -m zoo.atari.config.atari_unizero_segment_config --env ALE/MsPacman-v5 \
    --seed 0 --retain-context-activations --mcts-leaf-batch-size 4 \
    --resume-from "$CHECKPOINT" --max-env-step 10000000 --run-name mspacman-leaf-batch4-resume
```

Use the run's `total_config.py` and checkpoint for held-out evaluation. Pass `--leaf-width 4` to match the search width in the example. The default configuration evaluates six games per run. For 30 games, use starting seeds 12260001, 12260007, 12260013, 12260019, and 12260025. [Evaluation commands](unizero_pong_parallel_search.md)
