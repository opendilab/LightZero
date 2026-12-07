# UniZero Atari Long-Run Fixes and the MsPacman 10M Study

[简体中文](unizero_mspacman_10m_zh.md)

## Background

An earlier serial UniZero run on Pong reached a six-game mean of 19 at **281,341 environment decisions**. On MsPacman, the MuZero baseline used a 10M-step budget. Its mean rose from **1,260** over 0.1–0.9M steps to **2,721** over 4.0–4.9M, with three games per evaluation. Early UniZero runs on MsPacman improved at first and then plateaued or regressed after several million steps. Step counts in this guide refer to environment decisions, each with an action repeat of four frames. [Pong training and search comparisons](unizero_pong_parallel_search.md)

MuZero stacks four grayscale frames. This UniZero recipe uses a single RGB frame, so the model relies on earlier observations and actions to infer the ghosts' direction of motion. The long-run curves raised the possibility that the implementation was losing training signal. We checked whether collection, search, and learning used the same history, and which observations remained usable after splitting trajectories for replay.

## Training Issues and Fixes

### Collection lost history after cache resets

Weight updates and periodic cache clears invalidate the collector's key-value (KV) cache. In a fixed-weight diagnostic, clearing the cache reduced the input for the same root from 19 tokens to 3 and changed the action prior by a total variation distance of 0.209. The collector now keeps recent observations and actions and rebuilds the window with the current weights before searching. Search caches context by tree node so that nodes reached through different histories retain their own inference state. [Collector history recovery](https://github.com/opendilab/LightZero/blob/v0.3.0/lzero/policy/unizero.py) · [Search cache](https://github.com/opendilab/LightZero/blob/v0.3.0/lzero/mcts/tree_search/mcts_ctree.py)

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

- **Retain learner activations** with `--retain-context-activations`. The learner saves intermediate activations from the history window so it can reuse them during backward passes. This trades GPU memory for shorter updates. Experiment logs call this setting `fast`. [Activation retention implementation](https://github.com/opendilab/LightZero/blob/v0.3.0/lzero/model/unizero_world_models/reanalysis_context.py)
- **Sibling prefetch** uses `--mcts-sibling-batch-size`. After selecting an edge, the model also predicts candidate edges with the same parent. Search reuses a prediction when it selects that edge. The `fast_siblings` run combines activation retention with prefetch width 3.
- **Batched leaf selection in a shared tree** uses `--mcts-leaf-batch-size`. Each round selects distinct leaves, batches their inference, and backs up each leaf. The `leaves4` run uses width 4. Both search options use 25 visits for collection and 50 for evaluation. [Search diagram, taxonomy, and implementation](unizero_pong_parallel_search.md)

## Results

### MsPacman training curves

The control and aligned transition-history runs use the same revision. Both restore collector history, use replay history for policy and value, and include history in TD bootstrap targets. They differ only in `learner_transition_context`, which controls whether reward and successor predictions use aligned history. The long-run revision with retained activations also includes the fix that makes an observed final frame eligible for bootstrapping at a nonterminal cut.

All four runs use training seed 0. Evaluation records raw game scores over six full games about every 100k decisions. The shared 1.6–2.5M window contains ten evaluation points. Progress is from the **2026-12-07 13:44 UTC** snapshot.

<table class="docutils">
<thead>
<tr><th scope="col">Training setup</th><th scope="col">Training steps</th><th scope="col">Last eval step</th><th scope="col">Last six-game mean</th><th scope="col">1.6–2.5M mean</th></tr>
</thead>
<tbody>
<tr><td>Fragment history (control)</td><td>3,056,027</td><td>3,000,802</td><td>2,676.67</td><td>2,740.67</td></tr>
<tr><td>Aligned transition history</td><td>2,687,942</td><td>2,600,274</td><td>3,588.33</td><td>3,273.33</td></tr>
<tr><td>Retained activations (serial)</td><td>2,595,865</td><td>2,500,053</td><td>5,006.67</td><td><strong>4,456.83</strong></td></tr>
<tr><td>Retained activations + prefetch (stopped)</td><td>2,551,250</td><td>2,500,812</td><td>3,753.33</td><td>3,827.17</td></tr>
</tbody>
</table>

- **MsPacman, batched leaf selection at width 4** stopped with a resumable checkpoint at 1,552,866 steps. Over 0.6–1.5M, it averaged 2,996.7 and the serial run with retained activations averaged 3,391.0.
- **MsPacman, MuZero** reached a three-game mean of 2,586.67 at 4,900,080 steps. It uses four grayscale frames, a 1M replay buffer, and a 0.25 replay ratio. Recurrently predicted states receive policy and value supervision.
- **Qbert, aligned transition history** reached a six-game mean of 13,708.33 at 2,100,641 steps and peaked at 15,708.33. The width-4 run stopped with a resumable checkpoint at 1,584,089 steps. Over 0.6–1.5M, the width-4 and serial runs averaged 10,570.0 and 15,005.4.
- **Breakout, batched leaf selection at width 4** reached a six-game mean of 43.83 at 700,157 steps and peaked at 54.00.

These comparisons cover the completed windows from seed 0. Assessing performance at 10M requires full curves and independent training seeds.

### Earlier ablations

- **Decision history.** Earlier A/B runs varied the replay history provided to the policy and value heads. Fragment-only and aligned histories averaged 1,441 / 2,079 over 3.2–3.8M steps and 1,838 / 1,660 over 4.1–4.7M.
- **Reward scale and TD horizon.** Over 1.0–1.4M, raw rewards scaled by 0.1 produced TD5 / TD15 means of 2,102 / 1,383. Sign clipping produced 967 / 840. Over 0.5–0.7M, the two TD30 runs averaged 986 / 1,018, and their TD5 counterparts averaged 2,246 / 2,102.
- **Adjacent-bin scalar smoothing.** In a round-trip test, this changed the decoded value of 40 from 33.40 to 40.00. The training run averaged 1,092 over 0.5–0.9M. The default uses uniform scalar smoothing. [Scalar projection tests](https://github.com/opendilab/LightZero/blob/v0.3.0/lzero/policy/tests/test_scalar_target_smoothing.py)

### Learner and search timings

After three paired updates on fixed replay batches, the online and target models, optimizer, and CUDA random number generator states were byte-identical. On the third batch of 256 samples, retaining activations reduced the median update time from **1.45 s to 1.04 s** and raised peak tensor memory from **8.6 GiB to 18.5 GiB**. Time from the step-0 evaluation to the 500k evaluation was **23.8, 20.2, and 17.0 h** for aligned transition history, retained activations, and retained activations with sibling prefetch, respectively. This includes collection, updates, evaluation, and saving.

At a fixed MsPacman checkpoint from step 200,920, sibling prefetch at width 3 reduced per-decision search time by a factor of **4.02**. Its six-game mean on separate seeds was 2,105, and all six game scores and action hashes matched serial search. The table reports fixed-trajectory timings for batched leaf selection at width 4. Each game used the same card across modes and seeds 2261101–2261106. The test timed 192 decisions after four warm-up batches and averaged serial timings recorded before and after the candidate.

<table class="docutils">
<thead>
<tr><th scope="col">Game and checkpoint</th><th scope="col">25-visit speedup</th><th scope="col">50-visit speedup</th><th scope="col">Top action matched serial at 50 visits</th></tr>
</thead>
<tbody>
<tr><td>MsPacman, 1.15M</td><td>5.44×</td><td>7.46×</td><td>186/192</td></tr>
<tr><td>Qbert, 0.95M</td><td>5.45×</td><td>5.91×</td><td>190/192</td></tr>
<tr><td>Breakout, step 0</td><td>5.43×</td><td>6.89×</td><td>192/192</td></tr>
</tbody>
</table>

All three games completed the configured 25 or 50 visits per root. The Breakout test used untrained weights and chose NOOP for the first 160 decisions on all six seeds. To reproduce the timings, use the matching game configuration and checkpoint with `--seed 2261101 --max-batches 36 --warmup 4`. [Fixed-trajectory benchmark commands](unizero_pong_parallel_search.md)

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
