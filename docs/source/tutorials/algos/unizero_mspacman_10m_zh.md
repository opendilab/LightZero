# UniZero Atari 长训指南（以 MsPacman 为例）

[English](unizero_mspacman_10m.md)

## 背景

UniZero 在 Pong 上能达到六局均分 19。MsPacman 的 MuZero 基线在 10M 步预算内的已测窗口持续改善。单帧 UniZero 在这款游戏的长训中出现平台和回落。判断鬼的移动方向需要结合连续观测与动作，因此 UniZero 依赖历史窗口及与之对齐的回放监督。这里的步数均为环境决策步，每次决策重复四帧。

## 已知问题和修复

### 缓存重置丢失了采集历史

学习更新和周期性清理会使采集端的 KV 缓存失效，从空缓存继续搜索会缩短根节点可见的历史。采集器保留近期的真实观测和动作，在继续搜索前用当前权重重建窗口。搜索内部按树节点缓存上下文，使来自不同历史的节点各自保留推理状态。 [采集历史恢复](https://github.com/opendilab/LightZero/blob/v0.3.0/lzero/policy/unizero.py) · [搜索缓存](https://github.com/opendilab/LightZero/blob/v0.3.0/lzero/mcts/tree_search/mcts_ctree.py)

### 训练、搜索和价值目标的历史不一致

从回放随机截取片段时，片段开头看不到截取位置之前的历史。搜索在线运行时却能看到这些观测和动作。修复从回放补齐真实前缀，并沿用在线搜索的窗口。策略和价值读到当前观测为止。奖励和后继预测再读入要预测的动作，训练时用实际执行的动作及其奖励、下一帧监督。TD 的目标网络也用回放历史估计未来价值。 [学习窗口](https://github.com/opendilab/LightZero/blob/v0.3.0/lzero/model/unizero_world_models/reanalysis_context.py) · [回放前缀与 TD 目标](https://github.com/opendilab/LightZero/blob/v0.3.0/lzero/mcts/buffer/game_buffer_unizero.py)

```text
真实历史 h[t] = (..., o[t-1], a[t-1], o[t])
h[t] 的决策窗口            → 策略与价值
h[t] 的转移窗口 + a[t]     → 即时奖励 r[t] 与后继 o[t+1] 的编码
h[t+5] 的决策窗口          → 可用时估计 TD5 的后续价值
```

### 片尾丢掉了有效监督

旧规则对非终止的存储片段固定预留 unroll 和 TD 步数，会漏掉一些已经观测到的真实转移。修复后，只要动作属于本片段，且有真实奖励和下一帧，就能训练奖励和后继预测，包括由末帧监督的那一步。价值目标独立判断终止和未来观测的可用性。 [回放边界实现](https://github.com/opendilab/LightZero/blob/v0.3.0/lzero/mcts/buffer/game_buffer.py) · [回归测试](https://github.com/opendilab/LightZero/blob/v0.3.0/lzero/mcts/tests/test_unizero_replay_boundaries.py)

- **真实终止**取到终止为止的折扣奖励和。按命训练时，丢命也结清本段回报。
- **存储切段或时间截断**若有五步真实奖励和 `o[t+5]`，目标为奖励折扣和加 `γ^5 × V_target(h[t+5])`。非终止片段的最后一帧可以提供这个后续价值。缺少必要数据的位置会被掩蔽。

### 奖励尺度与 TD 目标

吃豆和吃鬼的原始分值不同，符号裁剪会把这些奖励都变成 +1。默认配方将游戏原分乘 0.1，保留分值差异，并使用五步 TD 目标。Pong 的即时得失分本身只有 −1、0、+1。 [默认训练配置](https://github.com/opendilab/LightZero/blob/v0.3.0/zoo/atari/config/atari_unizero_segment_config.py)

## 效率优化

- **保留训练激活**通过 `--retain-context-activations` 打开。学习端保留历史窗口的中间激活，反向传播时直接复用，以显存换计算时间。 [激活保留实现](https://github.com/opendilab/LightZero/blob/v0.3.0/lzero/model/unizero_world_models/reanalysis_context.py)
- **同父预取**由 `--mcts-sibling-batch-size` 控制。选中一条边时，同批预测同父候选边，等搜索选中时再用。
- **同树批量选叶**由 `--mcts-leaf-batch-size` 控制。一轮先选出不同叶子，再合批推理并逐叶回传。两种搜索方式均使用采集 25 次、评估 50 次的访问预算。 [树搜索图与实现](unizero_pong_parallel_search_zh.md)

## 测试结果

### 转移历史对齐

同一版本的两组都启用采集历史恢复、策略与价值的回放历史，以及带历史的 TD 目标。对照只切换 `learner_transition_context`，即奖励和后继预测是否使用对齐的历史。下表取训练种子 0 在 1.6–2.5M 的十个共同评估点，每点评估六局完整游戏的原分。

<table class="docutils">
<thead>
<tr><th scope="col">转移头输入</th><th scope="col">1.6–2.5M 窗口均分</th></tr>
</thead>
<tbody>
<tr><td>采样片段内的历史</td><td>2,740.67</td></tr>
<tr><td>与搜索对齐的历史</td><td>3,273.33</td></tr>
</tbody>
</table>

### 学习更新和搜索耗时

固定回放批次的配对测试中，保留训练激活将第三个 batch（256 条样本）的更新中位数从 **1.45 s** 降至 **1.04 s**，峰值张量显存由 **8.6 GiB** 升到 **18.5 GiB**。三次配对更新后的模型、目标网络、优化器和 CUDA 随机数状态逐字节一致。

- **同父预取，宽度 3**。固定 MsPacman 权重自由对局，每决策做 50 次访问，搜索提速 **4.02×**。六局得分和动作哈希与串行一致。
- **同树批量选叶，宽度 4**。各模式用同一权重和动作轨迹做定预算搜索，MsPacman 的 25 次和 50 次访问分别提速 **5.44×** 和 **7.46×**。50 次访问时，192 个决策中有 186 个首选动作与串行相同。

复测搜索耗时时，各模式使用同一断点、设备、轨迹和访问预算。分数则用策略自行选动作的留出评估比较。 [搜索计时与留出评估命令](unizero_pong_parallel_search_zh.md)

## 快速开始

默认配方使用单帧 RGB 64×64、20-token 历史窗口、TD5、unroll 10、batch 256、500k 回放和 0.1 的 replay ratio。采集按命训练，奖励和价值的均匀平滑为 0.1，策略平滑为 0.05。MsPacman、Qbert 和 Breakout 的预算为 10M 决策步，约每 100k 步评估六局游戏原分。 [训练配置](https://github.com/opendilab/LightZero/blob/v0.3.0/zoo/atari/config/atari_unizero_segment_config.py)

### 启动训练

在仓库根目录编译扩展，再运行默认串行配置或同树批量选叶示例。启用同父预取时传入 `--mcts-sibling-batch-size 3`，每次选用一种搜索批处理。下例的环境也可换成 `ALE/Qbert-v5` 或 `ALE/Breakout-v5`。

```bash
python setup.py build_ext --inplace
python -m zoo.atari.config.atari_unizero_segment_config --env ALE/MsPacman-v5 --seed 0

python -m zoo.atari.config.atari_unizero_segment_config --env ALE/MsPacman-v5 \
    --seed 0 --retain-context-activations --mcts-leaf-batch-size 4 --run-name mspacman-leaf-batch4
```

### 恢复与留出评估

将 `CHECKPOINT` 设为 learner 断点路径，沿用原训练选项。`--max-env-step` 是累计预算。恢复模型、目标网络、优化器和计数后，先新采至少 10,000 个可采样转移，再继续学习。

```bash
python -m zoo.atari.config.atari_unizero_segment_config --env ALE/MsPacman-v5 \
    --seed 0 --retain-context-activations --mcts-leaf-batch-size 4 \
    --resume-from "$CHECKPOINT" --max-env-step 10000000 --run-name mspacman-leaf-batch4-resume
```

留出评估使用训练输出的 `total_config.py` 和对应断点，可传入 `--leaf-width 4` 沿用训练时的搜索宽度。默认一次评六局，做 30 局时可按起始种子 12260001、12260007、12260013、12260019、12260025 分组。 [评估命令](unizero_pong_parallel_search_zh.md)
