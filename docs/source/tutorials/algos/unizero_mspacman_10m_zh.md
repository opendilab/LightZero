# UniZero Atari 长训修复与 MsPacman 10M 实验

[English](unizero_mspacman_10m.md)

## 背景

Pong 的早期 UniZero 串行训练曾在 **281,341 个环境决策步**达到六局均分 19。MsPacman 的 MuZero 在 10M 步预算内，三局评估按百万步窗口汇总后的均分从 **1,260**（0.1–0.9M）逐步升到 **2,721**（4.0–4.9M）。早期 UniZero 的 MsPacman 曲线一度上升，训练数百万步后反复停滞或回落。这里的步数均指环境决策步，每次决策重复四帧。 [Pong 训练与搜索对照](unizero_pong_parallel_search_zh.md)

MuZero 的四帧灰度输入直接带有近期画面。这个 UniZero 配方使用单帧 RGB，鬼的移动方向要结合之前的观测和动作来判断。长训异常让我们怀疑实现丢失了部分训练信号，于是优先检查采集、搜索和学习的历史是否对齐，以及回放切段后仍可用于监督的真实数据。

## 已知问题和修复

### 缓存重置丢失了采集历史

学习更新和周期性清理都会使采集端的 KV 缓存失效。一次固定权重诊断中，直接从清空后的缓存继续采集，同一个根节点的输入从 19 个 token 缩到 3 个，策略先验的总变差距离为 0.209。修复后，采集器保留近期的真实观测和动作，在继续搜索前用当前权重重建窗口。搜索内部按树节点缓存上下文，使来自不同历史的节点各自保留推理状态。 [采集历史恢复](https://github.com/opendilab/LightZero/blob/v0.3.0/lzero/policy/unizero.py) · [搜索缓存](https://github.com/opendilab/LightZero/blob/v0.3.0/lzero/mcts/tree_search/mcts_ctree.py)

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

### 训练配方调整

吃豆和吃鬼的原始分值不同，符号裁剪会把这些奖励都变成 +1。默认配方将游戏原分乘 0.1，保留分值差异，并使用五步 TD 目标。Pong 的即时得失分本身只有 −1、0、+1。 [默认训练配置](https://github.com/opendilab/LightZero/blob/v0.3.0/zoo/atari/config/atari_unizero_segment_config.py)

## 效率优化

- **保留训练激活**通过 `--retain-context-activations` 打开。学习端保留历史窗口的中间激活，反向传播时直接复用，以显存换计算时间。旧实验名 `fast` 指采用这项设置的训练组。 [激活保留实现](https://github.com/opendilab/LightZero/blob/v0.3.0/lzero/model/unizero_world_models/reanalysis_context.py)
- **同父预取**由 `--mcts-sibling-batch-size` 控制。选中一条边时，顺带预测同一父节点下的候选边，等搜索选中时再用。旧实验名 `fast_siblings` 对应保留训练激活并启用宽度 3 的同父预取。
- **同树批量选叶**由 `--mcts-leaf-batch-size` 控制。一轮先选出不同叶子，再合批推理并逐叶回传。旧实验名 `leaves4` 对应宽度 4。两种搜索方式均保持采集 25 次、评估 50 次的访问预算。 [树搜索图、并行分类与实现](unizero_pong_parallel_search_zh.md)

## 测试结果

### MsPacman 训练曲线

对照组和转移历史对齐组使用同一版本，均启用了采集历史恢复、策略与价值的回放历史及带历史的 TD 目标。两组只切换 `learner_transition_context`，因此这组对照衡量的是奖励和后继预测是否使用对齐的历史。保留激活的长训版本还包含非终止片尾可用于 TD bootstrap 的修复。

四组均用训练种子 0，每约 100k 决策评估六局完整游戏的原分。1.6–2.5M 共同窗口含十个评估点。训练进度取自 **2026-12-07 13:44 UTC** 的快照。

<table class="docutils">
<thead>
<tr><th scope="col">训练设置</th><th scope="col">训练步数</th><th scope="col">最近评估步数</th><th scope="col">最近六局均分</th><th scope="col">1.6–2.5M 均分</th></tr>
</thead>
<tbody>
<tr><td>对照，转移头使用片段内历史</td><td>3,056,027</td><td>3,000,802</td><td>2,676.67</td><td>2,740.67</td></tr>
<tr><td>对齐转移历史</td><td>2,687,942</td><td>2,600,274</td><td>3,588.33</td><td>3,273.33</td></tr>
<tr><td>保留训练激活，串行搜索</td><td>2,595,865</td><td>2,500,053</td><td>5,006.67</td><td><strong>4,456.83</strong></td></tr>
<tr><td>保留训练激活 + 同父预取，已停</td><td>2,551,250</td><td>2,500,812</td><td>3,753.33</td><td>3,827.17</td></tr>
</tbody>
</table>

- **MsPacman，同树批量选叶宽度 4**停在 1,552,866 步的可恢复断点。0.6–1.5M 窗口内，批量选叶与保留激活的串行组均分分别为 2,996.7 和 3,391.0。
- **MsPacman，MuZero**在 4,900,080 步的三局均分为 2,586.67。它使用四帧灰度、1M 回放和 0.25 的 replay ratio，递归预测状态直接接受策略与价值监督。
- **Qbert，转移历史对齐**在 2,100,641 步的六局均分为 13,708.33，已测最高 15,708.33。宽度 4 组停在 1,584,089 步的可恢复断点。0.6–1.5M 窗口内，宽度 4 和串行组均分为 10,570.0 和 15,005.4。
- **Breakout，同树批量选叶宽度 4**在 700,157 步的六局均分为 43.83，已测最高 54.00。

当前比较覆盖种子 0 的已完成窗口。10M 表现还需要完整曲线和独立训练种子验证。

### 早期消融

- **决策历史**。早期 A/B 切换策略与价值头的回放历史。片段内历史和对齐历史在 3.2–3.8M 窗口均分为 1,441 / 2,079，在 4.1–4.7M 为 1,838 / 1,660。
- **奖励与 TD 步数**。在 1.0–1.4M，原分乘 0.1 的 TD5 / TD15 均分为 2,102 / 1,383，符号裁剪为 967 / 840。在 0.5–0.7M，原先两组 TD30 的均分为 986 / 1,018，对应 TD5 组为 2,246 / 2,102。
- **相邻标量平滑**。数值往返测试将 40 的解码结果由 33.40 校正到 40.00，训练组在 0.5–0.9M 的均分为 1,092。默认仍使用均匀标量平滑。 [标量投影测试](https://github.com/opendilab/LightZero/blob/v0.3.0/lzero/policy/tests/test_scalar_target_smoothing.py)

### 学习更新和搜索耗时

在三次固定 batch 的配对更新后，模型、目标网络、优化器和 CUDA 随机数状态逐字节一致。保留激活使第三个 batch（256 条样本）的更新耗时中位数从 **1.45 s 降到 1.04 s**，峰值张量显存从 **8.6 GiB 升到 18.5 GiB**。从 0 步到 500k 评估，转移历史对齐、保留激活、保留激活加同父预取三组分别用时 **23.8、20.2、17.0 h**，包含采集、更新、评估和保存。

固定 MsPacman 在 200,920 步的权重时，同父预取宽度 3 的每决策搜索提速为 **4.02×**。独立六局原分均分为 2,105，逐局得分与动作哈希和串行一致。下表给出同树批量选叶宽度 4 的固定轨迹测试。每款游戏都在同一卡上用种子 2261101–2261106，热身 4 批后计时 192 个决策。串行在候选模式前后各测一次取均值。

<table class="docutils">
<thead>
<tr><th scope="col">游戏及固定权重</th><th scope="col">25 次访问提速</th><th scope="col">50 次访问提速</th><th scope="col">50 次时首选动作与串行一致</th></tr>
</thead>
<tbody>
<tr><td>MsPacman，1.15M</td><td>5.44×</td><td>7.46×</td><td>186/192</td></tr>
<tr><td>Qbert，0.95M</td><td>5.45×</td><td>5.91×</td><td>190/192</td></tr>
<tr><td>Breakout，零步</td><td>5.43×</td><td>6.89×</td><td>192/192</td></tr>
</tbody>
</table>

三款游戏均核对了每根提交的 25/50 次访问。Breakout 的短测使用未训练权重，六个种子的前 160 次决策都选了 NOOP。复现短测时用对应游戏的配置和权重，传入 `--seed 2261101 --max-batches 36 --warmup 4`。 [固定轨迹测量命令](unizero_pong_parallel_search_zh.md)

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
